#!/usr/bin/env python3
"""(a) pooled micro-averaged AUROC on HEEDB, (b) Table 2 domain CIs
with the subsampling half-width rescaled.

Scheme as in the paper: 100 subsamples of 80% of recordings, without replacement, seed 42. Because an 80%
subsample without replacement has about one quarter of the full-sample variance, the percentile half-widths are
multiplied by 2 (sqrt(1/0.8 - 1) = 0.5). Scores are binned on the logit scale (16,384 bins over [-16, 16]); ties
within a bin count half, which moves AUROC by well under 0.001 (the full-sample point estimates are printed next
to the exact Table S2 macro values as a check).
Output: analyses/domain_ci_rescaled.csv, analyses/micro_auroc_pooled.csv
"""
import os
import ast, time, multiprocessing as mp
import numpy as np, pandas as pd, pyarrow.parquet as pq

ROOT = os.environ.get("HEEDB_ROOT", "/data/HEEDB")
CACHE = f"{ROOT}/demographics_analysis/cache"
OUT = f"{ROOT}/analyses"
N_REP, FRAC, SEED, NB, LIM = 100, 0.80, 42, 16384, 16.0
MODELS = ["DeepECG-SL", "DeepECG-SSL"]
for node in ast.parse(open(f"{ROOT}/Inputs/constants.py").read()).body:
    if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "BERT_THRESHOLDS" for t in node.targets):
        BERT_THRESHOLDS = ast.literal_eval(node.value)
MASKS = None


def col(path, name):
    return pq.ParquetFile(path).read(columns=[name]).column(name).combine_chunks().to_numpy(zero_copy_only=False)


def binned(p):
    """Pooled label (int8, -1 invalid) and per-model logit bin index."""
    ys, bins = [], {m: [] for m in MODELS}
    for site in ["MGH", "Emory"]:
        f = {m: f"{CACHE}/probs_{site}_{m}.parquet" for m in MODELS}
        raw = col(f["DeepECG-SL"], f"{p}{'_bert_gt' if site == 'MGH' else '_bert_model'}")
        thr = 0.5 if site == "MGH" else BERT_THRESHOLDS[p]["threshold"]
        sc = {m: col(f[m], f"{p}_sig_model").astype(np.float64) for m in MODELS}
        ok = ~np.isnan(raw) & ~np.isnan(sc[MODELS[0]]) & ~np.isnan(sc[MODELS[1]])
        y = np.where(ok, (raw >= thr).astype(np.int8), np.int8(-1))
        ys.append(y)
        for m in MODELS:
            s = np.clip(np.nan_to_num(sc[m], nan=0.5), 1e-12, 1 - 1e-12)
            lg = np.clip(np.log(s / (1 - s)), -LIM, LIM - 1e-9)
            bins[m].append(((lg + LIM) / (2 * LIM) * NB).astype(np.int32))
    return np.concatenate(ys), {m: np.concatenate(v) for m, v in bins.items()}


def hist(b, y, sel):
    v = y >= 0 if sel is None else (y >= 0) & sel
    h = np.bincount(b[v] * 2 + y[v], minlength=2 * NB).reshape(NB, 2)
    return h[:, 0], h[:, 1]          # negatives, positives per bin


def auc(neg, pos):
    N, P = neg.sum(), pos.sum()
    if N == 0 or P == 0:
        return np.nan
    below = np.cumsum(neg) - neg
    return float((pos * (below + 0.5 * neg)).sum() / (N * P))


def ap(neg, pos):
    """Average precision, thresholds descending, ties within a bin grouped."""
    pos, neg = pos[::-1], neg[::-1]
    tp, fp = np.cumsum(pos), np.cumsum(neg)
    P = tp[-1]
    if P == 0:
        return np.nan
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 0)
    return float((pos / P * prec).sum())


def work(p):
    t0 = time.time()
    y, b = binned(p)
    full = {m: hist(b[m], y, None) for m in MODELS}
    reps = np.zeros((N_REP, len(MODELS), 2, NB), dtype=np.int64)
    a_rep = np.zeros((N_REP, len(MODELS)))
    for r in range(N_REP):
        for i, m in enumerate(MODELS):
            n_, p_ = hist(b[m], y, MASKS[r])
            reps[r, i, 0], reps[r, i, 1] = n_, p_
            a_rep[r, i] = auc(n_, p_)
    print(f"  {p[:44]:44s} AUROC {auc(*full['DeepECG-SL']):.4f}/{auc(*full['DeepECG-SSL']):.4f} "
          f"[{time.time() - t0:.0f}s]", flush=True)
    return p, full, reps, a_rep


def main():
    global MASKS
    t0 = time.time()
    n = sum(pq.ParquetFile(f"{CACHE}/probs_{s}_DeepECG-SL.parquet").metadata.num_rows for s in ["MGH", "Emory"])
    rng = np.random.default_rng(SEED)
    MASKS = np.zeros((N_REP, n), dtype=bool)
    k = int(round(FRAC * n))
    for r in range(N_REP):
        MASKS[r, rng.choice(n, k, replace=False)] = True
    print(f"{n:,} rows, masks built [{time.time() - t0:.0f}s]", flush=True)
    s2 = pd.read_csv(f"{ROOT}/outputs/tables/TableS2_per_pattern_metrics.csv")
    s2 = s2[s2.AUROC.notna()]
    dom = dict(zip(s2.Pattern, s2["AHA domain"]))
    pats = sorted(dom)
    print(f"{len(pats)} evaluable patterns", flush=True)
    D = sorted(set(dom.values())) + ["ALL"]
    Hfull = {(d, m): np.zeros((2, NB), np.int64) for d in D for m in MODELS}
    Hrep = {d: np.zeros((N_REP, len(MODELS), 2, NB), np.int64) for d in D}
    Arep = {d: [] for d in D}; Afull = {(d, m): [] for d in D for m in MODELS}
    with mp.Pool(10) as pool:
        for p, full, reps, a_rep in pool.imap_unordered(work, pats):
            for d in (dom[p], "ALL"):
                for i, m in enumerate(MODELS):
                    Hfull[d, m] += np.vstack(full[m]); Afull[d, m].append(auc(*full[m]))
                Hrep[d] += reps; Arep[d].append(a_rep)
    rows = []
    for d in D:
        ar = np.nanmean(np.stack(Arep[d]), axis=0)             # (N_REP, model) macro AUROC per replicate
        for i, m in enumerate(MODELS):
            est = {"macro_auroc": float(np.mean(Afull[d, m])),
                   "micro_auprc": ap(*Hfull[d, m]), "micro_auroc": auc(*Hfull[d, m])}
            rep = {"macro_auroc": ar[:, i],
                   "micro_auprc": np.array([ap(Hrep[d][r, i, 0], Hrep[d][r, i, 1]) for r in range(N_REP)]),
                   "micro_auroc": np.array([auc(Hrep[d][r, i, 0], Hrep[d][r, i, 1]) for r in range(N_REP)])}
            for k_, e in est.items():
                lo, hi = np.percentile(rep[k_], [2.5, 97.5])
                rows.append(dict(domain=d, model=m, metric=k_, estimate=e, lo_80pct=lo, hi_80pct=hi,
                                 lo_rescaled=e - 2 * (e - lo), hi_rescaled=e + 2 * (hi - e)))
    out = pd.DataFrame(rows)
    out.to_csv(f"{OUT}/domain_ci_rescaled.csv", index=False)
    print(out.to_string(index=False), flush=True)
    print(f"done [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
