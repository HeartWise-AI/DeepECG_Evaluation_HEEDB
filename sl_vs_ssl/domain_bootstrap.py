#!/usr/bin/env python3
"""
Domain-level paired bootstrap for the SL-minus-SSL macro-AUROC difference.

This is the analysis the Methods prespecify ("Domain-level macro-AUROC has no closed-form
variance, so domain-level differences were assessed by a paired bootstrap under the
resampling scheme described above, recomputing the SL-minus-SSL difference within each
replicate").

Resampling scheme, matching the rest of the paper: 100 replicates, each drawing 80% of
recordings without replacement, percentile bounds at 2.5 and 97.5, seed 42. The SAME
replicate masks are used for every pattern and both models, so the pairing between models
and the correlation across patterns within a domain are both preserved -- which is the
whole point of doing it this way rather than propagating per-pattern standard errors.

AUROC within a replicate is the Mann-Whitney rank-sum with exact midrank tie handling,
evaluated against a sort order computed once per (pattern, model). That makes a replicate
an O(n) pass instead of an O(n log n) re-sort, which is what makes 100 x 77 x 2 tractable.

Output: outputs/tables/TableS6b_domain_paired_bootstrap.csv
"""
import os
import ast
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = os.environ.get("HEEDB_ROOT", "/data/HEEDB")
CACHE = f"{ROOT}/demographics_analysis/cache"
OUT = f"{ROOT}/outputs/tables/TableS6b_domain_paired_bootstrap.csv"
PAIRED = f"{ROOT}/outputs/tables/TableS6_paired_model_comparison.csv"

N_REP = 100
FRAC = 0.80
SEED = 42
MARGIN = 0.01
N_PROC = 12

for node in ast.parse(open(f"{ROOT}/Inputs/constants.py").read()).body:
    if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == "BERT_THRESHOLDS" for t in node.targets):
        BERT_THRESHOLDS = ast.literal_eval(node.value)

MASKS = None       # (N_REP, N) bool, built before fork and inherited copy-on-write
NTOT = None


def col(path, name):
    return pq.ParquetFile(path).read(columns=[name]).column(name) \
             .combine_chunks().to_numpy(zero_copy_only=False)


def load_pattern(p):
    """Pooled (MGH then Emory) label and both models' scores, full length, NaN kept."""
    ys, a_, b_ = [], [], []
    for site in ["MGH", "Emory"]:
        sl = f"{CACHE}/probs_{site}_DeepECG-SL.parquet"
        ss = f"{CACHE}/probs_{site}_DeepECG-SSL.parquet"
        gt = "_bert_gt" if site == "MGH" else "_bert_model"
        raw = col(sl, f"{p}{gt}")
        a = col(sl, f"{p}_sig_model").astype(np.float64)
        b = col(ss, f"{p}_sig_model").astype(np.float64)
        thr = 0.5 if site == "MGH" else BERT_THRESHOLDS[p]["threshold"]
        y = raw >= thr
        ok = ~np.isnan(raw) & ~np.isnan(a) & ~np.isnan(b)
        y = y & ok
        a = np.where(ok, a, np.inf)     # invalid rows sort last and are never selected
        b = np.where(ok, b, np.inf)
        ys.append(y); a_.append(a); b_.append(b); 
        if site == "MGH":
            valid_mgh = ok
        else:
            valid_em = ok
    return (np.concatenate(ys), np.concatenate(a_), np.concatenate(b_),
            np.concatenate([valid_mgh, valid_em]))


def prep(score):
    """Sort order and tie-group starts, computed once per (pattern, model)."""
    ordr = np.argsort(score, kind="stable")
    s = score[ordr]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    return ordr.astype(np.int64), starts


def auc_rep(ordr, starts, y, sel):
    """Midrank Mann-Whitney AUROC on the selected subset. O(n), no re-sort."""
    so = sel[ordr]
    if not so.any():
        return np.nan
    yo = y[ordr] & so
    cs = np.cumsum(so)
    before = np.empty(len(starts), dtype=np.int64)
    before[0] = 0
    before[1:] = cs[starts[1:] - 1]
    k = np.add.reduceat(so.view(np.int8), starts).astype(np.int64)
    npos = np.add.reduceat(yo.view(np.int8), starts).astype(np.int64)
    avg = np.where(k > 0, before + (k + 1) / 2.0, 0.0)
    m = int(yo.sum()); n = int(cs[-1]) - m
    if m < 1 or n < 1:
        return np.nan
    return (float(np.dot(npos, avg)) - m * (m + 1) / 2.0) / (m * n)


def work(p):
    t0 = time.time()
    y, a, b, _ = load_pattern(p)
    oa, sa = prep(a)
    ob, sb = prep(b)
    out = np.empty(N_REP)
    for r in range(N_REP):
        sel = MASKS[r]
        out[r] = auc_rep(oa, sa, y, sel) - auc_rep(ob, sb, y, sel)
    print(f"  {p[:46]:46s} mean d {np.nanmean(out):+.4f} [{time.time()-t0:.0f}s]",
          flush=True)
    return p, out


def main():
    global MASKS, NTOT
    t0 = time.time()
    n_mgh = pq.ParquetFile(f"{CACHE}/probs_MGH_DeepECG-SL.parquet").metadata.num_rows
    n_em = pq.ParquetFile(f"{CACHE}/probs_Emory_DeepECG-SL.parquet").metadata.num_rows
    NTOT = n_mgh + n_em
    k = int(round(FRAC * NTOT))
    print(f"pooled rows {NTOT:,}; {N_REP} replicates of {k:,} (80%, no replacement), "
          f"seed {SEED}", flush=True)

    rng = np.random.default_rng(SEED)
    MASKS = np.zeros((N_REP, NTOT), dtype=bool)
    for r in range(N_REP):
        MASKS[r, rng.choice(NTOT, k, replace=False)] = True
    print(f"masks built [{time.time()-t0:.0f}s]", flush=True)

    paired = pd.read_csv(PAIRED)
    ev = paired[paired["p"].notna()]
    pats = ev["pattern"].tolist()
    dom_of = dict(zip(ev["pattern"], ev["domain"]))
    print(f"{len(pats)} evaluable patterns", flush=True)

    from multiprocessing import Pool
    res = {}
    with Pool(N_PROC) as pool:
        for p, arr in pool.imap_unordered(work, pats, chunksize=1):
            res[p] = arr

    # domain macro-average of the per-pattern paired differences, per replicate
    rows = []
    for d in ev["domain"].unique():
        ps = [p for p in pats if dom_of[p] == d]
        M = np.vstack([res[p] for p in ps])            # (n_patterns, N_REP)
        per_rep = np.nanmean(M, axis=0)                # domain diff in each replicate
        point = float(ev.loc[ev["domain"] == d, "diff"].mean())
        lo, hi = np.nanpercentile(per_rep, [2.5, 97.5])
        rows.append(dict(domain=d, n_patterns=len(ps), diff=point,
                         ci_lo=float(lo), ci_hi=float(hi),
                         boot_mean=float(np.nanmean(per_rep)),
                         equivalent=bool(lo > -MARGIN and hi < MARGIN),
                         excludes_zero=bool(lo > 0 or hi < 0)))
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    pd.set_option("display.width", 200)
    print("\n" + out.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
    print(f"\nwrote {OUT}  [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
