#!/usr/bin/env python3
"""
Paired SL-vs-SSL comparison prespecified in the Methods.

Methods (Statistical analysis) promise: paired DeLong on identical recordings, reported as
the AUROC difference with a two-sided 95% CI, Benjamini-Hochberg across evaluable patterns
at FDR 5%, and an equivalence verdict against a prespecified +/-0.01 AUROC margin.
Results currently infer separation from overlap between the two models' marginal intervals,
which is what the Methods paragraph explicitly disowns.

Ground truth follows fairness.py exactly:
    MGH   : {p}_bert_gt >= 0.5                              (the label)
    Emory : {p}_bert_model >= BERT_THRESHOLDS[p].threshold  (the proxy; no bert_gt exists)
Score is {p}_sig_model. Rows of the SL and SSL parquets are in identical basename order
(verified), so pooling is a concatenation, not a join.

Output: outputs/tables/TableS6_paired_model_comparison.csv
"""
import os
import ast
import time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata, norm

ROOT = os.environ.get("HEEDB_ROOT", "/data/HEEDB")
CACHE = f"{ROOT}/demographics_analysis/cache"
OUT = f"{ROOT}/outputs/tables/TableS6_paired_model_comparison.csv"

MARGIN = 0.01      # prespecified equivalence margin, AUROC
FDR = 0.05
Z = 1.959963985

for node in ast.parse(open(f"{ROOT}/Inputs/constants.py").read()).body:
    if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == "BERT_THRESHOLDS" for t in node.targets):
        BERT_THRESHOLDS = ast.literal_eval(node.value)


def fast_delong(pos, neg):
    """AUCs and the DeLong covariance for k correlated ROC curves on the same sample.

    pos, neg: (k, m) and (k, n) score arrays. Sun & Xu (2014) midrank form.
    """
    k, m = pos.shape
    n = neg.shape[1]
    tx = np.empty((k, m)); ty = np.empty((k, n)); tz = np.empty((k, m + n))
    for r in range(k):
        tx[r] = rankdata(pos[r])
        ty[r] = rankdata(neg[r])
        tz[r] = rankdata(np.concatenate([pos[r], neg[r]]))
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    return aucs, np.atleast_2d(cov)


def bh(p):
    """Benjamini-Hochberg adjusted p values (monotone step-up)."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[o] = np.clip(q, 0, 1)
    return out


def load(site, model, pats):
    pf = pq.ParquetFile(f"{CACHE}/probs_{site}_{model}.parquet")
    names = set(pf.schema_arrow.names)
    gt = "_bert_gt" if f"{pats[0]}_bert_gt" in names else "_bert_model"
    return pf, gt


def col(pf, name):
    return pf.read(columns=[name]).column(name).combine_chunks().to_numpy(zero_copy_only=False)


def main():
    t0 = time.time()
    pf0 = pq.ParquetFile(f"{CACHE}/probs_MGH_DeepECG-SL.parquet")
    pats = sorted(n[:-len("_sig_model")] for n in pf0.schema_arrow.names
                  if n.endswith("_sig_model"))
    print(f"{len(pats)} patterns", flush=True)

    handles = {}
    for site in ["MGH", "Emory"]:
        for model in ["DeepECG-SL", "DeepECG-SSL"]:
            handles[(site, model)] = load(site, model, pats)

    tax = pd.read_csv(f"{ROOT}/outputs/tables/TableS1_AHA_taxonomy.csv")
    domain = dict(zip(tax["Diagnostic pattern"], tax["AHA domain"]))

    rows = []
    for i, p in enumerate(pats, 1):
        ys, sl, ssl = [], [], []
        for site in ["MGH", "Emory"]:
            pf_sl, gt = handles[(site, "DeepECG-SL")]
            pf_ss, _ = handles[(site, "DeepECG-SSL")]
            raw = col(pf_sl, f"{p}{gt}")
            a = col(pf_sl, f"{p}_sig_model").astype(np.float64)
            b = col(pf_ss, f"{p}_sig_model").astype(np.float64)
            y = raw >= (0.5 if gt == "_bert_gt" else BERT_THRESHOLDS[p]["threshold"])
            ok = ~np.isnan(raw) & ~np.isnan(a) & ~np.isnan(b)
            ys.append(y[ok]); sl.append(a[ok]); ssl.append(b[ok])
        y = np.concatenate(ys); a = np.concatenate(sl); b = np.concatenate(ssl)
        npos, nneg = int(y.sum()), int((~y).sum())
        rec = {"pattern": p, "domain": domain.get(p, ""), "n": len(y),
               "n_pos": npos, "n_neg": nneg}
        if npos < 20 or nneg < 20:
            rec["reason"] = "fewer than 20 in a class"
            rows.append(rec)
            print(f"  [{i}/{len(pats)}] {p[:44]:44s} SKIP ({npos} pos)", flush=True)
            continue
        pos = np.vstack([a[y], b[y]])
        neg = np.vstack([a[~y], b[~y]])
        aucs, cov = fast_delong(pos, neg)
        del pos, neg
        diff = aucs[0] - aucs[1]
        var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
        se = float(np.sqrt(var)) if var > 0 else np.nan
        z = diff / se if se and se == se and se > 0 else np.nan
        rec.update(auc_sl=aucs[0], auc_ssl=aucs[1], diff=diff, se=se,
                   ci_lo=diff - Z * se, ci_hi=diff + Z * se, z=z,
                   p=2 * norm.sf(abs(z)) if z == z else np.nan)
        rows.append(rec)
        print(f"  [{i}/{len(pats)}] {p[:44]:44s} SL {aucs[0]:.4f} SSL {aucs[1]:.4f} "
              f"d {diff:+.4f} ({rec['ci_lo']:+.4f},{rec['ci_hi']:+.4f}) "
              f"p {rec['p']:.3g}  [{time.time()-t0:.0f}s]", flush=True)

    df = pd.DataFrame(rows)
    ev = df["p"].notna()
    df.loc[ev, "p_bh"] = bh(df.loc[ev, "p"].values)
    df["significant_bh"] = df["p_bh"] < FDR
    df["exceeds_margin"] = df["diff"].abs() > MARGIN
    # equivalent = the whole CI lies inside +/- margin
    df["equivalent"] = (df["ci_lo"] > -MARGIN) & (df["ci_hi"] < MARGIN)
    df.to_csv(OUT, index=False)

    e = df[ev]
    print("\n" + "=" * 78)
    print(f"evaluable patterns                              {len(e)}")
    print(f"significant after Benjamini-Hochberg (FDR 5%)   {int(e.significant_bh.sum())}")
    print(f"|difference| > {MARGIN} AUROC                        {int(e.exceeds_margin.sum())}")
    print(f"equivalent (whole CI within +/-{MARGIN})            {int(e.equivalent.sum())}")
    print(f"significant BUT equivalent                      "
          f"{int((e.significant_bh & e.equivalent).sum())}")
    print(f"DeepECG-SL higher                               {int((e['diff'] > 0).sum())}")
    print(f"median signed difference (SL - SSL)             {e['diff'].median():+.4f}")
    print(f"median |difference|                             {e['diff'].abs().median():.4f}")
    print("=" * 78)
    print(f"\nwrote {OUT}  [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
