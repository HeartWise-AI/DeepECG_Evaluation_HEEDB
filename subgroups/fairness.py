"""Subgroup model performance ("fairness").

Per diagnosis (77), per site (MGH/Emory), per model (DeepECG-SL vs DeepECG-SSL),
stratified by sex / race / age band / 5-year calendar bin:
    n, n_pos, prevalence, AUC, sensitivity, specificity — each with a 95% CI.

Ground truth (see validate_gt_proxy.py):
    MGH   : *_bert_gt                                    (true label)
    Emory : *_bert_model >= BERT_THRESHOLDS[p].threshold (proxy — no bert_gt exists)
The two are NOT the same estimand. validate_gt_proxy.py quantifies the gap on MGH.

Binary prediction: *_sig_model >= threshold from *_heedb_pooled.json (the operating
point the team already uses).

CONFIDENCE INTERVALS. Bootstrap CIs were considered. A bootstrap over ~8.6k
subgroup cells on 10.2 M rows is not tractable and would add nothing at these n, so:
    AUC          -> DeLong (Sun & Xu 2014 fast form). This is the asymptotically
                    exact version of what the bootstrap estimates, at one sort/cell.
    sens/spec/prev -> Wilson score interval.
Both behave correctly in the small race cells, which is the only place CI width is
load-bearing.

SUPPRESSION (authors' decision): every OMB race category is reported in the cohort description, but
a performance metric is only emitted where the cell can support one. Cells below the
floor are kept as rows with n, and the metric is null + a reason — never silently
dropped, so a reader can see the group exists and was too small to measure.

Output: cache/fairness_cells.parquet (long format, one row per cell)
        FAIRNESS_SUMMARY.txt          (the readable gap report)
"""
import os
import ast
import json
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = os.environ.get("HEEDB_ROOT", "/data/HEEDB")
CACHE = f"{ROOT}/demographics_analysis/cache"

MIN_N = 100      # a cell needs this many ECGs...
MIN_CLASS = 20   # ...and this many in EACH class, or no metric is emitted
Z = 1.959964

STRATA = ["sex", "race", "age_band", "cal_bin"]

for node in ast.parse(open(f"{ROOT}/Inputs/constants.py").read()).body:
    if isinstance(node, ast.Assign) and any(
        getattr(t, "id", None) == "BERT_THRESHOLDS" for t in node.targets
    ):
        BERT_THRESHOLDS = ast.literal_eval(node.value)

POOLED = {
    "DeepECG-SSL": json.load(open(f"{ROOT}/Inputs/wcr_77_classes_heedb_pooled.json")),
    "DeepECG-SL": json.load(open(f"{ROOT}/Inputs/efficientnetv2_77_classes_heedb_pooled.json")),
}


# ------------------------------------------------------------------ statistics
def _midrank(x):
    """Midranks (ties averaged) — the core of the fast DeLong form."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    r = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j < n - 1 and xs[j + 1] == xs[i]:
            j += 1
        r[i:j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1
    out = np.empty(n, dtype=np.float64)
    out[order] = r
    return out


def auc_delong(pos, neg):
    """AUC + DeLong standard error. pos/neg are 1-D score arrays."""
    m, n = len(pos), len(neg)
    if m == 0 or n == 0:
        return float("nan"), float("nan")
    tz = _midrank(np.concatenate([pos, neg]))
    tx = _midrank(pos)
    ty = _midrank(neg)
    auc = (tz[:m].sum() - m * (m + 1) / 2.0) / (m * n)
    v01 = (tz[:m] - tx) / n            # positives' structural component
    v10 = 1.0 - (tz[m:] - ty) / m      # negatives' structural component
    var = v01.var(ddof=1) / m + v10.var(ddof=1) / n if (m > 1 and n > 1) else float("nan")
    return float(auc), float(np.sqrt(var)) if var == var and var >= 0 else float("nan")


def wilson(k, n):
    """Wilson score interval for a proportion — correct at small n, unlike normal."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return float(p), float(max(0.0, c - h)), float(min(1.0, c + h))


# ------------------------------------------------------------------ data
def load_site(site, model):
    """Probability parquet aligned row-for-row with cohort demographics."""
    pf = pq.ParquetFile(f"{CACHE}/probs_{site}_{model}.parquet")
    names = pf.schema_arrow.names
    pats = sorted(n[: -len("_sig_model")] for n in names if n.endswith("_sig_model"))

    gt_suffix = "_bert_gt" if f"{pats[0]}_bert_gt" in names else "_bert_model"
    cols = ["basename"] + [f"{p}_sig_model" for p in pats] + [f"{p}{gt_suffix}" for p in pats]
    tbl = pf.read(columns=cols)
    base = tbl.column("basename").combine_chunks().to_numpy(zero_copy_only=False)

    coh = pd.read_parquet(
        f"{CACHE}/cohort.parquet",
        columns=["basename", "source"] + STRATA,
    )
    coh = coh[coh.source == site].set_index("basename")
    coh = coh.reindex(base)   # align demographics to the probability rows

    missing = int(coh[STRATA[0]].isna().sum() + coh.index.isna().sum())
    demo = {s: coh[s].astype("object").to_numpy() for s in STRATA}
    return tbl, pats, gt_suffix, demo, len(base), missing


def col(tbl, name):
    return tbl.column(name).combine_chunks().to_numpy(zero_copy_only=False)


rows = []
t0 = time.time()

# optional CLI filter: `python3 fairness.py Emory` / `python3 fairness.py MGH`
SITES = [s for s in ["MGH", "Emory"] if not sys.argv[1:] or s in sys.argv[1:]]
OUT_TAG = "" if len(SITES) == 2 else f"_{'_'.join(SITES)}"

for site in SITES:
    for model in ["DeepECG-SSL", "DeepECG-SL"]:
        tbl, pats, gt_suffix, demo, n_rows, n_unmatched = load_site(site, model)
        print(f"\n=== {site} / {model}: {n_rows:,} ECGs "
              f"({n_unmatched:,} not matched to cohort) [{time.time()-t0:.0f}s]", flush=True)

        for di, p in enumerate(pats):
            score = col(tbl, f"{p}_sig_model").astype(np.float64)
            raw = col(tbl, f"{p}{gt_suffix}")

            if gt_suffix == "_bert_gt":
                y = raw >= 0.5                       # MGH: the true label
            else:
                y = raw >= BERT_THRESHOLDS[p]["threshold"]   # Emory: the proxy
            valid = ~np.isnan(raw) & ~np.isnan(score)

            op = POOLED[model].get(p, {}).get("threshold")
            pred = score >= op if op is not None else None

            for var in STRATA:
                g = demo[var]
                for lvl in pd.unique(g[valid]):
                    if lvl is None or (isinstance(lvl, float) and np.isnan(lvl)):
                        lvl_mask = pd.isna(g) & valid
                        lvl_name = "Missing"
                    else:
                        lvl_mask = (g == lvl) & valid
                        lvl_name = str(lvl)

                    n = int(lvl_mask.sum())
                    yy = y[lvl_mask]
                    npos = int(yy.sum())
                    nneg = n - npos

                    prev, prev_lo, prev_hi = wilson(npos, n)
                    rec = {
                        "site": site, "model": model, "diagnosis": p,
                        "stratum": var, "level": lvl_name,
                        "n": n, "n_pos": npos,
                        "prevalence": prev, "prev_lo": prev_lo, "prev_hi": prev_hi,
                        "gt_source": "bert_gt" if gt_suffix == "_bert_gt" else "bert_model_proxy",
                        "auc": None, "auc_lo": None, "auc_hi": None,
                        "sens": None, "sens_lo": None, "sens_hi": None,
                        "spec": None, "spec_lo": None, "spec_hi": None,
                        "suppressed": True, "reason": None,
                    }

                    if n < MIN_N:
                        rec["reason"] = f"n<{MIN_N}"
                    elif npos < MIN_CLASS or nneg < MIN_CLASS:
                        rec["reason"] = f"fewer than {MIN_CLASS} in a class (pos={npos}, neg={nneg})"
                    else:
                        ss = score[lvl_mask]
                        auc, se = auc_delong(ss[yy], ss[~yy])
                        rec["auc"] = auc
                        if se == se:
                            rec["auc_lo"] = max(0.0, auc - Z * se)
                            rec["auc_hi"] = min(1.0, auc + Z * se)
                        if pred is not None:
                            pp = pred[lvl_mask]
                            se_, se_lo, se_hi = wilson(int((yy & pp).sum()), npos)
                            sp_, sp_lo, sp_hi = wilson(int((~yy & ~pp).sum()), nneg)
                            rec.update(sens=se_, sens_lo=se_lo, sens_hi=se_hi,
                                       spec=sp_, spec_lo=sp_lo, spec_hi=sp_hi)
                        rec["suppressed"] = False
                    rows.append(rec)

            if (di + 1) % 20 == 0:
                print(f"  {di+1}/{len(pats)} diagnoses [{time.time()-t0:.0f}s]", flush=True)

        del tbl

df = pd.DataFrame(rows)
df.to_parquet(f"{CACHE}/fairness_cells{OUT_TAG}.parquet", index=False, compression="zstd")
print(f"\nwrote {CACHE}/fairness_cells{OUT_TAG}.parquet — {len(df):,} cells "
      f"({int((~df.suppressed).sum()):,} with a metric, "
      f"{int(df.suppressed.sum()):,} suppressed) [{time.time()-t0:.0f}s]")
