"""Is the MGH-vs-Emory ground-truth asymmetry acceptable?

MGH ground truth is `*_bert_gt`. Emory has no `bert_gt` column, so its ground truth
must be a PROXY: `*_bert_model >= BERT_THRESHOLDS[pattern]`. Those are not the same
estimand, which could threaten any cross-site comparison.

It can be tested: MGH carries BOTH columns, so the proxy can be scored against the truth on
10.2 M real ECGs. This script does that, per diagnosis, and reports the two things
that actually decide the question:

  1. Does the proxy recover the label?      -> sens / spec / PPV / kappa / prevalence
  2. Does the proxy change the ANSWER?      -> AUC and sens/spec of the ECG models
                                               measured under true GT vs under proxy GT

(2) is the one that matters. A proxy can disagree with the truth on individual ECGs
and still yield the same performance estimate; conversely a proxy that mostly agrees
can still shift prevalence enough to distort subgroup metrics. Only the delta on the
metric we actually report tells us whether Emory's numbers mean the same thing as
MGH's.

Output: GT_PROXY_VALIDATION.txt + gt_proxy_validation.json
"""
import os
import ast
import json
import time

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

ROOT = os.environ.get("HEEDB_ROOT", "/data/HEEDB")
CACHE = f"{ROOT}/demographics_analysis/cache"

# BERT_THRESHOLDS must be parsed statically: constants.py imports the model package,
# which is not installed on this host.
for node in ast.parse(open(f"{ROOT}/Inputs/constants.py").read()).body:
    if isinstance(node, ast.Assign) and any(
        getattr(t, "id", None) == "BERT_THRESHOLDS" for t in node.targets
    ):
        BERT_THRESHOLDS = ast.literal_eval(node.value)

POOLED = {
    "DeepECG-SSL": json.load(open(f"{ROOT}/Inputs/wcr_77_classes_heedb_pooled.json")),
    "DeepECG-SL": json.load(open(f"{ROOT}/Inputs/efficientnetv2_77_classes_heedb_pooled.json")),
}

t0 = time.time()
ssl_f = pq.ParquetFile(f"{CACHE}/probs_MGH_DeepECG-SSL.parquet")
sl_f = pq.ParquetFile(f"{CACHE}/probs_MGH_DeepECG-SL.parquet")
names = ssl_f.schema_arrow.names
PATTERNS = sorted(n[: -len("_bert_gt")] for n in names if n.endswith("_bert_gt"))
assert len(PATTERNS) == 77, len(PATTERNS)

print(f"loading MGH probabilities ({len(PATTERNS)} patterns)...", flush=True)
gt_cols = [f"{p}_bert_gt" for p in PATTERNS]
bm_cols = [f"{p}_bert_model" for p in PATTERNS]
sig_cols = [f"{p}_sig_model" for p in PATTERNS]

GT = ssl_f.read(columns=gt_cols)
BM = ssl_f.read(columns=bm_cols)
SIG = {
    "DeepECG-SSL": ssl_f.read(columns=sig_cols),
    "DeepECG-SL": sl_f.read(columns=sig_cols),
}
n = GT.num_rows
print(f"  {n:,} MGH ECGs loaded ({time.time()-t0:.0f}s)", flush=True)


def col(tbl, name):
    return tbl.column(name).combine_chunks().to_numpy(zero_copy_only=False)


rows = []
for i, p in enumerate(PATTERNS):
    truth_raw = col(GT, f"{p}_bert_gt")
    bm = col(BM, f"{p}_bert_model")

    # bert_gt is 0/1-valued but stored float; NaN = label genuinely absent.
    ok = ~np.isnan(truth_raw) & ~np.isnan(bm)
    truth = truth_raw[ok] >= 0.5
    proxy = bm[ok] >= BERT_THRESHOLDS[p]["threshold"]

    tp = int(np.sum(truth & proxy))
    fp = int(np.sum(~truth & proxy))
    fn = int(np.sum(truth & ~proxy))
    tn = int(np.sum(~truth & ~proxy))
    m = tp + fp + fn + tn

    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    ppv = tp / (tp + fp) if tp + fp else float("nan")
    agree = (tp + tn) / m if m else float("nan")

    # Cohen's kappa: agreement corrected for chance. Raw agreement is misleading
    # here because most of these diagnoses are very rare.
    pe = ((tp + fn) * (tp + fp) + (fn + tn) * (fp + tn)) / (m * m) if m else float("nan")
    kappa = (agree - pe) / (1 - pe) if m and pe < 1 else float("nan")

    prev_true = (tp + fn) / m if m else float("nan")
    prev_proxy = (tp + fp) / m if m else float("nan")

    rec = {
        "pattern": p,
        "n": m,
        "n_nan_gt": int(np.sum(np.isnan(truth_raw))),
        "prev_true_pct": 100 * prev_true,
        "prev_proxy_pct": 100 * prev_proxy,
        "prev_ratio": (prev_proxy / prev_true) if prev_true else float("nan"),
        "sens": sens, "spec": spec, "ppv": ppv,
        "agreement": agree, "kappa": kappa,
    }

    # The decision-relevant part: does swapping GT change the reported metric?
    both = truth.any() and (~truth).any()
    for model in ("DeepECG-SSL", "DeepECG-SL"):
        s = col(SIG[model], f"{p}_sig_model")[ok]
        thr = POOLED[model].get(p, {}).get("threshold")
        auc_t = roc_auc_score(truth, s) if both else float("nan")
        auc_p = roc_auc_score(proxy, s) if proxy.any() and (~proxy).any() else float("nan")
        rec[f"{model}_auc_true_gt"] = auc_t
        rec[f"{model}_auc_proxy_gt"] = auc_p
        rec[f"{model}_auc_delta"] = auc_p - auc_t

        if thr is not None:
            pred = s >= thr
            for tag, y in (("true", truth), ("proxy", proxy)):
                t_p = np.sum(y & pred)
                t_n = np.sum(~y & ~pred)
                rec[f"{model}_sens_{tag}"] = float(t_p / y.sum()) if y.sum() else float("nan")
                rec[f"{model}_spec_{tag}"] = float(t_n / (~y).sum()) if (~y).sum() else float("nan")
            rec[f"{model}_sens_delta"] = rec[f"{model}_sens_proxy"] - rec[f"{model}_sens_true"]
            rec[f"{model}_spec_delta"] = rec[f"{model}_spec_proxy"] - rec[f"{model}_spec_true"]

    rows.append(rec)
    if (i + 1) % 10 == 0:
        print(f"  {i+1}/77 patterns ({time.time()-t0:.0f}s)", flush=True)

with open(f"{CACHE}/gt_proxy_validation.json", "w") as f:
    json.dump(rows, f, indent=1)

# ------------------------------------------------------------------ report
O = []


def w(s=""):
    O.append(s)
    print(s)


kap = np.array([r["kappa"] for r in rows], dtype=float)
dssl = np.array([r["DeepECG-SSL_auc_delta"] for r in rows], dtype=float)
dsl = np.array([r["DeepECG-SL_auc_delta"] for r in rows], dtype=float)
pr = np.array([r["prev_ratio"] for r in rows], dtype=float)


def nn(a):
    return a[~np.isnan(a)]


w("=" * 100)
w("GROUND-TRUTH PROXY VALIDATION — measured on MGH, which has BOTH bert_gt and bert_model")
w("")
w("  TRUE  GT (what MGH uses)  :  *_bert_gt")
w("  PROXY GT (what Emory must):  *_bert_model >= BERT_THRESHOLDS[pattern]")
w("")
w(f"  n = {n:,} MGH ECGs, 77 diagnoses")
w("=" * 100)
w("")
w("HOW WELL DOES THE PROXY RECOVER THE LABEL?")
w(f"  Cohen's kappa   median {np.median(nn(kap)):.3f}   "
  f"IQR [{np.percentile(nn(kap),25):.3f}–{np.percentile(nn(kap),75):.3f}]   "
  f"min {np.nanmin(kap):.3f}   max {np.nanmax(kap):.3f}")
w(f"  kappa >= 0.8 (near-perfect) : {int(np.sum(nn(kap) >= 0.8)):>3d} / 77 diagnoses")
w(f"  kappa 0.6–0.8 (substantial) : {int(np.sum((nn(kap) >= 0.6) & (nn(kap) < 0.8))):>3d} / 77")
w(f"  kappa 0.4–0.6 (moderate)    : {int(np.sum((nn(kap) >= 0.4) & (nn(kap) < 0.6))):>3d} / 77")
w(f"  kappa <  0.4 (poor)         : {int(np.sum(nn(kap) < 0.4)):>3d} / 77")
w("")
w("DOES SWAPPING GT CHANGE THE REPORTED AUC?   (proxy AUC − true AUC)")
for tag, d in (("DeepECG-SSL", dssl), ("DeepECG-SL", dsl)):
    v = nn(d)
    w(f"  {tag:<12s} median {np.median(v):+.4f}   "
      f"mean |Δ| {np.mean(np.abs(v)):.4f}   "
      f"worst |Δ| {np.max(np.abs(v)):.4f}   "
      f"|Δ|>0.05 on {int(np.sum(np.abs(v) > 0.05))} / 77")
w("")
w("PREVALENCE DISTORTION  (proxy prevalence / true prevalence; 1.0 = no shift)")
v = nn(pr)
w(f"  median {np.median(v):.2f}×   IQR [{np.percentile(v,25):.2f}–{np.percentile(v,75):.2f}]×   "
  f"max {np.max(v):.1f}×")
w(f"  proxy over-calls by >2× on {int(np.sum(v > 2))} / 77 diagnoses")
w("")
w("=" * 100)
w("WORST 15 DIAGNOSES BY |AUC shift| (DeepECG-SSL) — these are where Emory's numbers")
w("would be least comparable to MGH's")
w("=" * 100)
w(f"{'diagnosis':<38s}{'kappa':>7s}{'prev_true%':>11s}{'prev_prox%':>11s}"
  f"{'AUC_true':>9s}{'AUC_prox':>9s}{'ΔAUC':>8s}")
for r in sorted(rows, key=lambda r: -abs(r["DeepECG-SSL_auc_delta"]
                                         if not np.isnan(r["DeepECG-SSL_auc_delta"]) else 0))[:15]:
    w(f"{r['pattern'][:37]:<38s}{r['kappa']:>7.3f}{r['prev_true_pct']:>11.3f}"
      f"{r['prev_proxy_pct']:>11.3f}{r['DeepECG-SSL_auc_true_gt']:>9.3f}"
      f"{r['DeepECG-SSL_auc_proxy_gt']:>9.3f}{r['DeepECG-SSL_auc_delta']:>+8.3f}")

w("")
w("=" * 100)
w("ALL 77 DIAGNOSES")
w("=" * 100)
w(f"{'diagnosis':<38s}{'n_pos':>9s}{'kappa':>7s}{'sens':>7s}{'spec':>7s}{'ppv':>7s}"
  f"{'prevR':>7s}{'ΔAUC_SSL':>10s}{'ΔAUC_SL':>10s}")
for r in sorted(rows, key=lambda r: -r["prev_true_pct"]):
    w(f"{r['pattern'][:37]:<38s}{int(r['prev_true_pct']*r['n']/100):>9,}"
      f"{r['kappa']:>7.3f}{r['sens']:>7.3f}{r['spec']:>7.3f}{r['ppv']:>7.3f}"
      f"{r['prev_ratio']:>7.2f}{r['DeepECG-SSL_auc_delta']:>+10.3f}"
      f"{r['DeepECG-SL_auc_delta']:>+10.3f}")

with open(f"{ROOT}/demographics_analysis/GT_PROXY_VALIDATION.txt", "w") as f:
    f.write("\n".join(O) + "\n")
print(f"\nwrote GT_PROXY_VALIDATION.txt ({time.time()-t0:.0f}s)")
