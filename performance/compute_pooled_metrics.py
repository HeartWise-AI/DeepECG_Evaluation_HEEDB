"""
Compute POOLED (MGH + Emory) HEEDB point-estimate metrics per model.

MGH ground truth = existing *_bert_gt columns.
Emory ground truth = threshold(*_bert_model, BERT_THRESHOLDS)  -- exactly how the
pipeline derives GT in memory (and how MGH's _bert_gt was originally produced).
Predictions = *_sig_model for both sites.

Output structure mirrors the pipeline JSON (compute_ci_from_probabilities.compute_metrics)
so the existing figure notebook consumes it unchanged. No bootstrap (manuscript reports
point estimates only).
"""
import sys, time, json
sys.path.insert(0, '/app')
import numpy as np
import pandas as pd
import pyarrow.csv as pc
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, roc_curve
from utils.constants import ECG_PATTERNS, ECG_CATEGORIES, BERT_THRESHOLDS

N_BOOTSTRAP = 100
SAMPLE_FRACTION = 0.8
N_JOBS = 24
SEED = 42

PAT = list(ECG_PATTERNS)
THR = np.array([BERT_THRESHOLDS[p]['threshold'] for p in PAT], dtype=np.float32)
GT_COLS  = [f"{p}_bert_gt" for p in PAT]
BM_COLS  = [f"{p}_bert_model" for p in PAT]
SIG_COLS = [f"{p}_sig_model" for p in PAT]

MODELS = {
    "wcr_77_classes": {  # DeepECG-SSL
        "mgh":   "/app/outputs/wcr_77_classes_20251130_ecg_machine_diagnosis_probabilities.csv",
        "emory": "/app/outputs/wcr_77_classes_20260327_ecg_machine_diagnosis_probabilities.csv",
    },
    "efficientnetv2_77_classes": {  # DeepECG-SL
        "mgh":   "/app/outputs/efficientnetv2_77_classes_20251201_ecg_machine_diagnosis_probabilities.csv",
        "emory": "/app/outputs/efficientnetv2_77_classes_20260328_ecg_machine_diagnosis_probabilities.csv",
    },
}


def _read(path, cols):
    tb = pc.read_csv(path, convert_options=pc.ConvertOptions(include_columns=cols))
    return tb.to_pandas()


def load_site(path, emory):
    if emory:
        df = _read(path, BM_COLS + SIG_COLS)
        gt = (df[BM_COLS].to_numpy(np.float32) >= THR).astype(np.int8)
    else:
        df = _read(path, GT_COLS + SIG_COLS)
        gt = df[GT_COLS].to_numpy(np.float32).astype(np.int8)
    pred = df[SIG_COLS].to_numpy(np.float32)
    return gt, pred


def compute_best_threshold(gt, pred):
    fpr, tpr, thresholds = roc_curve(gt, pred)
    return float(thresholds[np.argmax(tpr - fpr)])


def compute_metrics(GT, PRED):
    """GT, PRED: (n, 77) arrays in ECG_PATTERNS order."""
    idx = {p: i for i, p in enumerate(PAT)}
    n = len(GT)
    metrics = {}
    for category, patterns in ECG_CATEGORIES.items():
        cols = [p for p in patterns if p in idx and GT[:, idx[p]].sum() > 0]
        if not cols:
            metrics[category] = {k: np.nan for k in
                ["macro_auc","macro_auprc","macro_f1","micro_auc","micro_auprc",
                 "micro_f1","threshold","prevalence_gt %","prevalence_pred %"]}
            continue
        aucs, auprcs, f1s = [], [], []
        for p in cols:
            j = idx[p]
            g = GT[:, j]; pr = PRED[:, j]
            auc = roc_auc_score(g, pr)
            auprc = average_precision_score(g, pr)
            th = compute_best_threshold(g, pr)
            f1 = f1_score(g, pr >= th)
            metrics[p] = {
                "auc": auc, "auprc": auprc, "threshold": th, "f1": f1,
                "prevalence_gt %": g.sum() / n * 100,
                "prevalence_pred %": (pr >= th).sum() / n * 100,
            }
            aucs.append(auc); auprcs.append(auprc); f1s.append(f1)
        jj = [idx[p] for p in cols]
        rg = GT[:, jj].ravel(); rp = PRED[:, jj].ravel()
        mth = compute_best_threshold(rg, rp)
        metrics[category] = {
            "macro_auc": float(np.mean(aucs)), "macro_auprc": float(np.mean(auprcs)),
            "macro_f1": float(np.mean(f1s)),
            "micro_auc": roc_auc_score(rg, rp, average="micro"),
            "micro_auprc": average_precision_score(rg, rp, average="micro"),
            "micro_f1": f1_score(rg, rp >= mth, average="micro"),
            "threshold": mth,
            "prevalence_gt %": rg.sum() / len(rg) * 100,
            "prevalence_pred %": (rp >= mth).sum() / len(rp) * 100,
        }
    return metrics


def _bootstrap_iter(GT, PRED, n, n_sub, seed):
    rng = np.random.RandomState(seed)
    idx = rng.choice(n, size=n_sub, replace=False)
    try:
        return compute_metrics(GT[idx], PRED[idx])
    except Exception:
        return None


def enrich_with_ci(metrics, boot):
    """Add _ci_lower/_ci_upper (2.5/97.5 pct) for every numeric leaf metric."""
    for key, val in list(metrics.items()):
        if not isinstance(val, dict):
            continue
        add = {}
        for mk, mv in val.items():
            if mk.endswith(("_ci_lower", "_ci_upper")) or not isinstance(mv, (int, float, np.floating)):
                continue
            vals = [b[key][mk] for b in boot
                    if b and key in b and mk in b[key]
                    and isinstance(b[key][mk], (int, float, np.floating)) and not np.isnan(b[key][mk])]
            if vals:
                add[f"{mk}_ci_lower"] = float(np.percentile(vals, 2.5))
                add[f"{mk}_ci_upper"] = float(np.percentile(vals, 97.5))
            else:
                add[f"{mk}_ci_lower"] = np.nan
                add[f"{mk}_ci_upper"] = np.nan
        val.update(add)


class NaNSafe(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, float) and np.isnan(o): return None
        if isinstance(o, np.floating): return float(o)
        if isinstance(o, np.integer): return int(o)
        return super().default(o)


def main():
    for model, paths in MODELS.items():
        t = time.time()
        print(f"\n=== {model} ===", flush=True)
        gtm, prm = load_site(paths["mgh"], emory=False)
        print(f"  MGH:   {len(gtm):,} rows  ({time.time()-t:.0f}s)", flush=True)
        gte, pre = load_site(paths["emory"], emory=True)
        print(f"  Emory: {len(gte):,} rows", flush=True)
        GT = np.vstack([gtm, gte]); PRED = np.vstack([prm, pre])
        del gtm, prm, gte, pre
        n = len(GT); n_sub = int(n * SAMPLE_FRACTION)
        print(f"  POOLED: {n:,} rows  -> point estimates...", flush=True)
        m = compute_metrics(GT, PRED)
        print(f"  bootstrap: {N_BOOTSTRAP} iters x {N_JOBS} workers on {n_sub:,}/it ...", flush=True)
        boot = Parallel(n_jobs=N_JOBS, prefer="processes")(
            delayed(_bootstrap_iter)(GT, PRED, n, n_sub, SEED + i) for i in range(N_BOOTSTRAP))
        boot = [b for b in boot if b is not None]
        print(f"  completed {len(boot)}/{N_BOOTSTRAP} bootstrap iters; enriching CIs...", flush=True)
        enrich_with_ci(m, boot)
        out = f"/app/outputs/{model}_heedb_pooled.json"
        json.dump(m, open(out, "w"), indent=2, cls=NaNSafe)
        print(f"  saved {out}  ({time.time()-t:.0f}s total)", flush=True)
        for c in ECG_CATEGORIES:
            e = m[c]
            print(f"    {c:35s} macroAUC={e['macro_auc']:.4f} "
                  f"[{e.get('macro_auc_ci_lower',float('nan')):.4f}-{e.get('macro_auc_ci_upper',float('nan')):.4f}] "
                  f"microAUC={e['micro_auc']:.4f}", flush=True)
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
