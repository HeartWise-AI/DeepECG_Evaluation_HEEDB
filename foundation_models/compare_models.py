"""
Head-to-head: DeepECG-SL / DeepECG-SSL / ECG-FM / ECGFounder on the pooled
HEEDB cohort (MGH + Emory), over the 14 labels all four models can express.

Four-model head-to-head on the 14 shared diagnoses.

Design decisions that matter for the result
-------------------------------------------
* **One common evaluation set.** Every model is scored on exactly the same
  records. A record is kept only if all four models produced a prediction for
  it, so the ~383k MGH records with no npy (NaN for both foundation models) are
  dropped for DeepECG too. Comparing DeepECG on 11.2M against ECG-FM on 10.8M
  would confound coverage with accuracy.

* **The calibration holdout is excluded.** The foundation models' output column
  -> DeepECG label assignment was *chosen* on those records, so scoring on them
  is train-on-test for the mapping. The MGH and Emory holdout id lists are
  identical across the two foundation models, so a single union works.

* **The MGH mapping is used for both sites.** Column identity is a property of
  the checkpoint, not the site. ECG-FM's mapping replicates 14/14 across the two
  cohorts; ECGFounder's disagrees on 2 of these 14 (Ventricular tachycardia,
  Premature ventricular complex), which is recorded in the output and is a real
  caveat on ECGFounder, not something to average away.

* **Ground truth is the thresholded BERT report model**, exactly as the rest of
  the pipeline derives it -- MGH's `_bert_gt` is bitwise equal to
  `_bert_model >= threshold`, so one rule covers both sites. This is
  ECG-model-vs-text-model agreement, not clinical truth.

Arrays are laid out (model, label, record) so every scored vector is contiguous
and joblib memmaps one ndarray per worker instead of pickling a dict of frames.

Outputs to outputs/fm/comparison/:
  model_comparison_pooled.json   per-label + macro AUROC/AUPRC with 95% CI
  model_comparison_pooled.csv    flat table, one row per (model, label)
  cohort_check.json              full-cohort DeepECG AUROC, to reconcile against
                                 the existing *_heedb_pooled.json
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from deepecg_labels import DEEPECG_14, CATEGORIES_14  # noqa: E402

ROOT = os.environ.get("HEEDB_ROOT", "/data/HEEDB")
CACHE = f"{ROOT}/demographics_analysis/cache"
FM = f"{ROOT}/outputs/fm"
OUT = f"{FM}/comparison"

N_BOOTSTRAP = 100
SAMPLE_FRACTION = 0.8
N_JOBS = 24
SEED = 42

LABELS = list(DEEPECG_14)
THRESHOLDS = json.load(open(f"{HERE}/bert_thresholds.json"))
THR = np.array([THRESHOLDS[l] for l in LABELS], dtype=np.float32)

# Display names, ours first. This order is the order in the figure.
MODELS = ["DeepECG-SSL", "DeepECG-SL", "ECG-FM", "ECGFounder"]
OURS = {"DeepECG-SSL", "DeepECG-SL"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fm_mapping(model):
    """DeepECG label -> foundation-model output column, from the MGH calibration."""
    df = pd.read_csv(f"{FM}/calibration_mgh/calibration_{model}.csv").set_index("deepecg_label")
    m = {l: df.loc[l, "assigned_column"] for l in LABELS}
    assert all(isinstance(v, str) for v in m.values()), f"unassigned label in {model}"
    assert len(set(m.values())) == len(LABELS), f"non-injective mapping in {model}"
    return m


def mapping_disagreements(model):
    a = pd.read_csv(f"{FM}/calibration_mgh/calibration_{model}.csv").set_index("deepecg_label")
    b = pd.read_csv(f"{FM}/calibration_emory/calibration_{model}.csv").set_index("deepecg_label")
    return [l for l in LABELS if a.loc[l, "assigned_column"] != b.loc[l, "assigned_column"]]


def read_fm(cohort, model, cols_map):
    """Concatenate a cohort's shards, keeping only the 14 mapped columns."""
    d = f"{FM}/{cohort}/{model}"
    shards = sorted(f"{d}/{f}" for f in os.listdir(d) if f.endswith(".parquet"))
    want = [cols_map[l] for l in LABELS]
    df = pq.read_table(shards, columns=["file_name"] + want).to_pandas()
    df["basename"] = df["file_name"].str.removesuffix(".base64")
    df = df.set_index("basename")
    return df[want].set_axis(LABELS, axis=1).astype(np.float32)


def read_deepecg(site, model, with_gt):
    cols = ["basename"] + [f"{l}_sig_model" for l in LABELS]
    if with_gt:
        cols += [f"{l}_bert_model" for l in LABELS]
    return pq.read_table(f"{CACHE}/probs_{site}_{model}.parquet",
                         columns=cols).to_pandas().set_index("basename")


def build_site(site, cohort, maps):
    """Return (gt_df, {model: pred_df}) aligned on a common basename index."""
    log(f"  {site}: DeepECG-SSL ...")
    ssl = read_deepecg(site, "DeepECG-SSL", with_gt=True)
    gt = (ssl[[f"{l}_bert_model" for l in LABELS]].to_numpy(np.float32) >= THR).astype(np.int8)
    gt = pd.DataFrame(gt, index=ssl.index, columns=LABELS)
    preds = {"DeepECG-SSL": ssl[[f"{l}_sig_model" for l in LABELS]].set_axis(LABELS, axis=1)}
    del ssl

    log(f"  {site}: DeepECG-SL ...")
    sl = read_deepecg(site, "DeepECG-SL", with_gt=False)
    preds["DeepECG-SL"] = sl[[f"{l}_sig_model" for l in LABELS]].set_axis(LABELS, axis=1)
    del sl

    for disp, key in [("ECG-FM", "ecg-fm"), ("ECGFounder", "ecg-founder")]:
        log(f"  {site}: {disp} ...")
        preds[disp] = read_fm(cohort, key, maps[disp])

    idx = gt.index
    for m in MODELS:
        idx = idx.intersection(preds[m].index)
    log(f"  {site}: {len(idx):,} records present in all four models")
    return gt.loc[idx], {m: preds[m].loc[idx] for m in MODELS}


def auroc_block(GT, PA, with_ap=True):
    """GT (n_labels, n) int8, PA (n_models, n_labels, n) float32.

    with_ap=False skips average_precision_score, which costs about as much again
    as the AUROC and is not needed inside the bootstrap -- only AUROC gets a CI.
    """
    out = {}
    for mi, m in enumerate(MODELS):
        d = {}
        for j, lab in enumerate(LABELS):
            g = GT[j]
            s = g.sum()
            if s == 0 or s == len(g):
                d[lab] = (np.nan, np.nan)
                continue
            p = PA[mi, j]
            d[lab] = (roc_auc_score(g, p),
                      average_precision_score(g, p) if with_ap else np.nan)
        out[m] = d
    return out


def _boot(GT, PA, n, n_sub, seed):
    rng = np.random.RandomState(seed)
    idx = rng.choice(n, size=n_sub, replace=False)
    idx.sort()
    try:
        return auroc_block(GT[:, idx], PA[:, :, idx], with_ap=False)
    except Exception:
        return None


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()

    maps = {"ECG-FM": fm_mapping("ecg-fm"), "ECGFounder": fm_mapping("ecg-founder")}
    dis = {m: mapping_disagreements(k)
           for m, k in [("ECG-FM", "ecg-fm"), ("ECGFounder", "ecg-founder")]}
    log(f"cross-cohort mapping disagreements on these 14 labels: "
        f"ECG-FM {len(dis['ECG-FM'])}, ECGFounder {len(dis['ECGFounder'])} {dis['ECGFounder']}")

    holdout = set()
    for c in ["mgh", "emory"]:
        for line in open(f"{FM}/calibration_{c}/calibration_holdout_ecg-fm.txt"):
            s = line.strip()
            if s:
                holdout.add(s.removesuffix(".base64"))
    log(f"calibration holdout: {len(holdout):,} ids to exclude")

    gts, predss, sites = [], [], []
    for site, cohort in [("MGH", "mgh"), ("Emory", "emory")]:
        log(f"{site} ...")
        g, p = build_site(site, cohort, maps)
        gts.append(g)
        predss.append(p)
        sites.append(np.full(len(g), site))

    GTdf = pd.concat(gts)
    index = GTdf.index
    GTa = np.ascontiguousarray(GTdf.to_numpy(np.int8).T)          # (14, n)
    PA = np.ascontiguousarray(np.stack(
        [pd.concat([p[m] for p in predss]).to_numpy(np.float32).T for m in MODELS]))  # (4, 14, n)
    site_arr = np.concatenate(sites)
    del gts, predss, GTdf
    log(f"pooled before filtering: {GTa.shape[1]:,}  (arrays {PA.nbytes/2**30:.1f} GiB)")

    # ---- full-cohort DeepECG check, before any exclusion ----
    log("full-cohort DeepECG check (no exclusions, no bootstrap) ...")
    chk = {"_n": int(GTa.shape[1])}
    for mi, m in enumerate(["DeepECG-SSL", "DeepECG-SL"]):
        chk[m] = {lab: float(roc_auc_score(GTa[j], PA[mi, j]))
                  for j, lab in enumerate(LABELS) if GTa[j].sum() > 0}
    json.dump(chk, open(f"{OUT}/cohort_check.json", "w"), indent=2)

    # ---- common evaluation set ----
    isin_holdout = index.isin(holdout)
    finite = np.isfinite(PA).all(axis=(0, 1))
    keep = (~isin_holdout) & finite
    log(f"  dropped {isin_holdout.sum():,} holdout, {(~finite).sum():,} with a missing "
        f"prediction ({(isin_holdout & ~finite).sum():,} both); keeping {keep.sum():,}")

    GT = np.ascontiguousarray(GTa[:, keep])
    PA = np.ascontiguousarray(PA[:, :, keep])
    site_arr = site_arr[keep]
    del GTa

    n = GT.shape[1]
    prev = {lab: float(GT[j].mean() * 100) for j, lab in enumerate(LABELS)}
    npos = {lab: int(GT[j].sum()) for j, lab in enumerate(LABELS)}
    n_mgh, n_emory = int((site_arr == "MGH").sum()), int((site_arr == "Emory").sum())
    log(f"evaluation set: {n:,} records (MGH {n_mgh:,}, Emory {n_emory:,})")

    log("point estimates ...")
    point = auroc_block(GT, PA)

    log(f"bootstrap {N_BOOTSTRAP} x {SAMPLE_FRACTION:.0%} on {N_JOBS} workers ...")
    n_sub = int(n * SAMPLE_FRACTION)
    boots = Parallel(n_jobs=N_JOBS, prefer="processes", verbose=5)(
        delayed(_boot)(GT, PA, n, n_sub, SEED + i) for i in range(N_BOOTSTRAP))
    boots = [b for b in boots if b is not None]
    log(f"  {len(boots)}/{N_BOOTSTRAP} bootstrap iterations completed")

    log("per-site point estimates ...")
    by_site = {}
    for s in ["MGH", "Emory"]:
        sel = site_arr == s
        by_site[s] = {m: {l: v[0] for l, v in d.items()}
                      for m, d in auroc_block(GT[:, sel], PA[:, :, sel],
                                              with_ap=False).items()}

    # ---- assemble ----
    rows = []
    result = {"n": n, "n_mgh": n_mgh, "n_emory": n_emory,
              "labels": LABELS, "models": MODELS, "ours": sorted(OURS),
              "mapping_disagreements": dis, "mapping_used": maps,
              "per_label": {}, "macro": {}, "by_site": by_site}

    for m in MODELS:
        result["per_label"][m] = {}
        for lab in LABELS:
            auc, ap = point[m][lab]
            bs = [b[m][lab][0] for b in boots if not np.isnan(b[m][lab][0])]
            bp = [b[m][lab][1] for b in boots if not np.isnan(b[m][lab][1])]
            e = {"auc": float(auc), "auprc": float(ap),
                 "auc_ci_lower": float(np.percentile(bs, 2.5)) if bs else np.nan,
                 "auc_ci_upper": float(np.percentile(bs, 97.5)) if bs else np.nan,
                 "auprc_ci_lower": float(np.percentile(bp, 2.5)) if bp else np.nan,
                 "auprc_ci_upper": float(np.percentile(bp, 97.5)) if bp else np.nan,
                 "n_positive": npos[lab], "prevalence_pct": prev[lab],
                 "auc_mgh": by_site["MGH"][m][lab], "auc_emory": by_site["Emory"][m][lab]}
            result["per_label"][m][lab] = e
            rows.append({"model": m, "label": lab, "is_ours": m in OURS, **e})

        mb = [np.nanmean([b[m][l][0] for l in LABELS]) for b in boots]
        result["macro"][m] = {
            "macro_auc": float(np.nanmean([point[m][l][0] for l in LABELS])),
            "macro_auc_ci_lower": float(np.percentile(mb, 2.5)),
            "macro_auc_ci_upper": float(np.percentile(mb, 97.5)),
            "macro_auprc": float(np.nanmean([point[m][l][1] for l in LABELS]))}

    # macro by diagnostic category, mirroring Figure 1B of the DeepECG development study
    result["macro_by_category"] = {
        cat: {m: float(np.nanmean([point[m][l][0] for l in labs])) for m in MODELS}
        for cat, labs in CATEGORIES_14.items()}

    json.dump(result, open(f"{OUT}/model_comparison_pooled.json", "w"), indent=2,
              default=lambda o: None if isinstance(o, float) and np.isnan(o) else float(o))
    pd.DataFrame(rows).to_csv(f"{OUT}/model_comparison_pooled.csv", index=False)

    log(f"wrote {OUT}/model_comparison_pooled.json + .csv")
    for m in MODELS:
        mm = result["macro"][m]
        log(f"  {m:<12} macro AUROC {mm['macro_auc']:.4f} "
            f"[{mm['macro_auc_ci_lower']:.4f}-{mm['macro_auc_ci_upper']:.4f}]")
    log(f"DONE in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
