#!/usr/bin/env python3
"""
Within-era test: is the era effect signal amplitude, or is it the label drifting?

spectral_by_era.py showed that median signal power tracks macro-AUROC across MGH's nine
acquisition eras at rho = +0.95. That correlation cannot distinguish two mechanisms:

  (A) amplitude  -- low-amplitude recordings are harder for the model (and are amplified
                    hardest by the power rescaling in preprocessing), or
  (B) label drift -- the reference standard is a BERT read of the ECG *report*, and reports
                    written in 1985 differ from reports written in 2020, so the label
                    degrades with era independently of the waveform.

Era is confounded with both. Holding era fixed is not: within a single 5-year bin the
report-writing convention is essentially constant, so if low-power recordings still score
worse than high-power ones *inside* an era, (A) is implicated on its own.

Design:
  - sample N_PER_CELL recordings per (site, era), compute their spectral features
  - split each (site, era) into tertiles of total signal power
  - per (site, era, tertile, model, pattern) compute AUROC (DeLong), then macro-average
    over the patterns evaluable in ALL THREE tertiles of that era, so the tertiles are
    compared on an identical pattern set
  - report the low-minus-high tertile gap, within era

Two controls, both of which have to hold for (A) to survive:
  - amplitude-DEFINED patterns (low voltage, the hypertrophy/enlargement family) are
    reported separately. A power effect on those is a tautology, not evidence.
  - the per-record association is recomputed within (era x sex) and (era x age band) cells,
    since body habitus drives both QRS amplitude and case mix.

Outputs (outputs/tables/):
  within_era_tertile_auroc.csv    macro AUROC per site x era x power tertile x model
  within_era_record_assoc.csv     per-record power-vs-error association, stratified
"""
import os
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr

ROOT = Path(os.environ.get("HEEDB_ROOT", "/data/HEEDB"))
HERE = ROOT / "demographics_analysis"
CACHE = HERE / "cache"
SUPP = ROOT / "outputs" / "tables"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from spectral_by_era import features, NPY, MIN_CELL   # noqa: E402

# NB: fairness.py runs its whole analysis at module scope, so it cannot be imported --
# doing so re-runs the pipeline and rewrites cache/fairness_cells.parquet. The two
# things needed from it are reproduced here instead.

for _node in ast.parse((ROOT / "Inputs" / "constants.py").read_text()).body:
    if isinstance(_node, ast.Assign) and any(
            getattr(t, "id", None) == "BERT_THRESHOLDS" for t in _node.targets):
        BERT_THRESHOLDS = ast.literal_eval(_node.value)


def _midrank(x):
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
    """AUC by the fast DeLong form. Identical to fairness.auc_delong, SE dropped."""
    m, n = len(pos), len(neg)
    if m == 0 or n == 0:
        return float("nan"), float("nan")
    tz = _midrank(np.concatenate([pos, neg]))
    auc = (tz[:m].sum() - m * (m + 1) / 2.0) / (m * n)
    return float(auc), float("nan")

N_PER_CELL = 10000
SEED = 20260828
MIN_PREV = 2.0        # % pooled prevalence: below this a tertile cannot support an AUROC
MIN_CLASS = 20        # per tertile cell, per class
N_TERTILES = 3
MODELS = {"DeepECG-SL": "efficientnetv2_77_classes", "DeepECG-SSL": "wcr_77_classes"}

# Patterns whose definition IS an amplitude criterion. A power effect here is circular.
AMPLITUDE_DEFINED = {"Low voltage"}


def _cats():
    tree = ast.parse((ROOT / "Inputs" / "constants.py").read_text())
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(
                getattr(t, "id", None) == "ECG_CATEGORIES" for t in n.targets):
            return ast.literal_eval(n.value)
    raise RuntimeError("ECG_CATEGORIES not found")


CATS = _cats()
PAT2DOM = {}
for _d, _ps in CATS.items():
    for _p in _ps:
        PAT2DOM.setdefault(_p, _d)
# the enlargement/hypertrophy family is amplitude-driven by construction
AMPLITUDE_DEFINED |= {p for p, d in PAT2DOM.items()
                      if d == "Enlargement of the heart chambers"}


def analysis_patterns():
    pooled = json.loads(
        (ROOT / "Inputs" / "efficientnetv2_77_classes_heedb_pooled.json").read_text())
    keep = [p for p in PAT2DOM                      # the 6 domain keys are not patterns
            if p in pooled and pooled[p].get("prevalence_gt %", 0) >= MIN_PREV]
    return sorted(keep)


def sample_records():
    d = pd.read_parquet(CACHE / "cohort.parquet",
                        columns=["source", "basename", "cal_bin", "sex", "age_band"])
    d = d[d["cal_bin"].notna()]
    rng = np.random.default_rng(SEED)
    out = []
    for (site, era), g in d.groupby(["source", "cal_bin"], observed=True):
        if len(g) < MIN_CELL:
            continue
        take = g if len(g) <= N_PER_CELL else g.iloc[
            rng.choice(len(g), N_PER_CELL, replace=False)]
        out.append(take)
        print(f"  {site:6s} {era:10s} population {len(g):>9,}  sampled {len(take):,}",
              file=sys.stderr)
    return pd.concat(out).reset_index(drop=True)


def _work(b):
    r = features(NPY / f"{b}.npy")
    if r is None:
        return None
    return b, r["total_power"], r["frac_hf"], r["sef95"], r["flat_leads"]


def spectra(basenames):
    from multiprocessing import Pool
    import os
    n_proc = max(1, min(16, (os.cpu_count() or 4) - 2))
    rows = []
    with Pool(n_proc) as pool:
        for i, r in enumerate(pool.imap_unordered(_work, basenames, chunksize=64), 1):
            if r is not None:
                rows.append(r)
            if i % 10000 == 0:
                print(f"  spectra {i:,}/{len(basenames):,}", file=sys.stderr)
    return pd.DataFrame(rows, columns=["basename", "total_power", "frac_hf",
                                       "sef95", "flat_leads"])


def load_probs(site, model, pats, want):
    """Scores + ground truth for the sampled basenames only, streamed by row group so
    the 10 M-row probability store is never held in memory."""
    pf = pq.ParquetFile(CACHE / f"probs_{site}_{model}.parquet")
    names = pf.schema_arrow.names
    gt_suffix = "_bert_gt" if f"{pats[0]}_bert_gt" in names else "_bert_model"
    cols = ["basename"] + [f"{p}_sig_model" for p in pats] + \
           [f"{p}{gt_suffix}" for p in pats]
    keep = []
    for batch in pf.iter_batches(columns=cols, batch_size=200_000):
        df = batch.to_pandas()
        df = df[df["basename"].isin(want)]
        if len(df):
            keep.append(df)
    out = pd.concat(keep) if keep else pd.DataFrame(columns=cols)
    print(f"    {site}/{model}: matched {len(out):,} of {len(want):,}", file=sys.stderr)
    return out, gt_suffix


def main():
    pats = analysis_patterns()
    print(f"analysis patterns (prevalence >= {MIN_PREV}%): {len(pats)}", file=sys.stderr)
    print(f"  of which amplitude-defined: "
          f"{sorted(set(pats) & AMPLITUDE_DEFINED)}", file=sys.stderr)

    print("sampling:", file=sys.stderr)
    samp = sample_records()
    print(f"  -> {len(samp):,} recordings", file=sys.stderr)

    sp = spectra(list(samp["basename"]))
    samp = samp.merge(sp, on="basename")
    print(f"  spectra computed for {len(samp):,}", file=sys.stderr)

    # power tertile within each (site, era)
    samp["tertile"] = (samp.groupby(["source", "cal_bin"], observed=True)["total_power"]
                       .transform(lambda s: pd.qcut(s, N_TERTILES,
                                                    labels=["low", "mid", "high"])))
    samp.to_parquet(SUPP / "within_era_records.parquet", index=False)

    tert_rows, assoc_rows = [], []
    for site in ["MGH", "Emory"]:
        s_site = samp[samp["source"] == site]
        if s_site.empty:
            continue
        want = set(s_site["basename"])
        for model in MODELS:
            probs, gt_suffix = load_probs(site, model, pats, want)
            if probs.empty:
                continue
            m = s_site.merge(probs, on="basename")

            gt = {}
            for p in pats:
                raw = m[f"{p}{gt_suffix}"].to_numpy()
                gt[p] = (raw.astype(bool) if gt_suffix == "_bert_gt"
                         else raw >= BERT_THRESHOLDS[p]["threshold"])

            # ---- (1) macro AUROC by power tertile, within era ----
            for era, g in m.groupby("cal_bin", observed=True):
                idx = {t: (g["tertile"] == t).to_numpy() for t in ["low", "mid", "high"]}
                per_pat = {}
                for p in pats:
                    # m carries a RangeIndex after the merge, so g.index IS the
                    # positional index into the full-length gt arrays.
                    y = gt[p][g.index.to_numpy()]
                    sc = g[f"{p}_sig_model"].to_numpy()
                    vals = {}
                    for t, mask in idx.items():
                        yy, ss = y[mask], sc[mask]
                        if yy.sum() < MIN_CLASS or (~yy).sum() < MIN_CLASS:
                            vals = None
                            break
                        vals[t] = auc_delong(ss[yy], ss[~yy])[0]
                    if vals:
                        per_pat[p] = vals
                if not per_pat:
                    continue
                for label, subset in (("all", set(per_pat)),
                                      ("excl. amplitude-defined",
                                       set(per_pat) - AMPLITUDE_DEFINED)):
                    if len(subset) < 5:
                        continue
                    row = {"site": site, "model": model, "era": str(era),
                           "pattern_set": label, "n_patterns": len(subset),
                           "n_ecgs": len(g)}
                    for t in ["low", "mid", "high"]:
                        row[f"auc_{t}"] = float(np.mean([per_pat[p][t] for p in subset]))
                    row["gap_high_minus_low"] = row["auc_high"] - row["auc_low"]
                    row["median_power_low"] = float(
                        g.loc[idx["low"], "total_power"].median())
                    row["median_power_high"] = float(
                        g.loc[idx["high"], "total_power"].median())
                    tert_rows.append(row)

            # ---- (2) per-record error vs power, stratified ----
            keep = [p for p in pats if p not in AMPLITUDE_DEFINED]
            P = m[[f"{p}_sig_model" for p in keep]].to_numpy(dtype=np.float64)
            Y = np.column_stack([gt[p] for p in keep])
            npos = Y.sum(axis=1)
            with np.errstate(invalid="ignore"):
                err = np.where(npos > 0, ((1.0 - P) * Y).sum(axis=1) / np.maximum(npos, 1),
                               np.nan)
            m = m.assign(err=err, logp=np.log10(m["total_power"].clip(lower=1e-9)))
            ok = m[np.isfinite(m["err"]) & np.isfinite(m["logp"])]
            for strat, keys in (("era", ["cal_bin"]),
                                ("era x sex", ["cal_bin", "sex"]),
                                ("era x age band", ["cal_bin", "age_band"])):
                rhos = []
                for _, g in ok.groupby(keys, observed=True):
                    if len(g) < 200:
                        continue
                    rho, _ = spearmanr(g["logp"], g["err"])
                    if np.isfinite(rho):
                        rhos.append(rho)
                if rhos:
                    assoc_rows.append({
                        "site": site, "model": model, "stratified_by": strat,
                        "n_cells": len(rhos), "median_rho": float(np.median(rhos)),
                        "frac_negative": float(np.mean(np.array(rhos) < 0)),
                    })

    tert = pd.DataFrame(tert_rows).sort_values(
        ["site", "model", "pattern_set", "era"])
    tert.to_csv(SUPP / "within_era_tertile_auroc.csv", index=False)
    assoc = pd.DataFrame(assoc_rows)
    assoc.to_csv(SUPP / "within_era_record_assoc.csv", index=False)

    pd.set_option("display.width", 220)
    print("\n" + "=" * 132)
    print("MACRO AUROC BY POWER TERTILE, WITHIN ACQUISITION ERA")
    print("  identical pattern set across the three tertiles of a given era")
    print("=" * 132)
    for label in tert["pattern_set"].unique():
        print(f"\n--- pattern set: {label} ---")
        print(tert[tert.pattern_set == label][
            ["site", "model", "era", "n_patterns", "n_ecgs", "auc_low", "auc_mid",
             "auc_high", "gap_high_minus_low", "median_power_low", "median_power_high"]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        g = tert[tert.pattern_set == label].groupby(["site", "model"])[
            "gap_high_minus_low"]
        print("\n  gap (high-power minus low-power tertile), summarised over eras:")
        print(g.agg(median="median", min="min", max="max", n="size")
              .to_string(float_format=lambda x: f"{x:+.4f}"))

    print("\n" + "=" * 132)
    print("PER-RECORD ASSOCIATION: log10(signal power) vs mean error on positive labels")
    print("  negative rho = more power, less error. Amplitude-defined patterns excluded.")
    print("=" * 132)
    print(assoc.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nwrote {SUPP}/within_era_tertile_auroc.csv and _record_assoc.csv",
          file=sys.stderr)


if __name__ == "__main__":
    main()
