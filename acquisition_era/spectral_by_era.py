#!/usr/bin/env python3
"""
Why does discrimination fall in older acquisition eras?

A candidate mechanism: preprocessing rescales each recording by the
ratio of its spectral power to the DeepECG training-set reference profile, so recordings
whose spectra sit furthest from that profile are rescaled hardest. That predicts a
measurable, monotone drift in the spectral content of the waveforms themselves across
acquisition eras. This script measures it.

For a stratified sample of recordings per (site, 5-year acquisition bin) it computes, per
recording, the Welch power spectrum averaged over the 12 leads, and from it:

  total_power        variance of the signal, mV^2
  bp_*               power in named bands (baseline wander .. powerline), mV^2
  frac_hf            fraction of power above 40 Hz  -- the anti-alias / low-pass signature
                     of the acquisition hardware, and the quantity the rescaling reacts to
  sef95              spectral edge frequency, Hz: where 95% of cumulative power is reached
  notch60 / notch50  powerline band power relative to its spectral neighbourhood
  flat_leads         leads with near-zero variance (a lead that was never connected)
  clip_frac          samples at the amplitude rail

Outputs (outputs/tables/):
  spectral_by_era_records.parquet   one row per sampled recording
  spectral_by_era_summary.csv       per (site, era) medians + the era AUROC it is joined to
"""
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "inference"))
import emory_leads  # noqa: E402  (recomputes Emory aVL and aVF)

ROOT = Path(os.environ.get("HEEDB_ROOT", "/data/HEEDB"))
HERE = ROOT / "demographics_analysis"
NPY = ROOT / "preprocessed" / "ecg_npy"
SUPP = ROOT / "outputs" / "tables"

FS = 250.0                     # guide section 5: every .npy is 10 s x 250 Hz x 12 leads, mV
N_PER_CELL = 1500
SEED = 20260827

# Bins with a handful of records are date-shift artefacts, not eras.
MIN_CELL = 1000

BANDS = {
    "wander": (0.0, 0.5),      # baseline wander / respiration
    "low": (0.5, 4.0),         # P/T wave energy
    "mid": (4.0, 15.0),        # QRS bulk
    "high": (15.0, 40.0),      # QRS detail, the diagnostic upper band
    "hf": (40.0, 125.0),       # above the diagnostic band: noise + hardware bandwidth
    "pl50": (48.0, 52.0),
    "pl60": (58.0, 62.0),
}


def features(path):
    """Spectral summary of one recording, averaged over leads. None if unreadable."""
    try:
        a = emory_leads.load(path)
    except Exception:
        return None
    a = np.asarray(a, dtype=np.float64).reshape(a.shape[0], -1)   # (2500, 12, 1) -> (2500, 12)
    if a.shape[0] < 512 or not np.isfinite(a).all():
        return None

    var = a.var(axis=0)
    flat = int((var < 1e-8).sum())
    live = a[:, var >= 1e-8]
    if live.shape[1] == 0:
        return None

    # nperseg=512 -> ~0.49 Hz resolution, enough to resolve a 60 Hz notch.
    f, p = welch(live, fs=FS, nperseg=512, axis=0)
    p = p.mean(axis=1)                                # average the 12 (or fewer) leads
    total = float(np.trapz(p, f))
    if total <= 0:
        return None

    out = {"total_power": total, "flat_leads": flat,
           "clip_frac": float(np.mean(np.abs(a) >= 0.999 * np.abs(a).max()))}
    for name, (lo, hi) in BANDS.items():
        m = (f >= lo) & (f < hi)
        out[f"bp_{name}"] = float(np.trapz(p[m], f[m])) if m.sum() > 1 else 0.0
    out["frac_hf"] = out["bp_hf"] / total

    c = np.cumsum(p) / p.sum()
    out["sef95"] = float(f[np.searchsorted(c, 0.95)])

    # powerline prominence: band power over the power of its immediate neighbourhood
    for pl, (lo, hi) in (("60", (58.0, 62.0)), ("50", (48.0, 52.0))):
        side = ((f >= lo - 6) & (f < lo)) | ((f >= hi) & (f < hi + 6))
        base = float(np.trapz(p[side], f[side])) if side.sum() > 1 else 0.0
        out[f"notch{pl}"] = out[f"bp_pl{pl}"] / base if base > 0 else np.nan
    return out


def _work(args):
    basename, site, era = args
    r = features(NPY / f"{basename}.npy")
    if r is None:
        return None
    r.update(basename=basename, site=site, era=era)
    return r


def sample():
    d = pd.read_parquet(HERE / "cache" / "cohort.parquet",
                        columns=["source", "basename", "cal_bin"])
    d = d[d["cal_bin"].notna()]
    rng = np.random.default_rng(SEED)
    picks = []
    for (site, era), g in d.groupby(["source", "cal_bin"], observed=True):
        if len(g) < MIN_CELL:
            print(f"  skip {site} {era}: n={len(g)} below {MIN_CELL}", file=sys.stderr)
            continue
        take = g if len(g) <= N_PER_CELL else g.iloc[
            rng.choice(len(g), N_PER_CELL, replace=False)]
        picks.append(take)
        print(f"  {site:6s} {era:10s} population {len(g):>9,}  sampled {len(take):,}",
              file=sys.stderr)
    s = pd.concat(picks)
    return list(zip(s["basename"], s["source"].astype(str), s["cal_bin"].astype(str)))


def era_auroc():
    """Macro AUROC over unsuppressed patterns, per site x model x era -- what the
    spectral drift has to explain."""
    f = pd.read_parquet(HERE / "cache" / "fairness_cells.parquet")
    f = f[(f["stratum"] == "cal_bin") & (~f["suppressed"]) & f["auc"].notna()
          & (f["level"] != "Missing")]
    return (f.groupby(["site", "model", "level"], observed=True)
             .agg(macro_auc=("auc", "mean"), n_patterns=("auc", "size"))
             .reset_index().rename(columns={"level": "era"}))


def main():
    from multiprocessing import Pool
    print("sampling:", file=sys.stderr)
    jobs = sample()
    print(f"  -> {len(jobs):,} recordings to read", file=sys.stderr)

    n_proc = max(1, min(16, (os.cpu_count() or 4) - 2))
    rows = []
    with Pool(n_proc) as pool:
        for i, r in enumerate(pool.imap_unordered(_work, jobs, chunksize=32), 1):
            if r is not None:
                rows.append(r)
            if i % 2000 == 0:
                print(f"  {i:,}/{len(jobs):,} read ({len(rows):,} usable)", file=sys.stderr)

    df = pd.DataFrame(rows)
    SUPP.mkdir(parents=True, exist_ok=True)
    df.to_parquet(SUPP / "spectral_by_era_records.parquet", index=False)
    print(f"\nread {len(df):,} of {len(jobs):,} sampled recordings", file=sys.stderr)

    metrics = ["total_power", "frac_hf", "sef95", "notch60", "notch50",
               "bp_wander", "bp_low", "bp_mid", "bp_high", "bp_hf",
               "flat_leads", "clip_frac"]
    summ = (df.groupby(["site", "era"])[metrics].median().reset_index()
              .merge(df.groupby(["site", "era"]).size().rename("n_sampled").reset_index(),
                     on=["site", "era"]))
    auc = era_auroc()
    summ = summ.merge(auc.pivot(index=["site", "era"], columns="model",
                                values="macro_auc").reset_index(),
                      on=["site", "era"], how="left")
    summ = summ.sort_values(["site", "era"])
    summ.to_csv(SUPP / "spectral_by_era_summary.csv", index=False)

    pd.set_option("display.width", 240)
    print("\n" + "=" * 150)
    print("SPECTRAL CONTENT BY ACQUISITION ERA (per-recording medians)")
    print("=" * 150)
    show = ["site", "era", "n_sampled", "total_power", "frac_hf", "sef95", "notch60",
            "bp_wander", "bp_hf", "flat_leads", "DeepECG-SL", "DeepECG-SSL"]
    print(summ[[c for c in show if c in summ.columns]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Does spectral drift track the AUROC decline within a site?
    print("\n" + "=" * 150)
    print("SPEARMAN CORRELATION, ACROSS ERAS WITHIN A SITE: spectral metric vs macro AUROC")
    print("=" * 150)
    from scipy.stats import spearmanr
    for site, g in summ.groupby("site"):
        for model in ["DeepECG-SL", "DeepECG-SSL"]:
            if model not in g or g[model].notna().sum() < 4:
                continue
            bits = []
            for m in ["frac_hf", "sef95", "total_power", "notch60", "bp_wander"]:
                ok = g[[m, model]].dropna()
                if len(ok) < 4:
                    continue
                rho, p = spearmanr(ok[m], ok[model])
                bits.append(f"{m} rho={rho:+.2f} p={p:.3f}")
            print(f"  {site:6s} {model:12s} (eras={g[model].notna().sum()})  " + " | ".join(bits))
    print(f"\nwrote {SUPP}/spectral_by_era_summary.csv and _records.parquet", file=sys.stderr)


if __name__ == "__main__":
    main()
