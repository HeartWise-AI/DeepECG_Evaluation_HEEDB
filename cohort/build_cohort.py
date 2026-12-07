"""Build the harmonized, demographics-joined ECG cohort for both sites.

Output: cache/cohort.parquet  — one row per ECG that has a waveform on disk.

This is the shared substrate for:
  (a) Table 1 cohort description   -> summarize_cohort.py
  (b) subgroup model performance   -> joins on `basename` to the probability CSVs

Design decisions are documented in DEMOGRAPHICS_ANALYSIS_HANDOFF.md §4.
"""
import os
import pickle
import time

import pandas as pd
import pyarrow.parquet as pq

ROOT = os.environ.get("HEEDB_ROOT", "/data/HEEDB")
OUT = f"{ROOT}/demographics_analysis/cache"
HAVE_NPY = f"{OUT}/npy_basenames.pkl"

# --- race harmonization -------------------------------------------------------
# MGH PatientRace is a semicolon-joined MULTI-SELECT (90 distinct combinations).
# Emory PatientRace is single-valued but uses an archaic vocabulary.
# Both are mapped onto the OMB/NIH categories.

# Tokens that carry no racial information -> dropped before deciding the category.
# "Unavailable; White" therefore becomes White, not multiracial.
NON_INFORMATIVE = {
    "unavailable", "declined", "unknown", "not recorded", "patient declined",
    "not available", "", "nan", "@", "none",
}

RACE_MAP = {
    # --- MGH vocabulary ---
    "white": "White",
    "black or african american": "Black or African American",
    "asian": "Asian",
    "american indian or alaska native": "American Indian or Alaska Native",
    "native hawaiian or other pacific islander": "Native Hawaiian or Pacific Islander",
    "other": "Other",
    "hispanic or latino": "Other",  # a RACE-field Hispanic; ethnicity captured separately
    # --- Emory vocabulary ---
    "caucasian": "White",
    "black": "Black or African American",
    "oriental": "Asian",            # archaic term for Asian
    "mongolian": "Asian",           # archaic term for Asian
    "pacific islander": "Native Hawaiian or Pacific Islander",
    "hawaiian": "Native Hawaiian or Pacific Islander",
    "american indian": "American Indian or Alaska Native",
    "eskimo": "American Indian or Alaska Native",  # archaic term for Alaska Native
    "hispanic": "Other",            # a RACE-field Hispanic; see ethnicity note below
}

unmapped = set()


def harmonize_race(val):
    """Semicolon multi-select -> single OMB category, or 'More than one race'."""
    if not isinstance(val, str):
        return None
    toks = []
    for t in val.split(";"):
        t = t.strip().lower()
        if not t or t in NON_INFORMATIVE:
            continue
        if t not in RACE_MAP:
            unmapped.add(t)
            continue
        toks.append(RACE_MAP[t])
    toks = sorted(set(toks))
    if not toks:
        return None
    if len(toks) == 1:
        return toks[0]
    return "More than one race"


# --- ethnicity ----------------------------------------------------------------
# MGH merged two source systems: {Hispanic, Yes Hispanic} and {Not Hispanic,
# No Non Hispanic}. Read as "<answer> <label>": "No Non Hispanic" = No, non-Hispanic.
ETHNICITY_MAP = {
    "hispanic": "Hispanic",
    "yes hispanic": "Hispanic",
    "not hispanic": "Not Hispanic",
    "no non hispanic": "Not Hispanic",
}


def harmonize_ethnicity(val):
    if not isinstance(val, str):
        return None
    return ETHNICITY_MAP.get(val.strip().lower())


# --- age censoring ---------------------------------------------
# Both sites top-code onto the SAME sentinel value, 32,850 d (= 89.94 y), but it
# means different things at each:
#   MGH   real ages stop at 84.94 y; the sentinel absorbs everyone 85+.
#   Emory real ages run continuously to 89.93 y; the sentinel absorbs 90+.
# So 32,850 is a sentinel, never an age. It is excluded from every summary
# statistic (mean/SD/range) and only ever counted inside the top age band.
AGE_SENTINEL_DAYS = 32850
CENSOR_FLOOR_YEARS = {"MGH": 85, "Emory": 90}

# Top band is >=85 because that is the only ceiling BOTH sites can express:
# MGH cannot resolve anything above 85, so a 90+ band is impossible for it, and
# an 80+ band would silently mix MGH's "80-to-anything" with Emory's true 80-89.
AGE_BINS = [0, 18, 30, 40, 50, 60, 70, 80, 85]
AGE_LABELS = ["<18", "18–29", "30–39", "40–49", "50–59", "60–69", "70–79", "80–84"]
AGE_TOP_BAND = "≥85"
AGE_BAND_ORDER = AGE_LABELS + [AGE_TOP_BAND]


def calendar_bin(year):
    """5-year acquisition bins, matching Inputs/metrics_77_by_calendar_5y_bin_*.json."""
    if pd.isna(year):
        return None
    lo = int(year) // 5 * 5
    return f"{lo}-{lo + 5}"


def build_site(name, meta_path, meta_cols, rename, parquet_path):
    t0 = time.time()
    print(f"\n=== {name} ===", flush=True)

    meta = pd.read_csv(meta_path, usecols=meta_cols, low_memory=False)
    meta = meta.rename(columns=rename)
    print(f"  metadata rows      {len(meta):,}  ({time.time()-t0:.0f}s)", flush=True)

    # 12SL codes live only in the preprocessed parquet; join them on basename==FileID
    par = pq.read_table(parquet_path, columns=["basename", "codes"]).to_pandas()
    meta = meta.merge(par, left_on="FileID", right_on="basename", how="left")
    matched = meta.basename.notna().mean()
    print(f"  parquet join rate  {100*matched:.2f}%", flush=True)

    meta["source"] = name
    meta["basename"] = meta["basename"].fillna(meta["FileID"])
    meta["race"] = meta["race_raw"].map(harmonize_race)
    meta["sex"] = (
        meta["sex_raw"].str.strip().str.capitalize().where(
            lambda s: s.isin(["Male", "Female"])
        )
    )
    if "ethnicity_raw" in meta.columns:
        meta["ethnicity"] = meta["ethnicity_raw"].map(harmonize_ethnicity)
    else:
        # Emory has NO ethnicity column. The only signal is HISPANIC in the race
        # field; everyone else is genuinely unknown, NOT "Not Hispanic".
        meta["ethnicity"] = pd.Series(
            pd.NA, index=meta.index, dtype="object"
        ).mask(
            meta["race_raw"].str.strip().str.upper() == "HISPANIC", "Hispanic"
        )

    meta["age_days"] = pd.to_numeric(meta["AgeAtAcquisition"], errors="coerce")

    # Three distinct states, never conflated downstream:
    #   age_known    -> the site recorded an age at all (MGH: 22.7% are not, §3.1)
    #   age_censored -> the age is the top-code sentinel, not a real value
    #   age_years    -> a REAL age; NaN when missing OR censored
    meta["age_known"] = meta["age_days"].notna()
    meta["age_censored"] = meta["age_days"] >= AGE_SENTINEL_DAYS
    meta["age_years"] = (meta["age_days"] / 365.25).where(~meta["age_censored"])
    meta["censor_floor_years"] = CENSOR_FLOOR_YEARS[name]

    # Censored rows carry no real age but their band IS known: MGH's sentinel is
    # 85+, Emory's is 90+, and both are >=85. Emory's real 85-89.9 land there too.
    band = pd.cut(meta["age_years"], bins=AGE_BINS, labels=AGE_LABELS, right=False)
    band = band.cat.add_categories([AGE_TOP_BAND])
    # 2026-11-30 fix: pd.cut stops at 85, so Emory's REAL ages of 85.0-89.9 (20,544
    # recordings) got no band and were analysed as "Missing". They belong in >=85.
    top = meta["age_censored"] | (meta["age_years"] >= AGE_BINS[-1])
    meta["age_band"] = band.where(~top, AGE_TOP_BAND)

    meta["acq_time"] = pd.to_datetime(meta["ECGAcquisitionTime"], errors="coerce")
    meta["acq_year"] = meta["acq_time"].dt.year
    meta["cal_bin"] = meta["acq_year"].map(calendar_bin)

    keep = [
        "source", "basename", "BDSPPatientID", "sex", "race", "race_raw",
        "ethnicity", "age_days", "age_years", "age_known", "age_censored",
        "censor_floor_years", "age_band", "acq_time", "acq_year", "cal_bin",
        "codes",
    ]
    out = meta[[c for c in keep if c in meta.columns]].copy()
    print(f"  built             {len(out):,} rows ({time.time()-t0:.0f}s)", flush=True)
    return out


mgh = build_site(
    "MGH",
    f"{ROOT}/I0001/metadata/metadata.csv",
    ["BDSPPatientID", "FileID", "SexDSC", "PatientRace", "EthnicGroupDSC",
     "AgeAtAcquisition", "ECGAcquisitionTime"],
    {"SexDSC": "sex_raw", "PatientRace": "race_raw", "EthnicGroupDSC": "ethnicity_raw"},
    f"{ROOT}/preprocessed/harvard_emory_ecg_data_merged_2025_10_11_012710_n_10608417.parquet",
)

emory = build_site(
    "Emory",
    f"{ROOT}/I0006/metadata/metadata.csv",
    ["BDSPPatientID", "FileID", "Sex", "PatientRace",
     "AgeAtAcquisition", "ECGAcquisitionTime"],
    {"Sex": "sex_raw", "PatientRace": "race_raw"},
    f"{ROOT}/preprocessed/harvard_emory_ecg_data_full_2026_02_17_171724_n_998844.parquet",
)

if unmapped:
    print(f"\n!! UNMAPPED RACE TOKENS (dropped): {sorted(unmapped)}", flush=True)

df = pd.concat([mgh, emory], ignore_index=True)
print(f"\npooled (pre-filter)   {len(df):,}", flush=True)

# --- waveform-existence filter: the analyzable / inference cohort --------------
with open(HAVE_NPY, "rb") as f:
    have = pickle.load(f)
df["has_npy"] = df.basename.isin(have)
print("has_npy by source:\n", df.groupby("source").has_npy.agg(["size", "sum"]), flush=True)

df = df[df.has_npy].drop(columns=["has_npy"]).copy()
print(f"\nANALYZABLE COHORT     {len(df):,} ECGs", flush=True)

# --- re-verify the per-site censoring story --------------------
# Cheap, and it is the single assumption the whole age analysis rests on.
print("\n--- age censoring check ---", flush=True)
for site in ["MGH", "Emory"]:
    s = df[df.source == site]
    real = s.age_years.dropna()                 # censored already excluded
    n_cens = int(s.age_censored.sum())
    gap = int(((s.age_days >= 85 * 365.25) & (s.age_days < AGE_SENTINEL_DAYS)).sum())
    print(f"  {site:<6s} max real age {real.max():.2f} y | "
          f"censored {n_cens:,} | real ages in [85, sentinel): {gap:,} "
          f"| declared floor {CENSOR_FLOOR_YEARS[site]}y", flush=True)

for c in ["source", "sex", "race", "ethnicity", "age_band", "cal_bin"]:
    df[c] = df[c].astype("category")

df.to_parquet(f"{OUT}/cohort.parquet", index=False, compression="zstd")
print(f"\nwrote {OUT}/cohort.parquet", flush=True)
