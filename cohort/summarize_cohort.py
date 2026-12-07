"""Table 1 — cohort demographics, ECG-level and patient-level, per site and pooled.

Missingness is reported as its own row, never dropped.
Reads cache/cohort.parquet (built by build_cohort.py).

Age handling:
  * The 32,850-day top-code is a SENTINEL, not an age. It is excluded from every
    mean/SD/range. `age_years` is already NaN on censored rows.
  * The two sites censor at DIFFERENT ages — MGH at 85, Emory at 90 — so the
    censoring row is labelled per-site, and the shared top band is >=85 (the only
    ceiling both sites can express).
  * "Missing" (no age recorded) and "top-coded" (age recorded but censored) are
    separate rows. Conflating them was the original defect.

Age missingness is strongly systematic by calendar year on MGH, so
per authors' decision the full span is retained and calendar era is carried as a
covariate — §1b below reports age missingness per 5-year bin so a reader can see
which eras the age-stratified numbers actually rest on.
"""
import os
import pandas as pd

ROOT = os.environ.get("HEEDB_ROOT", "/data/HEEDB")
df = pd.read_parquet(f"{ROOT}/demographics_analysis/cache/cohort.parquet")

AGE_BAND_ORDER = ["<18", "18–29", "30–39", "40–49", "50–59", "60–69", "70–79",
                  "80–84", "≥85"]
RACE_ORDER = ["White", "Black or African American", "Asian",
              "Native Hawaiian or Pacific Islander",
              "American Indian or Alaska Native", "More than one race",
              "Other", "Missing"]
CENSOR_FLOOR = {"MGH": 85, "Emory": 90}

OUT = []


def w(s=""):
    OUT.append(s)
    print(s)


def cat_block(d, col, label, order=None):
    """Counts + % of a categorical, with an explicit Missing row."""
    v = d[col].astype("object")
    counts = v.value_counts(dropna=False)
    counts.index = [("Missing" if pd.isna(i) else i) for i in counts.index]
    if order:
        idx = [o for o in order if o in counts.index]
        idx += [i for i in counts.index if i not in idx]
        counts = counts.reindex(idx)
    n = len(d)
    w(f"  {label}")
    for k, c in counts.items():
        w(f"    {str(k):<40s} {c:>11,}  ({100*c/n:5.1f}%)")


def censor_label(sites):
    """The top-code means a different age at each site — never print one number.

    Top-coded rows are NOT missing: they have an age recorded, it is just a
    sentinel. They sit inside the ≥85 band and are excluded only from the
    summary statistics. Labelling them "of which" under Missing would be wrong.
    """
    floors = sorted({CENSOR_FLOOR[s] for s in sites})
    if len(floors) == 1:
        return f"Top-coded at {floors[0]}y (within ≥85)"
    parts = "/".join(f"{s} {CENSOR_FLOOR[s]}y" for s in sites)
    return f"Top-coded ({parts}; within ≥85)"


def age_block(d, sites):
    """Summary stats over REAL ages only; sentinel never enters mean/SD/range."""
    a = d["age_years"].dropna()          # censored rows are already NaN
    n = len(d)
    n_known = int(d["age_known"].sum())
    n_miss = n - n_known
    n_cens = int(d["age_censored"].fillna(False).sum())

    w("  Age at acquisition (years)")
    if len(a):
        w(f"    {'mean (SD)  [uncensored only]':<40s} {a.mean():>11.1f}  (± {a.std():.1f})")
        w(f"    {'median [IQR]  [uncensored only]':<40s} {a.median():>11.1f}  "
          f"[{a.quantile(.25):.1f}–{a.quantile(.75):.1f}]")
        w(f"    {'range  [uncensored only]':<40s} {a.min():>11.1f}  – {a.max():.1f}")
    for k, c in d["age_band"].value_counts().reindex(AGE_BAND_ORDER).items():
        c = 0 if pd.isna(c) else int(c)
        w(f"    {'  ' + str(k):<40s} {c:>11,}  ({100*c/n:5.1f}%)")
    w(f"    {'Missing (no age recorded)':<40s} {n_miss:>11,}  ({100*n_miss/n:5.1f}%)")
    w(f"    {censor_label(sites):<40s} {n_cens:>11,}  ({100*n_cens/n:5.1f}%)")
    if len(sites) > 1:
        w("    NOTE: the ≥85 band pools MGH's 85+ top-code with Emory's real 85–89")
        w("          plus its 90+ top-code. Ages above 85 are not resolvable at MGH.")


# ---------------------------------------------------------------- ECG level
w("=" * 78)
w("TABLE 1 — ECG-LEVEL  (unit = one ECG)")
w("=" * 78)

for site in ["MGH", "Emory"]:
    d = df[df.source == site]
    w(f"\n### {site}   n = {len(d):,} ECGs")
    cat_block(d, "sex", "Sex", ["Male", "Female", "Missing"])
    age_block(d, [site])
    cat_block(d, "race", "Race (harmonized)", RACE_ORDER)
    if site == "MGH":
        cat_block(d, "ethnicity", "Ethnicity", ["Hispanic", "Not Hispanic", "Missing"])
    else:
        w("  Ethnicity")
        w("    NOT COLLECTED at Emory — no ethnicity column exists.")
        h = int((df[df.source == "Emory"].race_raw.str.upper() == "HISPANIC").sum())
        w(f"    (only signal: {h:,} ECGs tagged HISPANIC in the *race* field)")

w(f"\n### POOLED   n = {len(df):,} ECGs")
cat_block(df, "sex", "Sex", ["Male", "Female", "Missing"])
age_block(df, ["MGH", "Emory"])
cat_block(df, "race", "Race (harmonized)", RACE_ORDER)
w("  Ethnicity")
w("    NOT POOLED — Emory does not collect ethnicity. See MGH block above.")

# ------------------------------------------- §1b age missingness by calendar era
w("")
w("=" * 78)
w("§1b  AGE MISSINGNESS BY 5-YEAR CALENDAR BIN")
w("     Age is missing on 22.7% of MGH ECGs and the missingness is systematic by")
w("     era, so age-stratified results lean on the recent years. Full span is")
w("     retained; calendar bin is carried as a stratum in the subgroup analysis.")
w("=" * 78)
for site in ["MGH", "Emory"]:
    d = df[df.source == site]
    g = d.groupby("cal_bin", observed=True).agg(
        n_ecgs=("age_known", "size"), n_known=("age_known", "sum"))
    g = g[g.n_ecgs > 0]
    g["pct_missing"] = 100 * (1 - g.n_known / g.n_ecgs)
    w(f"\n### {site}")
    w(f"    {'bin':<12s} {'n ECGs':>12s} {'% age missing':>15s}")
    for k, r in g.iterrows():
        w(f"    {str(k):<12s} {int(r.n_ecgs):>12,} {r.pct_missing:>14.1f}%")

# ------------------------------------------------------------ patient level
w("")
w("=" * 78)
w("TABLE 1 — PATIENT-LEVEL  (unit = one patient)")
w("  sex/race/ethnicity = the patient's most frequent non-null value")
w("  age = median of that patient's REAL (uncensored) ages; a patient whose ages")
w("        are all top-coded has no real age and is banded ≥85")
w("=" * 78)

nullpat = df.BDSPPatientID.isna()
w("\nECGs with a NULL BDSPPatientID (excluded from patient-level counts):")
for site in ["MGH", "Emory"]:
    n = int((nullpat & (df.source == site)).sum())
    tot = int((df.source == site).sum())
    w(f"  {site:<8s} {n:>9,} / {tot:,}  ({100*n/tot:.2f}%)")

pdf = df[~nullpat].copy()


def mode_or_na(s):
    s = s.dropna()
    return s.mode().iloc[0] if len(s) else None


def to_patients(d):
    g = d.groupby("BDSPPatientID", observed=True)
    pat = pd.DataFrame({
        "source": g.source.agg(mode_or_na),
        "sex": g.sex.agg(mode_or_na),
        "race": g.race.agg(mode_or_na),
        "ethnicity": g.ethnicity.agg(mode_or_na),
        "age_years": g.age_years.median(),      # real ages only (censored are NaN)
        "age_known": g.age_known.max(),
        "age_censored": g.age_censored.max(),
        "n_ecgs": g.size(),
    })
    # Band from the real median age; if the patient has no real age but was
    # top-coded, they are known to be ≥85 (MGH 85+, Emory 90+).
    band = pd.cut(pat.age_years, bins=[0, 18, 30, 40, 50, 60, 70, 80, 85],
                  labels=AGE_BAND_ORDER[:-1], right=False).cat.add_categories(["≥85"])
    # 2026-11-30 fix: a real median age of 85.0-89.9 (Emory) is >=85, not unbanded.
    band = band.where(~(pat.age_years >= 85), "≥85")
    pat["age_band"] = band.where(band.notna(), pat.age_censored.map({True: "≥85"}))
    return pat


pats = {site: to_patients(pdf[pdf.source == site]) for site in ["MGH", "Emory"]}

for site in ["MGH", "Emory"]:
    pat = pats[site]
    w(f"\n### {site}   n = {len(pat):,} patients   "
      f"({pat.n_ecgs.median():.0f} median ECGs/patient, max {pat.n_ecgs.max():,})")
    cat_block(pat, "sex", "Sex", ["Male", "Female", "Missing"])
    age_block(pat, [site])
    cat_block(pat, "race", "Race (harmonized)", RACE_ORDER)
    if site == "MGH":
        cat_block(pat, "ethnicity", "Ethnicity", ["Hispanic", "Not Hispanic", "Missing"])
    else:
        w("  Ethnicity")
        w("    NOT COLLECTED at Emory — no ethnicity column exists.")

# The pooled patient-level block the previous revision never emitted.
# BDSPPatientID is only unique WITHIN a site, so pooling concatenates the two
# per-site patient tables rather than regrouping on the raw ID.
allpat = pd.concat([pats["MGH"], pats["Emory"]], ignore_index=True)
w(f"\n### POOLED   n = {len(allpat):,} patients")
w("    (MGH + Emory patient tables concatenated — BDSPPatientID is only unique")
w("     within a site, so a patient seen at both sites would count twice; there")
w("     is no cross-site linkage key to detect that.)")
cat_block(allpat, "sex", "Sex", ["Male", "Female", "Missing"])
age_block(allpat, ["MGH", "Emory"])
cat_block(allpat, "race", "Race (harmonized)", RACE_ORDER)
w("  Ethnicity")
w("    NOT POOLED — Emory does not collect ethnicity. See MGH block above.")

with open(f"{ROOT}/demographics_analysis/TABLE1_cohort_demographics.txt", "w") as f:
    f.write("\n".join(OUT) + "\n")
print("\n\nwrote demographics_analysis/TABLE1_cohort_demographics.txt")
