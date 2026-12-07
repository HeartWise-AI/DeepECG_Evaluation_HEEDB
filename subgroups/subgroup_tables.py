#!/usr/bin/env python3
"""
Manuscript-ready subgroup (fairness) tables for the HEEDB external-validation paper.

Consumes cache/fairness_cells.parquet (produced by fairness.py) and emits:

  SUBGROUP_TABLES.txt          human-readable tables for the Results section
  cache/subgroup_domain.parquet        domain x stratum x level macro-AUROC
  outputs/tables/TableS3_subgroup_by_pattern.csv   all 77 patterns, every cell
  outputs/tables/TableS4_subgroup_by_domain.csv    domain rollup

Two decisions that differ from FAIRNESS_SUMMARY.txt, both deliberate:

  1. 'Missing' is NOT a demographic group. Cells whose level is 'Missing' are
     excluded from every reported disparity and reported separately as a
     data-completeness finding. FAIRNESS_SUMMARY's worst-gap tables are
     dominated by Missing-vs-observed contrasts, which measure documentation,
     not model behaviour, and would be (correctly) rejected by a reviewer.

  2. Domain-level macro-AUROC is the unweighted mean of the pattern-level AUCs
     within a domain, matching the definition already used for Table 3. Its CI
     is propagated from the per-pattern DeLong SEs assuming independence across
     patterns; because patterns are scored on the same ECGs this is an
     approximation that is anti-conservative, and it is labelled as such
     wherever it is printed.
"""
import os
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("HEEDB_ROOT", "/data/HEEDB"))
HERE = ROOT / "demographics_analysis"


def _load_ecg_categories():
    """constants.py imports torch model wrappers at module scope, so read the
    literal out of the AST instead of importing it."""
    tree = ast.parse((ROOT / "Inputs" / "constants.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == "ECG_CATEGORIES" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise RuntimeError("ECG_CATEGORIES not found in Inputs/constants.py")


ECG_CATEGORIES = _load_ecg_categories()

SUPP = ROOT / "outputs" / "tables"
SUPP.mkdir(parents=True, exist_ok=True)

Z = 1.959963985

# Domains in the order the manuscript uses them.
DOMAIN_ORDER = [
    "Rhythm Disorders",
    "Conduction Disorder",
    "Enlargement of the heart chambers",
    "Pericarditis",
    "Infarction or ischemia",
    "Other diagnoses",
]
DOMAIN_LABEL = {
    "Rhythm Disorders": "Rhythm disorders",
    "Conduction Disorder": "Conduction disorders",
    "Enlargement of the heart chambers": "Chamber enlargement",
    "Pericarditis": "Pericarditis",
    "Infarction or ischemia": "Infarction/ischemia",
    "Other diagnoses": "Other diagnoses",
}
# Upstream ECG_CATEGORIES lists 'ST depression (anterior - V3-V4)' under both
# 'Infarction or ischemia' and 'Other diagnoses'. Assign each pattern to its
# FIRST-listed domain so domain macro-averages count it exactly once; see
# outputs/tables/TableS1_AHA_taxonomy.csv, where the duplication is footnoted.
PATTERN_TO_DOMAIN = {}
for _d, _pats in ECG_CATEGORIES.items():
    for _p in _pats:
        PATTERN_TO_DOMAIN.setdefault(_p, _d)

AGE_ORDER = ["<18", "18–29", "30–39", "40–49", "50–59", "60–69", "70–79", "80–84", "≥85"]
SEX_ORDER = ["Female", "Male"]
RACE_ORDER = [
    "White",
    "Black or African American",
    "Asian",
    "Native Hawaiian or Pacific Islander",
    "American Indian or Alaska Native",
    "More than one race",
    "Other",
]
LEVEL_ORDER = {"sex": SEX_ORDER, "age_band": AGE_ORDER, "race": RACE_ORDER}


def load():
    df = pd.read_parquet(HERE / "cache" / "fairness_cells.parquet")
    df["domain"] = df["diagnosis"].map(PATTERN_TO_DOMAIN)
    unmapped = sorted(df.loc[df["domain"].isna(), "diagnosis"].unique())
    if unmapped:
        print(f"WARNING: {len(unmapped)} patterns not in ECG_CATEGORIES: {unmapped}",
              file=sys.stderr)
    df["se"] = (df["auc_hi"] - df["auc_lo"]) / (2 * Z)
    return df


def domain_rollup(df):
    """Unweighted mean of pattern AUCs within a domain, per site/model/stratum/level."""
    ok = df[(~df["suppressed"]) & df["auc"].notna() & df["domain"].notna()]
    keys = ["site", "model", "stratum", "level", "domain"]
    g = ok.groupby(keys, dropna=False)
    out = g.agg(
        macro_auc=("auc", "mean"),
        n_patterns=("auc", "size"),
        min_auc=("auc", "min"),
        max_auc=("auc", "max"),
        se_sum_sq=("se", lambda s: float(np.sqrt(np.sum(np.square(s))))),
        n_ecgs=("n", "max"),
        n_pos=("n_pos", "sum"),
    ).reset_index()
    # SE of an unweighted mean of k patterns, independence assumed.
    out["macro_se"] = out["se_sum_sq"] / out["n_patterns"]
    out["macro_lo"] = (out["macro_auc"] - Z * out["macro_se"]).clip(0, 1)
    out["macro_hi"] = (out["macro_auc"] + Z * out["macro_se"]).clip(0, 1)

    # how many patterns in this domain were suppressed for this cell
    tot = (df[df["domain"].notna()]
           .groupby(keys, dropna=False).size().rename("n_patterns_total").reset_index())
    out = out.merge(tot, on=keys, how="left")
    out["n_suppressed"] = out["n_patterns_total"] - out["n_patterns"]
    return out.drop(columns=["se_sum_sq"])


def fmt_ci(v, lo, hi, dp=2):
    if pd.isna(v):
        return "—"
    return f"{v:.{dp}f} ({lo:.{dp}f} to {hi:.{dp}f})"


def gaps_excluding_missing(df, stratum):
    """Max-min AUC across *observed* levels only, per site/model/pattern."""
    ok = df[(df["stratum"] == stratum) & (~df["suppressed"]) & df["auc"].notna()
            & (df["level"] != "Missing")]
    rows = []
    for (site, model, dx), g in ok.groupby(["site", "model", "diagnosis"]):
        if len(g) < 2:
            continue
        hi = g.loc[g["auc"].idxmax()]
        lo = g.loc[g["auc"].idxmin()]
        rows.append({
            "site": site, "model": model, "diagnosis": dx,
            "domain": PATTERN_TO_DOMAIN.get(dx),
            "gap": hi["auc"] - lo["auc"],
            "best_level": hi["level"], "best_auc": hi["auc"], "best_n": hi["n"],
            "worst_level": lo["level"], "worst_auc": lo["auc"], "worst_n": lo["n"],
            "n_levels": len(g),
        })
    return pd.DataFrame(rows).sort_values("gap", ascending=False)


def main():
    df = load()
    dom = domain_rollup(df)
    dom.to_parquet(HERE / "cache" / "subgroup_domain.parquet", index=False)

    out = []
    w = out.append

    w("=" * 108)
    w("SUBGROUP PERFORMANCE — manuscript tables")
    w("  DeepECG-SL (EfficientNet-V2)  vs  DeepECG-SSL (waveform transformer)")
    w("  Source: demographics_analysis/cache/fairness_cells.parquet")
    w("  'Missing' levels are EXCLUDED from all disparity statistics and reported separately.")
    w("=" * 108)
    w("")

    # ---------------- Table 4: domain macro-AUROC by subgroup -----------------
    for stratum in ["sex", "race", "age_band"]:
        levels = LEVEL_ORDER[stratum]
        w("=" * 108)
        w(f"TABLE 4{'abc'[['sex','race','age_band'].index(stratum)]} — "
          f"Domain macro-AUROC by {stratum.upper()} (observed levels only)")
        w("=" * 108)
        for site in ["MGH", "Emory"]:
            w(f"\n### {site}")
            hdr = f"{'Domain':<22}{'Model':<13}" + "".join(f"{l[:20]:>22}" for l in levels)
            w(hdr)
            w("-" * len(hdr))
            for d in DOMAIN_ORDER:
                for model in ["DeepECG-SL", "DeepECG-SSL"]:
                    cells = []
                    for lv in levels:
                        r = dom[(dom.site == site) & (dom.model == model)
                                & (dom.stratum == stratum) & (dom.level == lv)
                                & (dom.domain == d)]
                        cells.append(f"{r.iloc[0]['macro_auc']:.3f}" if len(r) else "—")
                    w(f"{DOMAIN_LABEL[d]:<22}{model:<13}" + "".join(f"{c:>22}" for c in cells))
            w("")

    # ---------------- headline sentences for the Results text -----------------
    w("=" * 108)
    w("HEADLINE NUMBERS FOR THE RESULTS TEXT (2-dp, CI = approximate, see header)")
    w("=" * 108)
    for stratum, levels in [("sex", SEX_ORDER), ("age_band", ["18–29", "≥85", "<18"]),
                            ("race", ["White", "Black or African American", "Asian"])]:
        w(f"\n--- {stratum} ---")
        for site in ["MGH", "Emory"]:
            for model in ["DeepECG-SL", "DeepECG-SSL"]:
                sub = dom[(dom.site == site) & (dom.model == model) & (dom.stratum == stratum)]
                if sub.empty:
                    continue
                # all-domain macro (mean over the 6 domain macros)
                bits = []
                for lv in levels:
                    s = sub[sub.level == lv]
                    if s.empty:
                        bits.append(f"{lv}: —")
                        continue
                    m = s["macro_auc"].mean()
                    se = float(np.sqrt(np.sum(np.square(s["macro_se"])))) / len(s)
                    bits.append(f"{lv}: {m:.2f} ({m - Z*se:.2f} to {m + Z*se:.2f})")
                w(f"  {site:<6}{model:<13}" + " | ".join(bits))

    # ---------------- gaps excluding Missing ----------------------------------
    w("")
    w("=" * 108)
    w("WORST PATTERN-LEVEL DISPARITIES, 'Missing' EXCLUDED")
    w("=" * 108)
    gap_store = {}
    for stratum in ["sex", "race", "age_band", "cal_bin"]:
        g = gaps_excluding_missing(df, stratum)
        gap_store[stratum] = g
        w(f"\n--- {stratum} — distribution of the max-min AUROC gap ---")
        summ = (g.groupby(["site", "model"])["gap"]
                 .agg(median="median", p90=lambda s: s.quantile(0.90), max="max",
                      n_gt_05=lambda s: int((s > 0.05).sum()), n="size")
                 .reset_index())
        w(summ.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        w(f"\n--- {stratum} — worst 10 ---")
        cols = ["site", "model", "diagnosis", "gap", "best_level", "best_auc",
                "worst_level", "worst_auc", "n_levels"]
        w(g.head(10)[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        w("")

    # ---------------- the Missing finding, stated separately ------------------
    w("=" * 108)
    w("SEPARATE FINDING — ECGs with UNDOCUMENTED demographics")
    w("=" * 108)
    miss = df[(df.level == "Missing") & (~df.suppressed) & df.auc.notna()]
    obs = df[(df.level != "Missing") & (~df.suppressed) & df.auc.notna()]
    for stratum in ["sex", "race", "age_band"]:
        m = miss[miss.stratum == stratum]
        o = obs[obs.stratum == stratum]
        if m.empty:
            continue
        w(f"\n{stratum}: median AUROC on records with the field missing = {m.auc.median():.3f} "
          f"(n cells {len(m)});  on records with it recorded = {o.auc.median():.3f}")
        for site in ["MGH", "Emory"]:
            ms, os_ = m[m.site == site], o[o.site == site]
            if ms.empty:
                continue
            w(f"    {site}: missing {ms.auc.median():.3f}  vs  observed {os_.auc.median():.3f}  "
              f"(delta {os_.auc.median() - ms.auc.median():+.3f}); "
              f"n ECGs in the missing stratum = {ms.n.max():,}")

    # ---------------- suppression, as a coverage statement --------------------
    w("")
    w("=" * 108)
    w("COVERAGE / SUPPRESSION (n<100 or <20 in either class)")
    w("=" * 108)
    cov = (df.groupby(["stratum", "level"])
             .agg(cells=("suppressed", "size"), suppressed=("suppressed", "sum"))
             .reset_index())
    cov["pct"] = 100 * cov["suppressed"] / cov["cells"]
    cov = cov.sort_values("pct", ascending=False)
    w(cov[cov.suppressed > 0].to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    text = "\n".join(out)
    (HERE / "SUBGROUP_TABLES.txt").write_text(text)
    print(text)

    # ---------------- supplement exports --------------------------------------
    supp_cols = ["site", "model", "domain", "diagnosis", "stratum", "level", "n", "n_pos",
                 "prevalence", "prev_lo", "prev_hi", "auc", "auc_lo", "auc_hi",
                 "sens", "sens_lo", "sens_hi", "spec", "spec_lo", "spec_hi",
                 "suppressed", "reason"]
    df[supp_cols].sort_values(["site", "model", "domain", "diagnosis", "stratum", "level"]) \
        .to_csv(SUPP / "TableS3_subgroup_by_pattern.csv", index=False)
    dom.sort_values(["site", "model", "stratum", "level", "domain"]) \
        .to_csv(SUPP / "TableS4_subgroup_by_domain.csv", index=False)
    for stratum, g in gap_store.items():
        g.to_csv(SUPP / f"TableS5_gaps_{stratum}.csv", index=False)
    print(f"\nwrote {SUPP}/TableS3_subgroup_by_pattern.csv "
          f"({len(df):,} rows), TableS4, TableS5_*", file=sys.stderr)


if __name__ == "__main__":
    main()
