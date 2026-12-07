"""Spread expected under no heterogeneity (sampling error alone).
For each site, model, stratum and pattern: the levels' AUROCs are redrawn 2,000 times from
N(common AUROC, DeLong SE of that level squared), the common AUROC being the inverse-variance
weighted mean of the levels. The null spread (max minus min) therefore reflects only the number
of levels and their sampling error. Reported: observed spread, null median and 95th percentile,
excess (observed minus null median) and whether observed exceeds the null 95th percentile.
'Missing' levels are excluded, as in the manuscript. Output: spread_null_by_pattern.csv, spread_null_summary.csv"""
import os
import numpy as np, pandas as pd
ROOT = os.environ.get("HEEDB_ROOT", "/data/HEEDB"); Z = 1.959964
f = pd.read_parquet(ROOT + '/demographics_analysis/cache/fairness_cells.parquet')
f = f[(~f.suppressed) & (f.level != 'Missing') & f.auc.notna()].copy()
f['auc'] = f.auc.astype(float); f['se'] = (f.auc_hi.astype(float) - f.auc_lo.astype(float)) / (2 * Z)
f = f[f.se > 0]
rng = np.random.default_rng(20261130); rows = []
for (site, model, stratum, dx), g in f.groupby(['site', 'model', 'stratum', 'diagnosis']):
    if len(g) < 2: continue
    w = 1 / g.se.values ** 2; mu = (w * g.auc.values).sum() / w.sum()
    sim = np.clip(rng.normal(mu, g.se.values, size=(2000, len(g))), 0, 1); null = sim.max(1) - sim.min(1)
    obs = g.auc.max() - g.auc.min()
    rows.append(dict(site=site, model=model, stratum=stratum, diagnosis=dx, n_levels=len(g), observed=obs, null_median=np.median(null),
                     null_p95=np.percentile(null, 95), excess=obs - np.median(null), above_null_p95=obs > np.percentile(null, 95)))
d = pd.DataFrame(rows); d.to_csv('spread_null_by_pattern.csv', index=False)
s = d.groupby(['stratum', 'site', 'model']).agg(patterns=('observed', 'size'), median_levels=('n_levels', 'median'), median_observed=('observed', 'median'),
      median_null=('null_median', 'median'), median_excess=('excess', 'median'), n_above_null_p95=('above_null_p95', 'sum')).reset_index()
s['pct_above_null_p95'] = 100 * s.n_above_null_p95 / s.patterns
s.to_csv('spread_null_summary.csv', index=False); print(s.round(3).to_string())
