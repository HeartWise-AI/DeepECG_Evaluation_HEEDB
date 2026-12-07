"""Summarize flat_leads_records_e1.parquet (and _e2 if present) by acquisition era; cross with the 12SL poor-data-quality flag."""
import os, numpy as np, pandas as pd
ROOT = os.environ.get("HEEDB_ROOT", "/data/HEEDB"); A = ROOT + '/analyses/'
d = pd.concat([pd.read_parquet(A + f) for f in ('flat_leads_records_e1.parquet', 'flat_leads_records_e2.parquet') if os.path.exists(A + f)])
c = pd.read_parquet(ROOT + '/demographics_analysis/cache/cohort.parquet', columns=['basename', 'cal_bin'])
d = d.merge(c, on='basename'); d['era'] = d.cal_bin.astype(str)
print(d.status.value_counts().to_dict())
ok = d[d.n_flat >= 0]
g = ok.groupby('era').agg(n=('n_flat', 'size'), n_any_flat=('n_flat', lambda x: int((x > 0).sum())), n_5plus_flat=('n_flat', lambda x: int((x >= 5).sum()))).reset_index()
g['pct_5plus_flat'] = 100 * g.n_5plus_flat / g.n
g = g[g.n >= 1000]; g.to_csv(A + 'flat_leads_by_era.csv', index=False); print(g.to_string())
five = ok[ok.n_flat >= 5]
print('n_flat distribution among >=5:', five.n_flat.value_counts().head(5).to_dict())
print('lead masks (bit i = stored lead i flat):', {format(int(k), '012b')[::-1]: int(v) for k, v in five['mask'].value_counts().head(5).items()})
if os.path.exists(A + 'rad_mgh_records.parquet'):
    r = pd.read_parquet(A + 'rad_mgh_records.parquet', columns=['basename', 'diagnosis_text', 'pos'])
    r['pq'] = r.diagnosis_text.str.contains('poor data quality', case=False, na=False)
    m = ok.merge(r[['basename', 'pq', 'pos']], on='basename'); m['flat5'] = m.n_flat >= 5
    x = pd.crosstab([m.era, m.flat5], m.pq); print(x)
    y = m.groupby(['era', 'flat5']).agg(n=('pq', 'size'), poor_quality=('pq', 'mean'), right_axis_label=('pos', 'mean')).reset_index()
    y.to_csv(A + 'flat_leads_vs_poor_quality.csv', index=False); print(y.round(3).to_string())
