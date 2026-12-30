"""AUROC by acquisition era and native sampling rate.
(1) recordings by site x 5-year bin x native sampling rate;
(2) per-pattern AUROC (and DeLong SE, independence) per cell, cells >= 100 recordings and >= 20 per class;
(3) median pattern-level era spread and excess over the sampling-error null (as spread_null.py) for:
    MGH all years, MGH 2009-2020 (the Emory window), Emory, MGH 250 Hz only, MGH 500 Hz only;
(4) mean-of-domain macro AUROC by bin x sampling rate at MGH.
Recordings without an acquisition date are excluded from (3).
Outputs, in analyses/clustered/: out/era_fs_counts.csv, out/era_cells.csv, out/era_spread_by_pattern.csv, out/era_spread_summary.csv, out/era_fs_macro.csv"""
import json, os, numpy as np, pandas as pd
from scipy.stats import rankdata
from joblib import Parallel, delayed
R = os.environ.get('HEEDB_ROOT', '/data/HEEDB'); V = R + '/analyses/clustered'; C = V + '/cache'
meta = pd.read_parquet(C + '/meta.parquet', columns=['source', 'cal_bin', 'acq_year'])
meta['fs'] = np.load(C + '/fs.npy')
pats = json.load(open(C + '/patterns.json'))
tax = pd.read_csv(R + '/outputs/tables/aha_taxonomy_77_patterns.csv'); dom = dict(zip(tax['Diagnostic pattern'], tax['AHA domain']))
src = meta.source.values; fs = meta.fs.values; yr = meta.acq_year.values; bins = meta.cal_bin.astype(str).values
cnt = meta.groupby(['source', 'cal_bin', 'fs'], observed=True).size().unstack('fs', fill_value=0).reset_index()
cnt.to_csv(V + '/out/era_fs_counts.csv', index=False); print(cnt.to_string())

SCOPES = {
    'MGH_all': (src == 'MGH'),
    'MGH_2009_2020': (src == 'MGH') & (yr >= 2009) & (yr <= 2020),
    'Emory': (src == 'Emory'),
    'MGH_250Hz': (src == 'MGH') & (fs == 250),
    'MGH_500Hz': (src == 'MGH') & (fs == 500),
}


def auc_se(y, s):
    m = y.sum(); n = len(y) - m
    r = rankdata(s); rp = rankdata(s[y]); rn = rankdata(s[~y])
    auc = (r[y].sum() - m * (m + 1) / 2) / (m * n)
    v10 = (r[y] - rp) / n          # placement of each positive among negatives
    v01 = 1 - (r[~y] - rn) / m
    se = np.sqrt(v10.var(ddof=1) / m + v01.var(ddof=1) / n)
    return auc, se


def pattern_cells(j):
    Y = np.load(C + '/Y.npy', mmap_mode='r'); y_all = np.asarray(Y[j])
    out = []
    for model in ('SL', 'SSL'):
        S = np.load(C + f'/S_{model}.npy', mmap_mode='r'); s_all = np.asarray(S[j])
        for scope, sm in SCOPES.items():
            for b in np.unique(bins[sm]):
                k = sm & (bins == b) & (y_all >= 0)
                y = y_all[k].astype(bool); npos = int(y.sum()); n = int(k.sum())
                rec = dict(pattern=pats[j], domain=dom[pats[j]], model=model, scope=scope, bin=b, n=n, n_pos=npos)
                if n >= 100 and npos >= 20 and n - npos >= 20:
                    rec['auc'], rec['se'] = auc_se(y, s_all[k].astype(np.float64))
                out.append(rec)
        # bin x fs at MGH
        for f in (250, 500):
            for b in np.unique(bins[src == 'MGH']):
                k = (src == 'MGH') & (fs == f) & (bins == b) & (y_all >= 0)
                y = y_all[k].astype(bool); npos = int(y.sum()); n = int(k.sum())
                rec = dict(pattern=pats[j], domain=dom[pats[j]], model=model, scope=f'MGH_bin_x_{f}Hz', bin=b, n=n, n_pos=npos)
                if n >= 100 and npos >= 20 and n - npos >= 20:
                    rec['auc'], rec['se'] = auc_se(y, s_all[k].astype(np.float64))
                out.append(rec)
    return out


cells = pd.DataFrame([r for rr in Parallel(n_jobs=40)(delayed(pattern_cells)(j) for j in range(len(pats))) for r in rr])
cells.to_csv(V + '/out/era_cells.csv', index=False)

rng = np.random.default_rng(20261130); rows = []
ok = cells[cells.auc.notna() & (cells.se > 0) & ~cells.scope.str.startswith('MGH_bin_x') & (cells.bin.astype(str) != 'nan')]
for (scope, model, p), g in ok.groupby(['scope', 'model', 'pattern']):
    if len(g) < 2: continue
    w = 1 / g.se.values ** 2; mu = (w * g.auc.values).sum() / w.sum()
    sim = np.clip(rng.normal(mu, g.se.values, size=(2000, len(g))), 0, 1); null = sim.max(1) - sim.min(1)
    obs = g.auc.max() - g.auc.min()
    rows.append(dict(scope=scope, model=model, pattern=p, n_levels=len(g), observed=obs, null_median=np.median(null), excess=obs - np.median(null)))
sp = pd.DataFrame(rows); sp.to_csv(V + '/out/era_spread_by_pattern.csv', index=False)
summ = sp.groupby(['scope', 'model']).agg(patterns=('observed', 'size'), median_bins=('n_levels', 'median'), max_bins=('n_levels', 'max'),
                                          median_spread=('observed', 'median'), median_excess=('excess', 'median')).reset_index()
summ.to_csv(V + '/out/era_spread_summary.csv', index=False); print(summ.round(3).to_string())

bx = cells[cells.scope.str.startswith('MGH_bin_x') & cells.auc.notna()].copy()
bx['fs'] = bx.scope.str.extract(r'(\d+)Hz').astype(int)
mac = (bx.groupby(['model', 'fs', 'bin', 'domain']).auc.mean().groupby(['model', 'fs', 'bin']).agg(['mean', 'size'])
       .rename(columns={'mean': 'macro_auc', 'size': 'domains'}).reset_index())
pc = bx.groupby(['model', 'fs', 'bin']).size().rename('patterns').reset_index()
mac = mac.merge(pc, on=['model', 'fs', 'bin'])
# common-pattern version: patterns evaluable in both rates for that bin and model
both = bx.pivot_table(index=['model', 'bin', 'pattern', 'domain'], columns='fs', values='auc').dropna().reset_index()
cm_ = (both.melt(id_vars=['model', 'bin', 'pattern', 'domain'], var_name='fs', value_name='auc')
       .groupby(['model', 'fs', 'bin', 'domain']).auc.mean().groupby(['model', 'fs', 'bin']).mean().rename('macro_auc_common').reset_index())
cm_['fs'] = cm_.fs.astype(int)
mac = mac.merge(cm_, on=['model', 'fs', 'bin'], how='left')
mac.to_csv(V + '/out/era_fs_macro.csv', index=False); print(mac.round(3).to_string())
open(V + '/logs/era_fs.DONE', 'w').write('ok')
