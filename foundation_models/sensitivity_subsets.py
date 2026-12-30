"""Four-model comparison (14 shared diagnoses, 11,027,773-record common set, calibration holdout excluded)
re-run within the sensitivity subsets: adult (documented age >= 18 or undocumented), adult_known,
native 250 Hz vs 500 Hz recordings (per site and pooled). Same loaders and mapping as fm_paired.py.
Per subset: per-diagnosis AUROC for the 4 models, macro, and paired DeLong (DeepECG vs comparator, BH within model).
Needs sl_vs_ssl/build_arrays.py and sampling_rate/ to have run.
Output, in analyses/clustered/: out/fm_subsets.csv (per diagnosis) and out/fm_subsets_summary.csv."""
import sys, os, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
R = os.environ.get('HEEDB_ROOT', '/data/HEEDB')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_models as cm
from fm_paired import delong, bh
from scipy.stats import norm
V = R + '/analyses/clustered'; LABELS = cm.LABELS; MODELS = cm.MODELS; Z = 1.959963985


def one(j, g, P):
    y = g.astype(bool); P = P.astype(np.float64)
    aucs, cov = delong(P[:, y], P[:, ~y]); rows = []
    for a in ('DeepECG-SL', 'DeepECG-SSL'):
        for b in ('ECGFounder', 'ECG-FM'):
            ia, ib = MODELS.index(a), MODELS.index(b); d = aucs[ia] - aucs[ib]
            se = float(np.sqrt(max(cov[ia, ia] + cov[ib, ib] - 2 * cov[ia, ib], 1e-300)))
            rows.append(dict(label=LABELS[j], deepecg=a, comparator=b, n_pos=int(y.sum()), auc_deepecg=aucs[ia], auc_comparator=aucs[ib],
                             diff=d, p=2 * norm.sf(abs(d / se))))
    return rows, {m: aucs[i] for i, m in enumerate(MODELS)}


def main():
    for d_ in ('out', 'logs'):
        os.makedirs(f'{V}/{d_}', exist_ok=True)
    maps = {'ECG-FM': cm.fm_mapping('ecg-fm'), 'ECGFounder': cm.fm_mapping('ecg-founder')}
    holdout = set()
    for c in ['mgh', 'emory']:
        for line in open(f'{cm.FM}/calibration_{c}/calibration_holdout_ecg-fm.txt'):
            s = line.strip()
            if s: holdout.add(s.removesuffix('.base64'))
    gts, predss, sites = [], [], []
    for site, cohort in [('MGH', 'mgh'), ('Emory', 'emory')]:
        g, p = cm.build_site(site, cohort, maps); gts.append(g); predss.append(p); sites.append(np.full(len(g), site))
    GTdf = pd.concat(gts); index = GTdf.index
    GT = np.ascontiguousarray(GTdf.to_numpy(np.int8).T)
    PA = np.ascontiguousarray(np.stack([pd.concat([p[m] for p in predss]).to_numpy(np.float32).T for m in MODELS]))
    site = np.concatenate(sites)
    keep = (~index.isin(holdout)) & np.isfinite(PA).all(axis=(0, 1))
    GT = GT[:, keep]; PA = PA[:, :, keep]; site = site[keep]; bases = index[keep]
    assert GT.shape[1] == 11027773, GT.shape
    meta = pd.read_parquet(V + '/cache/meta.parquet', columns=['basename', 'pid', 'age_years', 'age_known'])
    meta['fs'] = np.load(V + '/cache/fs.npy'); meta['nostat'] = np.load(V + '/cache/no_statement.npy')
    meta = meta.set_index('basename').reindex(bases)
    assert meta.pid.notna().all()
    age = meta.age_years.values; known = meta.age_known.values.astype(bool); fs = meta.fs.values
    subsets = {'full': np.ones(len(site), bool), 'adult': ~(known & (age < 18)), 'adult_known': known & ~(age < 18),
               'with_statement': ~meta.nostat.values.astype(bool),
               'mgh250': (site == 'MGH') & (fs == 250), 'mgh500': (site == 'MGH') & (fs == 500),
               'emory500': (site == 'Emory') & (fs == 500), 'emory250': (site == 'Emory') & (fs == 250),
               'all250': fs == 250, 'all500': fs == 500}
    rows, summ = [], []
    for name, m in subsets.items():
        t = time.time()
        res = Parallel(n_jobs=14)(delayed(one)(j, GT[j, m], PA[:, j, m]) for j in range(len(LABELS)))
        d = pd.DataFrame([r for rr, _ in res for r in rr]); d['subset'] = name
        d['p_bh'] = np.nan
        for a in d.deepecg.unique():
            k = d.deepecg == a; d.loc[k, 'p_bh'] = bh(d.loc[k, 'p'].values)
        rows.append(d)
        macro = {mm: np.mean([a[mm] for _, a in res]) for mm in MODELS}
        s = dict(subset=name, ecgs=int(m.sum()), patients=int(meta.pid.values[m].astype(np.int64).size and pd.unique(meta.pid.values[m]).size),
                 **{f'macro_{k}': v for k, v in macro.items()})
        for a in ('DeepECG-SL', 'DeepECG-SSL'):
            for b in ('ECGFounder', 'ECG-FM'):
                x = d[(d.deepecg == a) & (d.comparator == b)]
                s[f'{a}>{b}'] = int(((x['diff'] > 0) & (x.p_bh < 0.05)).sum())
                s[f'{b}>{a}'] = int(((x['diff'] < 0) & (x.p_bh < 0.05)).sum())
        summ.append(s); print(s, f'{time.time() - t:.0f}s', flush=True)
    pd.concat(rows).to_csv(V + '/out/fm_subsets.csv', index=False)
    pd.DataFrame(summ).to_csv(V + '/out/fm_subsets_summary.csv', index=False)
    open(V + '/logs/fm_subsets.DONE', 'w').write('ok')


if __name__ == '__main__':
    main()
