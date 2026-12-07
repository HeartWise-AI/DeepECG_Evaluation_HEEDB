"""Four-model comparison on the 11,027,773-record common set.
 (1) paired DeLong, DeepECG-SL and DeepECG-SSL vs ECGFounder and ECG-FM, 14 diagnoses,
     MGH column mapping, Benjamini-Hochberg within each DeepECG model (14 x 2 tests).
 (2) ECGFounder with the Emory-derived columns for the labels whose assignment differs
     between sites (PVC, VT): pooled and per-site AUROC, and the resulting macro AUROC.
 (3) (argument 'ap') AUPRC with 95% CIs from 100 subsamples of 80%, as for AUROC.
Outputs in analyses/: fm_paired_delong.csv, fm_emory_mapping_sensitivity.csv,
fm_auprc_ci.csv. Evaluation set and loaders are those of Inputs/fm_inference/compare_models.py."""
import sys, os, json, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, average_precision_score
ROOT = os.environ.get("HEEDB_ROOT", "/data/HEEDB")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_models as cm
OUT = ROOT + '/analyses/'; FM = cm.FM; LABELS = cm.LABELS; MODELS = cm.MODELS; Z = 1.959963985
log = cm.log

def midrank(x):
    from scipy.stats import rankdata
    return rankdata(x)

def delong(pos, neg):
    """Sun and Xu fast DeLong for k correlated curves (same as paired_delong.fast_delong)."""
    k, m = pos.shape; n = neg.shape[1]
    tx = np.empty((k, m)); ty = np.empty((k, n)); tz = np.empty((k, m + n))
    for r in range(k):
        tx[r] = midrank(pos[r]); ty[r] = midrank(neg[r]); tz[r] = midrank(np.concatenate([pos[r], neg[r]]))
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n; v10 = 1.0 - (tz[:, m:] - ty) / m
    return aucs, np.cov(v01) / m + np.cov(v10) / n

def bh(p):
    p = np.asarray(p, float); o = np.argsort(p); q = p[o] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]; out = np.empty_like(q); out[o] = np.clip(q, 0, 1); return out

def one_label(j, g, P):
    y = g.astype(bool); P = P.astype(np.float64)
    aucs, cov = delong(P[:, y], P[:, ~y]); rows = []
    for a in ('DeepECG-SL', 'DeepECG-SSL'):
        for b in ('ECGFounder', 'ECG-FM'):
            ia, ib = MODELS.index(a), MODELS.index(b)
            d = aucs[ia] - aucs[ib]; se = float(np.sqrt(cov[ia, ia] + cov[ib, ib] - 2 * cov[ia, ib])); z = d / se
            rows.append(dict(label=LABELS[j], deepecg=a, comparator=b, n=len(y), n_pos=int(y.sum()), auc_deepecg=aucs[ia],
                             auc_comparator=aucs[ib], diff=d, se=se, ci_lo=d - Z * se, ci_hi=d + Z * se, z=z, p=2 * norm.sf(abs(z))))
    return rows

def read_extra(cohort, cols):
    d = f'{FM}/{cohort}/ecg-founder'
    shards = sorted(f'{d}/{f}' for f in os.listdir(d) if f.endswith('.parquet'))
    df = pq.read_table(shards, columns=['file_name'] + cols).to_pandas()
    df['basename'] = df['file_name'].str.removesuffix('.base64')
    return df.set_index('basename')[cols].astype(np.float32)

def boot_ap(GT, PA, n, n_sub, seed):
    rng = np.random.RandomState(seed); idx = rng.choice(n, size=n_sub, replace=False); idx.sort()
    g = GT[:, idx]; out = np.empty(PA.shape[:2])
    for mi in range(PA.shape[0]):
        for j in range(PA.shape[1]): out[mi, j] = average_precision_score(g[j], PA[mi, j, idx])
    return out

def main():
    t0 = time.time()
    maps = {'ECG-FM': cm.fm_mapping('ecg-fm'), 'ECGFounder': cm.fm_mapping('ecg-founder')}
    em = pd.read_csv(f'{FM}/calibration_emory/calibration_ecg-founder.csv').set_index('deepecg_label')
    dis = [l for l in LABELS if em.loc[l, 'assigned_column'] != maps['ECGFounder'][l]]
    alt = {l: em.loc[l, 'assigned_column'] for l in dis}; log(f'Emory-derived columns: {alt}')
    holdout = set()
    for c in ['mgh', 'emory']:
        for line in open(f'{FM}/calibration_{c}/calibration_holdout_ecg-fm.txt'):
            s = line.strip()
            if s: holdout.add(s.removesuffix('.base64'))
    gts, predss, sites, extras = [], [], [], []
    for site, cohort in [('MGH', 'mgh'), ('Emory', 'emory')]:
        g, p = cm.build_site(site, cohort, maps); gts.append(g); predss.append(p); sites.append(np.full(len(g), site))
        extras.append(read_extra(cohort, list(alt.values())).reindex(g.index))
    GTdf = pd.concat(gts); index = GTdf.index
    GTa = np.ascontiguousarray(GTdf.to_numpy(np.int8).T)
    PA = np.ascontiguousarray(np.stack([pd.concat([p[m] for p in predss]).to_numpy(np.float32).T for m in MODELS]))
    EX = pd.concat(extras).to_numpy(np.float32).T; site_arr = np.concatenate(sites)
    keep = (~index.isin(holdout)) & np.isfinite(PA).all(axis=(0, 1))
    GT = np.ascontiguousarray(GTa[:, keep]); PA = np.ascontiguousarray(PA[:, :, keep]); EX = EX[:, keep]; site_arr = site_arr[keep]
    n = GT.shape[1]; log(f'evaluation set {n:,} (MGH {(site_arr == "MGH").sum():,}, Emory {(site_arr == "Emory").sum():,})')
    assert n == 11027773, n
    if 'ap' not in sys.argv:
        # ---- (2) Emory-mapping sensitivity
        fi = MODELS.index('ECGFounder'); rows = []
        base = {l: roc_auc_score(GT[j], PA[fi, j]) for j, l in enumerate(LABELS)}
        for k, l in enumerate(dis):
            j = LABELS.index(l); ok = np.isfinite(EX[k])
            for scope, sel in [('Pooled', np.ones(n, bool)), ('MGH', site_arr == 'MGH'), ('Emory', site_arr == 'Emory')]:
                s = sel & ok
                rows.append(dict(label=l, scope=scope, n=int(s.sum()), mgh_column=maps['ECGFounder'][l], emory_column=alt[l],
                                 auc_mgh_mapping=roc_auc_score(GT[j, s], PA[fi, j, s]), auc_emory_mapping=roc_auc_score(GT[j, s], EX[k, s]),
                                 auc_deepecg_sl=roc_auc_score(GT[j, s], PA[MODELS.index('DeepECG-SL'), j, s]),
                                 auc_deepecg_ssl=roc_auc_score(GT[j, s], PA[MODELS.index('DeepECG-SSL'), j, s])))
        sens = pd.DataFrame(rows)
        alt_auc = dict(base)
        for l in dis: alt_auc[l] = float(sens[(sens.label == l) & (sens.scope == 'Pooled')].auc_emory_mapping.iloc[0])
        sens['ecgfounder_macro_mgh_mapping'] = np.mean(list(base.values())); sens['ecgfounder_macro_emory_mapping'] = np.mean(list(alt_auc.values()))
        sens.to_csv(OUT + 'fm_emory_mapping_sensitivity.csv', index=False); print(sens.to_string()); log('mapping sensitivity written')
        # ---- (1) paired DeLong
        res = Parallel(n_jobs=14, prefer='processes')(delayed(one_label)(j, GT[j], PA[:, j]) for j in range(len(LABELS)))
        d = pd.DataFrame([r for rr in res for r in rr])
        d['p_bh'] = np.nan
        for a in d.deepecg.unique():
            m = d.deepecg == a; d.loc[m, 'p_bh'] = bh(d.loc[m, 'p'].values)
        d['significant_bh'] = d.p_bh < 0.05
        d.to_csv(OUT + 'fm_paired_delong.csv', index=False); print(d.to_string()); log('paired DeLong written')
    else:
        point = np.array([[average_precision_score(GT[j], PA[mi, j]) for j in range(len(LABELS))] for mi in range(len(MODELS))])
        n_sub = int(n * 0.8)
        boots = np.stack(Parallel(n_jobs=50, prefer='processes', verbose=5)(delayed(boot_ap)(GT, PA, n, n_sub, 42 + i) for i in range(100)))
        rows = []
        for mi, m in enumerate(MODELS):
            for j, l in enumerate(LABELS):
                rows.append(dict(model=m, label=l, auprc=point[mi, j], ci_lo=np.percentile(boots[:, mi, j], 2.5), ci_hi=np.percentile(boots[:, mi, j], 97.5)))
            mb = boots[:, mi].mean(axis=1)
            rows.append(dict(model=m, label='MACRO', auprc=point[mi].mean(), ci_lo=np.percentile(mb, 2.5), ci_hi=np.percentile(mb, 97.5)))
        pd.DataFrame(rows).to_csv(OUT + 'fm_auprc_ci.csv', index=False); log('AUPRC CIs written')
    log(f'DONE {(time.time() - t0) / 60:.1f} min')

if __name__ == '__main__':
    main()
