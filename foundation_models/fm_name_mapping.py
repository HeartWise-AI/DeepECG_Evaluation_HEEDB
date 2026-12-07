"""Sensitivity analysis: reference 8 mapped ECGFounder and ECG-FM outputs to DeepECG labels by released
label name. Rescore both comparators on the 14 shared diagnoses with that name-based mapping instead of the
empirical (calibration) one, on the same 11,027,773-record set, with paired DeLong and BH as in fm_paired.py.
Released order: ECG-FM = column header of reference 8's prediction files (17 outputs; ecgfm_XX = position XX);
ECGFounder = ECGFounder.json label list (150; ecgfounder_XXX = position XXX). Name -> DeepECG label: reference 8's
mhi_ecgfm_mapping.json and mhi_ecg_founder_mapping.json.
Output: analyses/fm_name_mapping_delong.csv, analyses/fm_name_mapping_columns.csv"""
import json, sys, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed
ROOT = os.environ.get("HEEDB_ROOT", "/data/HEEDB")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fm_paired as fp
cm = fp.cm; LABELS = cm.LABELS; MODELS = cm.MODELS
A = os.environ.get('FM_REF_DIR', '/data/fm_reference')  # reference 8's ECG-FM/ and ECGFounder/ folders

fm_order = open(f'{A}/ECG-FM/predictions_ukb.csv').readline().strip().split(',')[1:]
fm_name = {v: k for k, v in json.load(open(f'{A}/ECG-FM/mhi_ecgfm_mapping.json')).items()}
fd_order = [d['diagnosis'] for d in json.load(open(f'{A}/ECGFounder/ECGFounder.json'))['labels']]
fd_name = {v: k for k, v in json.load(open(f'{A}/ECGFounder/mhi_ecg_founder_mapping.json')).items()}
NAME_MAPS = {
    'ECG-FM': {l: 'ecgfm_%02d_%s' % (fm_order.index(fm_name[l]), None) for l in LABELS},
    'ECGFounder': {l: 'ecgfounder_%03d' % fd_order.index(fd_name[l]) for l in LABELS},
}
# ECG-FM parquet columns carry a (discarded) hypothesised name suffix; resolve by numeric prefix
import pyarrow.parquet as pq, os
d = f'{cm.FM}/emory/ecg-fm'; cols = pq.ParquetFile(f'{d}/' + sorted(x for x in os.listdir(d) if x.endswith('.parquet'))[0]).schema.names
by_pos = {c.split('_')[1]: c for c in cols if c.startswith('ecgfm_')}
NAME_MAPS['ECG-FM'] = {l: by_pos['%02d' % fm_order.index(fm_name[l])] for l in LABELS}
EMP = {'ECG-FM': cm.fm_mapping('ecg-fm'), 'ECGFounder': cm.fm_mapping('ecg-founder')}
rows = []
for m in NAME_MAPS:
    for l in LABELS:
        rows.append(dict(model=m, label=l, released_name=(fm_name if m == 'ECG-FM' else fd_name)[l],
                         name_column=NAME_MAPS[m][l], empirical_column=EMP[m][l], same=NAME_MAPS[m][l] == EMP[m][l]))
colmap = pd.DataFrame(rows); colmap.to_csv(fp.OUT + 'fm_name_mapping_columns.csv', index=False); print(colmap.to_string())


def main():
    t0 = time.time()
    holdout = set()
    for c in ['mgh', 'emory']:
        for line in open(f'{cm.FM}/calibration_{c}/calibration_holdout_ecg-fm.txt'):
            if line.strip(): holdout.add(line.strip().removesuffix('.base64'))
    gts, predss = [], []
    for site, cohort in [('MGH', 'mgh'), ('Emory', 'emory')]:
        g, p = cm.build_site(site, cohort, NAME_MAPS); gts.append(g); predss.append(p)
    GTdf = pd.concat(gts); index = GTdf.index
    GT = GTdf.to_numpy(np.int8).T
    PA = np.stack([pd.concat([p[m] for p in predss]).to_numpy(np.float32).T for m in MODELS])
    keep = (~index.isin(holdout)) & np.isfinite(PA).all(axis=(0, 1))
    GT = np.ascontiguousarray(GT[:, keep]); PA = np.ascontiguousarray(PA[:, :, keep])
    print(f'evaluation set {GT.shape[1]:,} (empirical-mapping set was 11,027,773)', flush=True)
    res = Parallel(n_jobs=14, prefer='processes')(delayed(fp.one_label)(j, GT[j], PA[:, j]) for j in range(len(LABELS)))
    d = pd.DataFrame([r for rr in res for r in rr]); d['p_bh'] = np.nan
    for a in d.deepecg.unique():
        m = d.deepecg == a; d.loc[m, 'p_bh'] = fp.bh(d.loc[m, 'p'].values)
    d['significant_bh'] = d.p_bh < 0.05
    d.to_csv(fp.OUT + 'fm_name_mapping_delong.csv', index=False); print(d.to_string())
    print(f'DONE {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
