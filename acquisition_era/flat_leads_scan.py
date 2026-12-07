"""Zero-variance (flat) leads over the whole analyzed cohort.
One pass over preprocessed/ecg_npy: per-lead variance of each analyzed recording, same
definition as spectral_by_era.py (variance < 1e-8 = flat). Output: flat_leads_records.parquet
(basename, n_flat, mask = 12-bit lead mask in stored lead order, status) and
flat_leads_by_site_era.csv. usage: flat_leads_scan.py [e1|e2] [workers]  (e1 = MGH before 1990, e2 = MGH 1990 to 1995)"""
import sys, os, time, numpy as np, pandas as pd
from multiprocessing import Pool
ROOT = os.environ.get("HEEDB_ROOT", "/data/HEEDB"); NPY = ROOT + '/preprocessed/ecg_npy/'
OUT = ROOT + '/analyses/'
part = sys.argv[1]; W = int(sys.argv[2]) if len(sys.argv) > 2 else 48
EARLY = {'e1': ['1970-1975', '1975-1980', '1980-1985', '1985-1990'], 'e2': ['1990-1995']}

def one(b):
    try:
        a = np.load(NPY + b + '.npy')
        a = np.asarray(a, dtype=np.float64).reshape(a.shape[0], -1)
        if a.shape[1] != 12: return (b, -1, 0, 'shape%s' % (a.shape,))
        v = a.var(axis=0); m = v < 1e-8
        return (b, int(m.sum()), int((m * (1 << np.arange(12))).sum()), 'ok' if np.isfinite(a).all() else 'nonfinite')
    except Exception as e:
        return (b, -1, 0, type(e).__name__)

if __name__ == '__main__':
    c = pd.read_parquet(ROOT + '/demographics_analysis/cache/cohort.parquet', columns=['source', 'basename', 'cal_bin'])
    sel = (c.source == 'MGH') & c.cal_bin.astype(str).isin(EARLY[part])
    names = c.basename[sel].tolist()
    print(part, len(names), 'records', W, 'workers', flush=True)
    t0 = time.time(); res = []
    with Pool(W) as p:
        for i, r in enumerate(p.imap_unordered(one, names, chunksize=100)):
            res.append(r)
            if i % 20000 == 0: print(i, round(time.time() - t0), 's', flush=True)
    d = pd.DataFrame(res, columns=['basename', 'n_flat', 'mask', 'status'])
    d.to_parquet(OUT + f'flat_leads_records_{part}.parquet')
    print('done', len(d), round(time.time() - t0), 's'); print(d.status.value_counts())
