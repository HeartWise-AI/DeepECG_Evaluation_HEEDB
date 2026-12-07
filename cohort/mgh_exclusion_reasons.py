"""Why the 383,124 released MGH recordings have no preprocessed waveform.
Reads the WFDB header (.hea) of every released MGH record that is not in the analyzed cohort and classifies it:
  unreadable   header or signal file missing, empty or unparseable, or signal file smaller than the header declares
  missing lead fewer than 12 signals declared
  incomplete   fewer than 10 s of signal (samples / sampling frequency)
  none found   header and file look complete (reason not identifiable from the files)
Output: mgh_exclusion_records.parquet, mgh_exclusion_reasons.csv. usage: mgh_exclusion_reasons.py [workers]"""
import os, sys, pandas as pd, pyarrow.parquet as pq
from multiprocessing import Pool
ROOT = os.environ.get("HEEDB_ROOT", "/data/HEEDB"); A = ROOT + '/analyses/'

def one(args):
    b, hea = args
    try:
        with open(hea) as f: lines = [l.strip() for l in f if l.strip() and not l.startswith('#')]
    except Exception as e:
        return (b, 'unreadable', 'header: ' + type(e).__name__, -1, -1.0, -1)
    try:
        h = lines[0].split(); nsig = int(h[1]); fs = float(h[2].split('/')[0]); ns = int(h[3])
    except Exception:
        return (b, 'unreadable', 'header unparseable', -1, -1.0, -1)
    d = os.path.dirname(hea); files = {l.split()[0] for l in lines[1:1 + nsig] if l.split()}
    size = 0
    for fn in files:
        try: size += os.path.getsize(os.path.join(d, fn))
        except Exception: return (b, 'unreadable', 'signal file missing', nsig, fs, ns)
    if size == 0: return (b, 'unreadable', 'signal file empty', nsig, fs, ns)
    if nsig < 12: return (b, 'missing lead', '%d signals' % nsig, nsig, fs, ns)
    if fs <= 0 or ns / fs < 10: return (b, 'incomplete', '%.1f s' % (ns / fs if fs > 0 else 0), nsig, fs, ns)
    if size < nsig * ns * 2: return (b, 'unreadable', 'signal file shorter than declared', nsig, fs, ns)
    return (b, 'none found', '', nsig, fs, ns)

if __name__ == '__main__':
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 48
    m = pq.read_table(ROOT + '/preprocessed/harvard_emory_ecg_data_merged_2025_10_11_012710_n_10608417.parquet', columns=['basename', 'filepath']).to_pandas()
    c = pd.read_parquet(ROOT + '/demographics_analysis/cache/cohort.parquet', columns=['source', 'basename'])
    ex = m[~m.basename.isin(set(c.basename[c.source == 'MGH']))]
    print('excluded', len(ex), flush=True); assert len(ex) == 383124
    with Pool(W) as p: res = p.map(one, list(zip(ex.basename, ex.filepath)), chunksize=500)
    d = pd.DataFrame(res, columns=['basename', 'reason', 'detail', 'n_sig', 'fs', 'n_samples']); d.to_parquet(A + 'mgh_exclusion_records.parquet')
    s = d.groupby(['reason', 'detail']).size().reset_index(name='n').sort_values('n', ascending=False); s.to_csv(A + 'mgh_exclusion_reasons.csv', index=False)
    print(d.reason.value_counts()); print(s.head(25).to_string()); print(d.groupby('reason')[['n_sig', 'fs', 'n_samples']].agg(['min', 'median', 'max']))
