"""Replace the Emory DeepECG scores in the parquet cache with the lead-corrected scores of run_deepecg_emory.py.
The original files (cohort/convert_probs.py) are moved to cache/uncorrected_leads/; the labels, which do not depend on the
signal, are kept. Also writes analyses/emory_lead_correction_effect.csv: per-pattern Emory AUROC before and after the
correction, and with dropout disabled for DeepECG-SSL.
usage: python assemble_emory_scores.py [batch_dir]      default: $HEEDB_ROOT/outputs/deepecg_emory"""
import ast, glob, os, shutil, sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

R = os.environ.get('HEEDB_ROOT', '/data/HEEDB')
CACHE = f'{R}/demographics_analysis/cache'; OLD = f'{CACHE}/uncorrected_leads'
N_EMORY, N_BATCH = 998843, 100
D = {}


def one(k):
    y, o, v, e = D[k]
    if y.sum() in (0, len(y)):
        return None
    q = lambda s: roc_auc_score(y, s)
    return dict(model=k[0], pattern=k[1], n_pos=int(y.sum()), uncorrected=q(o), corrected=q(v),
                corrected_dropout_off=q(e) if e is not None else np.nan, mean_abs_score_change=float(np.abs(v - o).mean()))


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else f'{R}/outputs/deepecg_emory'
    files = [f'{src}/batch_{i:03d}.parquet' for i in range(N_BATCH)]
    missing = [f for f in files if not os.path.exists(f)]; assert not missing, missing
    new = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True); assert len(new) == N_EMORY, len(new)
    for nd in ast.parse(open(f'{R}/Inputs/constants.py').read()).body:
        if isinstance(nd, ast.Assign) and nd.targets[0].id == 'BERT_THRESHOLDS':
            thr = ast.literal_eval(nd.value)
    os.makedirs(OLD, exist_ok=True); os.makedirs(f'{R}/analyses', exist_ok=True)
    for m, k in (('DeepECG-SL', 'SL'), ('DeepECG-SSL', 'SSL')):
        name = f'probs_Emory_{m}.parquet'
        if not os.path.exists(f'{OLD}/{name}'):
            shutil.move(f'{CACHE}/{name}', f'{OLD}/{name}')
        pf = pq.ParquetFile(f'{OLD}/{name}'); t = pf.read()
        assert t.column('basename').to_pylist() == new.basename.tolist()
        pats = [c[:-10] for c in t.column_names if c.endswith('_sig_model')]; assert len(pats) == 77
        for p in pats:
            c = f'{p}_sig_model'; v = new[f'{k}|{c}'].to_numpy(np.float32); o = t.column(c).to_numpy()
            assert np.isnan(v).sum() <= np.isnan(o).sum(), (m, p)
            D[m, p] = (t.column(f'{p}_bert_model').to_numpy() >= np.float32(thr[p]['threshold']), o, v,
                       new[f'SSLeval|{c}'].to_numpy(np.float32) if k == 'SSL' else None)
            i = t.column_names.index(c); t = t.set_column(i, t.schema.field(c), pa.array(v, type=t.schema.field(c).type))
        tmp = f'{CACHE}/{name}.tmp'
        pq.write_table(t, tmp, compression='zstd', row_group_size=pf.metadata.row_group(0).num_rows)
        os.replace(tmp, f'{CACHE}/{name}'); print('wrote', name, t.num_rows, flush=True)
    with ProcessPoolExecutor(int(os.environ.get('NJOBS', 20))) as ex:
        d = pd.DataFrame([x for x in ex.map(one, D) if x])
    d['change'] = d.corrected - d.uncorrected; d['dropout_off_minus_on'] = d.corrected_dropout_off - d.corrected
    d.to_csv(f'{R}/analyses/emory_lead_correction_effect.csv', index=False)
    print(d.groupby('model')[['uncorrected', 'corrected', 'corrected_dropout_off']].mean().round(4).to_string())


if __name__ == '__main__':
    main()
