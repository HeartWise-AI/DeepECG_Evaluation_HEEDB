"""Cache labels and DeepECG-SL/SSL scores as (77, N) memmaps for the patient-clustered and sensitivity analyses.
Label rule = paired_delong.py: MGH {p}_bert_gt >= 0.5; Emory {p}_bert_model >= BERT threshold.
Row order = MGH probs parquet, then Emory probs parquet (N = 11,224,134)."""
import ast, os, numpy as np, pandas as pd, pyarrow.parquet as pq
R=os.environ.get('HEEDB_ROOT', '/data/HEEDB'); C=f'{R}/demographics_analysis/cache'; O=f'{R}/analyses/clustered/cache'
os.makedirs(O,exist_ok=True)
for node in ast.parse(open(f"{R}/Inputs/constants.py").read()).body:
    if isinstance(node, ast.Assign) and any(getattr(t,"id",None)=="BERT_THRESHOLDS" for t in node.targets):
        BT=ast.literal_eval(node.value)
pf0=pq.ParquetFile(f'{C}/probs_MGH_DeepECG-SL.parquet')
pats=sorted(n[:-len('_sig_model')] for n in pf0.schema_arrow.names if n.endswith('_sig_model'))
bases=[]; 
for site in ['MGH','Emory']:
    b=pq.read_table(f'{C}/probs_{site}_DeepECG-SL.parquet',columns=['basename']).column(0).to_pylist()
    b2=pq.read_table(f'{C}/probs_{site}_DeepECG-SSL.parquet',columns=['basename']).column(0).to_pylist()
    assert b==b2; bases.append(pd.DataFrame({'basename':b,'source':site}))
meta=pd.concat(bases,ignore_index=True); N=len(meta); print(N)
coh=pq.read_table(f'{C}/cohort.parquet',columns=['source','basename','BDSPPatientID','sex','race','age_years','age_known','age_band','cal_bin','acq_year','codes']).to_pandas()
meta=meta.merge(coh,on=['source','basename'],how='left',validate='1:1'); assert len(meta)==N and meta.source.notna().all(), len(meta)
key=meta.source+'_'+meta.BDSPPatientID.astype('Int64').astype(str)
# 27,328 Emory recordings have no patient ID: each is its own cluster
key=key.where(meta.BDSPPatientID.notna(), 'noid_'+meta.basename)
meta['pid']=pd.factorize(key)[0].astype(np.int32)
meta['pid_missing']=meta.BDSPPatientID.isna()
# recordings released without any 12SL statement ('No codes found'); the text classifier labels them negative for all patterns
np.save(f'{O}/no_statement.npy', meta.codes.astype('string').str.contains('No codes', na=True).to_numpy(bool))
meta.drop(columns='codes').to_parquet(f'{O}/meta.parquet')
Y=np.lib.format.open_memmap(f'{O}/Y.npy','w+',np.int8,(len(pats),N))
S={m:np.lib.format.open_memmap(f'{O}/S_{m}.npy','w+',np.float32,(len(pats),N)) for m in ['SL','SSL']}
off=0
for site in ['MGH','Emory']:
    pl=pq.ParquetFile(f'{C}/probs_{site}_DeepECG-SL.parquet'); ps=pq.ParquetFile(f'{C}/probs_{site}_DeepECG-SSL.parquet')
    n=pl.metadata.num_rows; names=set(pl.schema_arrow.names)
    for i,p in enumerate(pats):
        gt='_bert_gt' if f'{p}_bert_gt' in names else '_bert_model'
        raw=pl.read(columns=[p+gt]).column(0).to_numpy(zero_copy_only=False).astype(np.float64)
        y=(raw>=(0.5 if gt=='_bert_gt' else BT[p]['threshold'])).astype(np.int8); y[np.isnan(raw)]=-1
        Y[i,off:off+n]=y
        S['SL'][i,off:off+n]=pl.read(columns=[p+'_sig_model']).column(0).to_numpy(zero_copy_only=False)
        S['SSL'][i,off:off+n]=ps.read(columns=[p+'_sig_model']).column(0).to_numpy(zero_copy_only=False)
    off+=n; print(site,'done',flush=True)
Y.flush(); [s.flush() for s in S.values()]
import json; json.dump(pats,open(f'{O}/patterns.json','w'))
print('nan labels',(np.asarray(Y)==-1).sum(), 'nan scores', int(np.isnan(S['SL']).sum()), int(np.isnan(S['SSL']).sum()))
