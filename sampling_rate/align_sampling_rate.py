"""fs.npy aligned with cache/meta.parquet rows (native sampling rate from file size)."""
import os
import numpy as np, pandas as pd
V=os.environ.get('HEEDB_ROOT', '/data/HEEDB')+'/analyses/clustered'
meta=pd.read_parquet(V+'/cache/meta.parquet',columns=['source','basename'])
f=pd.concat([pd.read_parquet(V+'/sampling_rate_mgh.parquet')[['basename','fs']].assign(source='MGH'),
             pd.read_parquet(V+'/sampling_rate_emory.parquet')[['basename','fs']].assign(source='Emory')])
m=meta.merge(f,on=['source','basename'],how='left')
assert len(m)==len(meta)
fs=m.fs.fillna(-1).astype(np.int16).values; np.save(V+'/cache/fs.npy',fs)
print(m.groupby(['source','fs'],dropna=False).size())
