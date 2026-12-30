"""Emory native sampling rate from .dat size (120,000 B = 500 Hz, 60,000 B = 250 Hz)."""
import os, time, pandas as pd
from concurrent.futures import ProcessPoolExecutor
R=os.environ.get('HEEDB_ROOT', '/data/HEEDB')+'/'; W=R+'I0006/WFDB'; OUT=R+'analyses/clustered/'
def scan(d):
    return [(e.name[:-4], e.stat().st_size) for e in os.scandir(f'{W}/{d}') if e.name.endswith('.dat')]
if __name__=='__main__':
    os.makedirs(OUT+'logs',exist_ok=True)
    dirs=os.listdir(W); rows=[]
    with ProcessPoolExecutor(len(dirs)) as ex:
        for r in ex.map(scan,dirs): rows+=r; print(len(rows),flush=True)
    df=pd.DataFrame(rows,columns=['basename','dat_bytes'])
    df['fs']=df.dat_bytes.map({60000:250,120000:500}).fillna(-1).astype(int)
    df.to_parquet(OUT+'sampling_rate_emory.parquet'); print(df.fs.value_counts(), df.dat_bytes.value_counts().head(),flush=True)
    open(OUT+'logs/scan_fs_emory.DONE','w').write('ok')
