"""Native sampling rate of every MGH recording, from the .mat size in WFDB directory listings
(60,024 B = 12 x 2,500 x int16 = 250 Hz; 120,024 B = 12 x 5,000 = 500 Hz; checked against .hea
on 30 random records). Emory: see scan_emory.py.
Output: sampling_rate_mgh.parquet (basename, mat_bytes, fs)."""
import os, time, random, pandas as pd
from concurrent.futures import ProcessPoolExecutor
R=os.environ.get('HEEDB_ROOT', '/data/HEEDB')+'/'; W=R+'I0001/WFDB'
OUT=R+'analyses/clustered/'
def scan(d):
    out=[]
    for e in os.scandir(f'{W}/{d}'):
        if e.name.endswith('.mat'): out.append((e.name[:-4], e.stat().st_size))
    return out
if __name__=='__main__':
    os.makedirs(OUT+'logs',exist_ok=True)
    t=time.time()
    dirs=[f'{s}/{y}/{m}' for s in os.listdir(W) for y in os.listdir(f'{W}/{s}') for m in os.listdir(f'{W}/{s}/{y}')]
    rows=[]
    with ProcessPoolExecutor(44) as ex:
        for i,r in enumerate(ex.map(scan,dirs)):
            rows+=r; print(i,len(rows),round(time.time()-t),flush=True)
    df=pd.DataFrame(rows,columns=['basename','mat_bytes'])
    df['fs']=df.mat_bytes.map({60024:250,120024:500}).fillna(-1).astype(int)
    df.to_parquet(OUT+'sampling_rate_mgh.parquet')
    print(df.fs.value_counts(),flush=True)
    open(OUT+'logs/scan_fs.DONE','w').write('ok')
