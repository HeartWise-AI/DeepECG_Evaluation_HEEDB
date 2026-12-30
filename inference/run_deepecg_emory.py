"""DeepECG-SL and DeepECG-SSL on Emory with aVL/aVF recomputed from I and II (aVL = I - II/2, aVF = II - I/2).
Same steps as DeepECG_Docker main.py (utils/analysis_pipeline.py + ecg_signal_processor.py): batches of 10,000 records in
manifest order, batch-level amplitude scaling on lead I, notch cleaning per lead, then both models. FFT loops are vectorised.
BERT label probabilities do not depend on the signal and are NOT recomputed.
As in the released pipeline, DeepECG-SSL is scored with dropout active (`SSL|` columns, used in the analyses); scores with
dropout disabled are stored next to them (`SSLeval|`).
Environment: HEEDB_ROOT, DEEPECG_DOCKER (DeepECG_Docker checkout with its weights), DEEPECG_SL_WEIGHTS (the DeepECG-SL .pt file).
Then run assemble_emory_scores.py.
usage: run_deepecg_emory.py $HEEDB_ROOT/outputs/deepecg_emory --fix 1 [--batches a:b] [--mod M --rem R] [--device cuda:0]"""
import argparse, os, sys, time, json
import numpy as np, pandas as pd, torch
from concurrent.futures import ProcessPoolExecutor
R = os.environ.get('HEEDB_ROOT', '/data/HEEDB'); D = os.environ.get('DEEPECG_DOCKER', '/app')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from emory_leads import fix_limb_leads
B = 10000

def load(a):
    path, fix = a
    try:
        x = np.load(path)
        if np.isnan(x).any(): return None, 'nan', 0.0
        if x.shape[-1] == 1: x = x.squeeze(-1)
        if x.shape[0] == 12: x = x.T
        if x.shape != (2500, 12): return None, f'shape {x.shape}', 0.0
        inc = float(np.abs(x[:, 2] - (x[:, 1] - x[:, 0])).max())
        if fix:
            x = fix_limb_leads(x)
        return x, '', inc
    except Exception as e:
        return None, f'{type(e).__name__}: {e}', 0.0

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--fix', type=int, required=True)
    ap.add_argument('--batches', default=None); ap.add_argument('--mod', type=int, default=1); ap.add_argument('--rem', type=int, default=0)
    ap.add_argument('--device', default='cuda:0'); ap.add_argument('--workers', type=int, default=24); ap.add_argument('--bs', type=int, default=256)
    a = ap.parse_args(); a.out = os.path.abspath(a.out); os.makedirs(a.out, exist_ok=True)
    pool = ProcessPoolExecutor(a.workers); list(pool.map(abs, range(a.workers)))   # fork before CUDA
    os.chdir(D); sys.path.insert(0, D)
    from utils.ecg_signal_processor import ECGSignalProcessor
    from utils.constants import ECG_PATTERNS, WCR_COLUMN_CONVERSION, PTBXL_POWER_RATIO
    from models.wcr_ecg_transformer import WCR_77_classes
    from scipy import fft as sf
    class P(ECGSignalProcessor):
        def plot_mean_spectrum(self, signals, **k):
            s = signals.astype(np.float32).astype(np.float64); tot = 0.0
            for i in range(0, len(s), 1000): tot = tot + np.abs(sf.fft(s[i:i+1000], axis=1, workers=16)).sum(0)
            return np.fft.fftfreq(s.shape[1], 1 / self.fs), tot / len(s)
        def flatten_batch(self, s, ranges):   # flatten_fft_peak for (N, 2500)
            F = sf.fft(s.astype(np.float64), axis=1, workers=16); fr = np.fft.fftfreq(s.shape[1], 1 / self.fs); n = s.shape[1] // 2
            G = F.copy()
            def unit(z):
                a = np.abs(z); return np.where(a > 0, z / np.where(a > 0, a, 1), 1.0)
            for lo, hi in set(ranges):
                if lo >= hi: continue
                i0 = max(np.searchsorted(fr[:n], lo, side='left'), 0); i1 = min(np.searchsorted(fr[:n], hi, side='right') - 1, n - 1)
                if i0 != i1:
                    ix = np.arange(i0, i1 + 1); t = (fr[ix] - fr[i0]) / (fr[i1] - fr[i0])
                    m0, m1 = np.abs(G[:, [i0]]), np.abs(G[:, [i1]]); m = m0 + (m1 - m0) * t
                    F[:, ix] = m * unit(G[:, ix])
                    if i0 > 0: F[:, -ix] = m * unit(G[:, -ix])
            return sf.ifft(F, axis=1, workers=16).real
    p = P()
    sl = torch.jit.load(os.environ['DEEPECG_SL_WEIGHTS'], map_location=a.device)
    ssl = WCR_77_classes('wcr_77_classes', torch.device(a.device), '')
    m = pd.read_parquet(os.path.join(HERE, '..', 'foundation_models', 'emory_manifest_local_n998843.parquet'), columns=['basename', 'npy_path'])
    nb = -(-len(m) // B); lo, hi = (map(int, a.batches.split(':')) if a.batches else (0, nb))
    cols = [f'{q}_sig_model' for q in ECG_PATTERNS]
    for b in range(lo, hi):
        if b % a.mod != a.rem: continue
        dst = f'{a.out}/batch_{b:03d}.parquet'
        if os.path.exists(dst): continue
        t0 = time.time(); d = m.iloc[b * B:(b + 1) * B]
        r = list(pool.map(load, [(q, a.fix) for q in d.npy_path], chunksize=50)); t1 = time.time()
        ok = np.array([x[0] is not None for x in r]); bad = [(n, x[1]) for n, x in zip(d.basename, r) if x[0] is None]
        X = np.stack([x[0] for x in r if x[0] is not None]); inc = int(sum(x[2] > 0.05 for x in r)); del r
        X *= PTBXL_POWER_RATIO / p.plot_mean_spectrum(X[:, :, 0])[1].mean()
        pk = p.detect_peaks_with_sliding_window(X[:, :, 0], window_size=5, std_threshold=5)
        if pk:
            Y = np.empty(X.shape, np.float32)
            for l in range(12):
                rg = p.widen_ranges(p.find_crossings_for_peaks(X[:, :, l], peak_ranges=pk))
                Y[:, :, l] = p.flatten_batch(X[:, :, l].astype(np.float32), rg)
            X = Y
        X = torch.from_numpy(X.astype(np.float32).transpose(0, 2, 1).copy()); t2 = time.time(); o1, o2, o3 = [], [], []
        torch.manual_seed(20261228 + b)
        with torch.no_grad():
            for i in range(0, len(X), a.bs):
                x = X[i:i + a.bs].to(a.device)
                ssl.model.train()   # as released: DeepECG_Docker never calls .eval(), so dropout is active
                o2.append(ssl(x)[:, WCR_COLUMN_CONVERSION].float().cpu().numpy())
                ssl.model.eval()
                o3.append(ssl(x)[:, WCR_COLUMN_CONVERSION].float().cpu().numpy())
                o1.append(torch.sigmoid(sl(x * (1 / 0.0048))).float().cpu().numpy())
        out = {}
        for k, o in (('SL', np.concatenate(o1)), ('SSL', np.concatenate(o2)), ('SSLeval', np.concatenate(o3))):
            f = np.full((len(d), 77), np.nan, np.float32); f[ok] = o; out[k] = f
        df = pd.DataFrame(np.hstack([out[k] for k in out]), columns=[f'{k}|{c}' for k in out for c in cols])
        df.insert(0, 'basename', d.basename.values); df.to_parquet(dst + '.tmp', index=False); os.replace(dst + '.tmp', dst)
        print(f'[{time.strftime("%F %T")}] batch {b}/{nb} n={len(d)} failed={len(bad)} {bad[:2]} limb_inconsistent={inc} peaks={len(pk)} '
              f'load {t1-t0:.0f}s prep {t2-t1:.0f}s gpu {time.time()-t2:.0f}s', flush=True)
    print('done', flush=True)

if __name__ == '__main__': main()
