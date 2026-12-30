"""Per-pattern and domain AUROC for DeepECG-SL and DeepECG-SSL on a subset of recordings,
with patient-clustered bootstrap CIs. This is the primary DeepECG-SL versus DeepECG-SSL comparison.

Bootstrap: B Poisson(1) weights per PATIENT (multiplier bootstrap; a patient's recordings share a
weight, so repeated recordings are resampled together). The same weights are used for both models
and every pattern within a replicate, so model differences and domain macro-averages are paired.
AUROC is the weighted Mann-Whitney statistic with ties counted one half.

usage: python clustered_bootstrap.py <subset> [B]
subsets: full, adult (documented age >= 18), adult_known (also drop undocumented age),
         with_statement (drop recordings released without a 12SL statement),
         mgh250, mgh500, emory500, emory250, all500, all250
Run build_arrays.py first (and sampling_rate/ for the sampling-rate subsets).
Outputs, in analyses/clustered/: out/<subset>_patterns.csv, out/<subset>_domains.csv, out/<subset>_boot.npz, out/<subset>_counts.json
"""
import sys, os, json, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed

R = os.environ.get('HEEDB_ROOT', '/data/HEEDB')
V = f'{R}/analyses/clustered'
C = f'{V}/cache'
for _d in ('out', 'logs'):
    os.makedirs(f'{V}/{_d}', exist_ok=True)
MARGIN = 0.01
SEED = 20261218


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def subset_mask(meta, name):
    src = meta.source.values
    age = meta.age_years.values
    known = meta.age_known.values.astype(bool)
    if name == 'full':
        return np.ones(len(meta), bool)
    if name == 'adult':          # exclude documented age < 18 (undocumented kept)
        return ~(known & (age < 18))
    if name == 'adult_known':    # documented age >= 18 only
        return known & ~(age < 18)   # top-coded ages have no value (NaN) but are documented adults
    if name == 'with_statement': # drop recordings released without a 12SL statement
        return ~np.load(f'{C}/no_statement.npy')
    fs = meta.fs.values
    if name == 'mgh250':
        return (src == 'MGH') & (fs == 250)
    if name == 'mgh500':
        return (src == 'MGH') & (fs == 500)
    if name == 'emory500':
        return (src == 'Emory') & (fs == 500)
    if name == 'emory250':
        return (src == 'Emory') & (fs == 250)
    if name == 'all500':
        return fs == 500
    if name == 'all250':
        return fs == 250
    if name == 'mgh':
        return src == 'MGH'
    if name == 'emory':
        return src == 'Emory'
    raise ValueError(name)


def load_meta():
    meta = pd.read_parquet(f'{C}/meta.parquet')
    fsf = f'{C}/fs.npy'
    if os.path.exists(fsf):
        meta['fs'] = np.load(fsf)
    return meta


def auc_groups(gid, pos, G, w):
    """Weighted Mann-Whitney AUROC, ties one half. gid: tie-group index of each record in score order
    (ascending), pos: bool positives, w: record weights."""
    wn = np.where(pos, 0.0, w)
    gn = np.bincount(gid, weights=wn, minlength=G)
    below = np.cumsum(gn) - gn
    gp_ = gid[pos]; wp = w[pos]
    P = wp.sum(); N = gn.sum()
    return float((wp * (below[gp_] + 0.5 * gn[gp_])).sum() / (P * N))


def one_pattern(j, mask_idx, B, wfile):
    Y = np.load(f'{C}/Y.npy', mmap_mode='r')
    y = np.asarray(Y[j])[mask_idx]
    pid = np.asarray(np.load(f'{C}/pid.npy', mmap_mode='r'))[mask_idx]
    res = {'j': j}
    ok = y >= 0
    y = y[ok].astype(bool); pid = pid[ok]
    res['n'] = int(len(y)); res['n_pos'] = int(y.sum())
    if res['n_pos'] < 20 or res['n'] - res['n_pos'] < 20:
        return res
    W = np.load(wfile, mmap_mode='r')  # (B, n_patients) uint8
    for m in ('SL', 'SSL'):
        S = np.load(f'{C}/S_{m}.npy', mmap_mode='r')
        s = np.asarray(S[j])[mask_idx][ok]
        o = np.argsort(s, kind='stable')
        ss = s[o]; ys = y[o]; ps = pid[o]
        gid = np.cumsum(np.r_[True, ss[1:] != ss[:-1]]) - 1
        G = int(gid[-1]) + 1
        res[f'auc_{m}'] = auc_groups(gid, ys, G, np.ones(len(ys)))
        bo = np.empty(B)
        for b in range(B):
            bo[b] = auc_groups(gid, ys, G, np.asarray(W[b])[ps].astype(np.float32))
        res[f'boot_{m}'] = bo
    return res


def main():
    name = sys.argv[1]
    B = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    t0 = time.time()
    meta = load_meta()
    pats = json.load(open(f'{C}/patterns.json'))
    tax = pd.read_csv(f'{R}/outputs/tables/aha_taxonomy_77_patterns.csv')
    dom = dict(zip(tax['Diagnostic pattern'], tax['AHA domain']))
    if not os.path.exists(f'{C}/pid.npy'):
        np.save(f'{C}/pid.npy', meta.pid.values.astype(np.int32))
    mask = subset_mask(meta, name)
    idx = np.flatnonzero(mask)
    npat = int(meta.pid.max()) + 1
    wfile = f'{C}/W_poisson_B{B}.npy'
    if not os.path.exists(wfile):
        rng = np.random.default_rng(SEED)
        W = np.lib.format.open_memmap(wfile, 'w+', np.uint8, (B, npat))
        for b in range(B):
            W[b] = np.minimum(rng.poisson(1.0, npat), 255)
        W.flush(); del W
    counts = dict(subset=name, ecgs=int(mask.sum()), patients=int(len(np.unique(meta.pid.values[mask]))),
                  mgh_ecgs=int((mask & (meta.source.values == 'MGH')).sum()),
                  emory_ecgs=int((mask & (meta.source.values == 'Emory')).sum()),
                  mgh_patients=int(len(np.unique(meta.pid.values[mask & (meta.source.values == 'MGH')]))),
                  emory_patients=int(len(np.unique(meta.pid.values[mask & (meta.source.values == 'Emory')]))), B=B)
    log(f'{name}: {counts}')
    json.dump(counts, open(f'{V}/out/{name}_counts.json', 'w'), indent=1)
    nj = int(os.environ.get('NJOBS', 40))
    res = Parallel(n_jobs=nj, verbose=0)(delayed(one_pattern)(j, idx, B, wfile) for j in range(len(pats)))
    rows, bsl, bssl, keep = [], [], [], []
    for r in res:
        p = pats[r['j']]
        row = dict(pattern=p, domain=dom.get(p, ''), n=r['n'], n_pos=r['n_pos'])
        if 'auc_SL' in r:
            d = r['boot_SL'] - r['boot_SSL']
            row.update(auc_sl=r['auc_SL'], sl_lo=np.percentile(r['boot_SL'], 2.5), sl_hi=np.percentile(r['boot_SL'], 97.5),
                       auc_ssl=r['auc_SSL'], ssl_lo=np.percentile(r['boot_SSL'], 2.5), ssl_hi=np.percentile(r['boot_SSL'], 97.5),
                       diff=r['auc_SL'] - r['auc_SSL'], diff_lo=np.percentile(d, 2.5), diff_hi=np.percentile(d, 97.5),
                       diff_se=d.std(ddof=1))
            row['equivalent'] = (row['diff_lo'] > -MARGIN) and (row['diff_hi'] < MARGIN)
            row['excludes_zero'] = (row['diff_lo'] > 0) or (row['diff_hi'] < 0)
            bsl.append(r['boot_SL']); bssl.append(r['boot_SSL']); keep.append(p)
        rows.append(row)
    pt = pd.DataFrame(rows)
    pt.to_csv(f'{V}/out/{name}_patterns.csv', index=False)
    bsl = np.array(bsl); bssl = np.array(bssl)
    np.savez(f'{V}/out/{name}_boot.npz', patterns=np.array(keep), sl=bsl, ssl=bssl)
    ev = pt[pt.auc_sl.notna()].reset_index(drop=True)
    drows = []
    groups = [(d, ev.index[ev.domain == d].values) for d in ev.domain.unique()] + [('All patterns (mean of domains)', None)]
    domlist = list(ev.domain.unique())
    for dname, ii in groups:
        if ii is None:
            ps_sl = np.mean([ev.auc_sl[ev.domain == d].mean() for d in domlist])
            ps_ssl = np.mean([ev.auc_ssl[ev.domain == d].mean() for d in domlist])
            b_sl = np.mean([bsl[ev.index[ev.domain == d]].mean(0) for d in domlist], 0)
            b_ssl = np.mean([bssl[ev.index[ev.domain == d]].mean(0) for d in domlist], 0)
            npats = len(ev)
        else:
            ps_sl = ev.auc_sl[ii].mean(); ps_ssl = ev.auc_ssl[ii].mean()
            b_sl = bsl[ii].mean(0); b_ssl = bssl[ii].mean(0); npats = len(ii)
        dd = b_sl - b_ssl
        lo, hi = np.percentile(dd, [2.5, 97.5])
        drows.append(dict(domain=dname, patterns=npats, auc_sl=ps_sl, sl_lo=np.percentile(b_sl, 2.5), sl_hi=np.percentile(b_sl, 97.5),
                          auc_ssl=ps_ssl, ssl_lo=np.percentile(b_ssl, 2.5), ssl_hi=np.percentile(b_ssl, 97.5),
                          diff=ps_sl - ps_ssl, diff_lo=lo, diff_hi=hi, diff_se=dd.std(ddof=1),
                          diff_lo_normal=(ps_sl - ps_ssl) - 1.959964 * dd.std(ddof=1), diff_hi_normal=(ps_sl - ps_ssl) + 1.959964 * dd.std(ddof=1),
                          equivalent=bool(lo > -MARGIN and hi < MARGIN)))
    dt = pd.DataFrame(drows)
    dt.to_csv(f'{V}/out/{name}_domains.csv', index=False)
    pd.set_option('display.width', 250)
    print(dt.round(4).to_string())
    e = pt[pt.auc_sl.notna()]
    log(f'{name}: {len(e)} evaluable; equivalent {int(e.equivalent.astype(bool).sum())}; CI excludes 0 {int(e.excludes_zero.astype(bool).sum())}; '
        f'|diff|>0.01 {int((e["diff"].abs() > MARGIN).sum())}; SL>=0.90 {int((e.auc_sl >= 0.9).sum())}; SSL>=0.90 {int((e.auc_ssl >= 0.9).sum())}; '
        f'{(time.time() - t0) / 60:.1f} min')
    open(f'{V}/logs/core_{name}.DONE', 'w').write('ok')


if __name__ == '__main__':
    main()
