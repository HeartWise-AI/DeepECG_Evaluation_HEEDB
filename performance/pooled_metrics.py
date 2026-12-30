"""Pooled (MGH + Emory) per-pattern and domain metrics for DeepECG-SL and DeepECG-SSL, read from the parquet cache
(cohort/convert_probs.py, then inference/assemble_emory_scores.py for the corrected Emory scores).
AUROC, AUPRC, Youden-threshold metrics, calibration error, and AUROC by 5-year acquisition bin. CIs are percentiles over
100 subsamples of 80% (RandomState(42 + i)); each pattern is sorted once and subsamples are read off cumulative sums.
Outputs: Inputs/{efficientnetv2,wcr}_77_classes_heedb_pooled.json, *_threshold_metrics.json,
metrics_77_by_calendar_5y_bin_pooled_*.json, and outputs/tables/per_pattern_metrics.csv
usage: python pooled_metrics.py [--no-boot] [--procs N] [--only PATTERN ...]"""
import argparse, ast, json, multiprocessing as mp, os, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score
ap_ = argparse.ArgumentParser(); ap_.add_argument('--root', default=os.environ.get('HEEDB_ROOT', '/data/HEEDB')); ap_.add_argument('--out'); ap_.add_argument('--no-boot', action='store_true')
ap_.add_argument('--procs', type=int, default=16); ap_.add_argument('--only', nargs='*'); a = ap_.parse_args(); a.out = a.out or f'{a.root}/Inputs'
C = f'{a.root}/demographics_analysis/cache'; os.makedirs(a.out, exist_ok=True)
K = {}
for node in ast.parse(open(f'{a.root}/Inputs/constants.py').read()).body:
    if isinstance(node, ast.Assign) and node.targets[0].id in ('ECG_PATTERNS', 'ECG_CATEGORIES', 'BERT_THRESHOLDS'):
        K[node.targets[0].id] = ast.literal_eval(node.value)
PAT, CATS, BT = list(K['ECG_PATTERNS']), K['ECG_CATEGORIES'], K['BERT_THRESHOLDS']
STEM = {'DeepECG-SL': 'efficientnetv2_77_classes', 'DeepECG-SSL': 'wcr_77_classes'}
B, FRAC, SEED, NBIN = 100, 0.8, 42, 10
MASKS = BINS = None


def col(site, model, c):
    return pq.ParquetFile(f'{C}/probs_{site}_{model}.parquet').read(columns=[c]).column(0).combine_chunks().to_numpy(zero_copy_only=False).astype(np.float32)


def load(model, p):
    y = np.concatenate([np.nan_to_num(col('MGH', model, f'{p}_bert_gt')).astype(np.int8),
                        (col('Emory', model, f'{p}_bert_model') >= np.float32(BT[p]['threshold'])).astype(np.int8)])
    return y, np.concatenate([col('MGH', model, f'{p}_sig_model'), col('Emory', model, f'{p}_sig_model')])


def from_cums(tp, n, thr):
    """tp, n: cumulative positives and records at the end of each tie group, scores descending."""
    P, N = float(tp[-1]), float(n[-1]); fp = n - tp
    if P == 0 or P == N:
        return None
    tpr, fpr = tp / P, fp / (N - P)
    auc = float(np.trapz(np.r_[0, tpr], np.r_[0, fpr]))
    prec = np.divide(tp, n, out=np.zeros(len(n)), where=n > 0)
    ap = float(np.sum(np.diff(np.r_[0, tpr]) * prec))
    j = tpr - fpr; k = int(np.argmax(j)); T = tp[k]; F = fp[k]
    return {'auc': auc, 'auprc': ap, 'threshold': float(thr[k]), 'f1': float(2 * T / (2 * T + F + P - T)),
            'prevalence_gt %': P / N * 100, 'prevalence_pred %': float(n[k]) / N * 100}


def work(args):
    model, p = args; t = time.time()
    y, s = load(model, p); assert not np.isnan(s).any(), p
    if y.sum() == 0:
        return model, p, None, None, None, None
    o = np.argsort(-s, kind='stable'); ss = s[o]; yo = y[o]
    ends = np.r_[np.flatnonzero(ss[1:] != ss[:-1]), len(ss) - 1]; thr = ss[ends]
    full = from_cums(np.cumsum(yo, dtype=np.int64)[ends], ends + 1, thr)
    fpr, tpr, th = roc_curve(y, s); full['threshold'] = float(th[np.argmax(tpr - fpr)])   # ROC threshold with collinear points dropped
    pr = s >= full['threshold']; tp = int((pr & (y == 1)).sum())
    full['f1'] = 2 * tp / (int(pr.sum()) + int(y.sum())); full['prevalence_pred %'] = float(pr.mean() * 100)
    reps = []
    if MASKS is not None:
        for r in range(B):
            m = MASKS[r][o]
            reps.append(from_cums(np.cumsum(yo * m, dtype=np.int64)[ends], np.cumsum(m, dtype=np.int64)[ends], thr))
    # threshold metrics and calibration error
    pb = s >= np.float32(full['threshold']); g = y == 1
    TP, FP, TN, FN = (int(x) for x in ((pb & g).sum(), (pb & ~g).sum(), (~pb & ~g).sum(), (~pb & g).sum()))
    b = np.clip((s * NBIN).astype(int), 0, NBIN - 1); cnt = np.bincount(b, minlength=NBIN)
    ps, gs = np.bincount(b, weights=s, minlength=NBIN), np.bincount(b, weights=y, minlength=NBIN); nz = cnt > 0
    ece = float((cnt[nz] / cnt.sum() * np.abs(gs[nz] / cnt[nz] - ps[nz] / cnt[nz])).sum())
    q = lambda u, v: u / v if v else float('nan')
    tm = dict(sensitivity=q(TP, TP + FN), specificity=q(TN, TN + FP), ppv=q(TP, TP + FP), npv=q(TN, TN + FN), tp=TP, fp=FP, tn=TN, fn=FN,
              threshold=full['threshold'], ece=ece)
    cal = {}
    for k, name in enumerate(BINS[1]):
        i = BINS[0] == k; yy, sc = y[i], s[i]; P = int(yy.sum())
        if P == 0:
            continue
        e = {'auc': float('nan'), 'auprc': float(average_precision_score(yy, sc)), 'prevalence_gt %': P / len(yy) * 100}
        if P < len(yy):
            e['auc'] = float(roc_auc_score(yy, sc))
        cal[name] = e
    print(f'{model} {p[:40]:40s} {full["auc"]:.4f} [{time.time() - t:.0f}s]', flush=True)
    return model, p, full, reps, tm, cal


def main():
    global MASKS, BINS
    ids = pd.concat([pq.read_table(f'{C}/probs_{s}_DeepECG-SL.parquet', columns=['basename']).to_pandas().assign(source=s) for s in ('MGH', 'Emory')], ignore_index=True)
    coh = pq.read_table(f'{C}/cohort.parquet', columns=['source', 'basename', 'cal_bin']).to_pandas()
    coh['source'] = coh.source.astype(str); m = ids.merge(coh, on=['source', 'basename'], how='left', validate='1:1')
    cb = m.cal_bin.astype(object).where(m.cal_bin.notna(), None); names = sorted({str(x) for x in cb.dropna().unique()})
    code = pd.Categorical(cb.map(lambda v: None if v is None else str(v)), categories=names).codes.astype(np.int8)
    BINS = (code, names); n = len(ids); totals = {names[k]: int((code == k).sum()) for k in range(len(names))}; print(n, totals, flush=True)
    if not a.no_boot:
        MASKS = np.zeros((B, n), bool)
        for r in range(B):
            MASKS[r, np.random.RandomState(SEED + r).choice(n, size=int(n * FRAC), replace=False)] = True
        print('masks', flush=True)
    pats = a.only or PAT; res = {}
    with mp.get_context('fork').Pool(a.procs) as pool:
        for r in pool.imap_unordered(work, [(m_, p) for m_ in STEM for p in pats], chunksize=1):
            res[r[0], r[1]] = r[2:]
    ci = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
    table = []
    for model, stem in STEM.items():
        J, TM, CB = {}, {'per_pattern': {}, 'per_domain': {}}, {b: {'__meta__': {'n_total': totals[b]}, 'metrics': {}} for b in BINS[1]}
        for cat, ps in CATS.items():
            use = [p for p in ps if (model, p) in res and res[model, p][0]]
            if not use:
                continue
            for p in use:
                full, reps, tm, cal = res[model, p]; e = dict(full)
                for k in full:
                    if reps:
                        e[k + '_ci_lower'], e[k + '_ci_upper'] = ci([r[k] for r in reps if r])
                table.append({'Model': model, 'Pattern': p, 'AUROC': full['auc'], 'AUPRC': full['auprc'], 'Prevalence (%)': full['prevalence_gt %']})
                J[p] = e; TM['per_pattern'][p] = tm
                for b, v in cal.items():
                    CB[b]['metrics'][p] = v
            d = {}
            for k, f in (('macro_auc', 'auc'), ('macro_auprc', 'auprc'), ('macro_f1', 'f1')):
                d[k] = float(np.mean([res[model, p][0][f] for p in use]))
                if res[model, use[0]][1]:
                    d[k + '_ci_lower'], d[k + '_ci_upper'] = ci(np.mean([[r[f] for r in res[model, p][1]] for p in use], axis=0))
            J[cat] = d
            t = [res[model, p][2] for p in use]; cells = {k: sum(x[k] for x in t) for k in ('tp', 'fp', 'tn', 'fn')}
            TM['per_domain'][cat] = {**{'macro_' + k: float(np.nanmean([x[k] for x in t])) for k in ('sensitivity', 'specificity', 'ppv', 'npv')},
                'micro_sensitivity': cells['tp'] / (cells['tp'] + cells['fn']), 'micro_specificity': cells['tn'] / (cells['tn'] + cells['fp']),
                'micro_ppv': cells['tp'] / (cells['tp'] + cells['fp']), 'micro_npv': cells['tn'] / (cells['tn'] + cells['fn']),
                'ece': float(np.mean([x['ece'] for x in t])), 'n_patterns': len(use)}
            for b in CB:
                v = [CB[b]['metrics'][p]['auc'] for p in use if p in CB[b]['metrics']]
                CB[b]['metrics'][cat] = {'macro_auc': float(np.mean(v)) if v else float('nan')}
        json.dump(J, open(f'{a.out}/{stem}_heedb_pooled.json', 'w'), indent=2)
        json.dump(TM, open(f'{a.out}/{stem}_threshold_metrics.json', 'w'), indent=2)
        json.dump(CB, open(f'{a.out}/metrics_77_by_calendar_5y_bin_pooled_{stem}.json', 'w'), indent=2)
    # one row per model and pattern, with the single domain assignment of reference/aha_taxonomy_77_patterns.csv
    tax = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'reference', 'aha_taxonomy_77_patterns.csv'))
    t = pd.DataFrame(table).drop_duplicates(['Model', 'Pattern']); t.insert(1, 'AHA domain', t.Pattern.map(dict(zip(tax['Diagnostic pattern'], tax['AHA domain']))))
    assert t['AHA domain'].notna().all(); os.makedirs(f'{a.root}/outputs/tables', exist_ok=True)
    t.to_csv(f'{a.root}/outputs/tables/per_pattern_metrics.csv', index=False)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
