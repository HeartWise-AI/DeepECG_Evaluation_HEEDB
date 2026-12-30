"""Threshold-based metrics at the PUBLISHED operating points.
Decision thresholds are the per-pattern thresholds printed in Supplementary Table 11 of the
development study (Nolin-Lapalme et al., supplementary workbook saved as Inputs/ref9_supplementary_tables.xlsx, sheet 'Table 11', columns
THRESHOLDS DeepECG-SL / DeepECG-SSL), derived at the Montreal Heart Institute. They are applied
unchanged to the HEEDB probabilities. Labels as everywhere else (MGH *_bert_gt, Emory
*_bert_model >= BERT threshold). Domains: single assignment of outputs/tables/aha_taxonomy_77_patterns.csv.
Outputs: fixed_threshold_per_pattern.csv, fixed_threshold_by_domain.csv"""
import os
import ast, json, time, numpy as np, pandas as pd, pyarrow.parquet as pq, openpyxl
ROOT = os.environ.get("HEEDB_ROOT", "/data/HEEDB"); CACHE = ROOT + '/demographics_analysis/cache'; OUT = ROOT + '/analyses/'
for node in ast.parse(open(ROOT + '/Inputs/constants.py').read()).body:
    if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == 'BERT_THRESHOLDS' for t in node.targets): BERT = ast.literal_eval(node.value)
ws = openpyxl.load_workbook(ROOT + '/Inputs/ref9_supplementary_tables.xlsx', read_only=True)['Table 11']
rows = list(ws.iter_rows(values_only=True)); hdr = rows[4]; assert hdr[22] == 'DeepECG-SL' and hdr[23] == 'DeepECG-SSL' and rows[1][22] == 'THRESHOLDS'
THR = {}
for r in rows[5:]:
    if r[0] is None or r[22] is None: continue
    THR.setdefault(str(r[0]).strip(), (float(r[22]), float(r[23])))
THR['Acute pericarditis'] = THR['PERICARDITIS']      # single-pattern domain: its row is the pattern's row (count 2,463)
tax = pd.read_csv(ROOT + '/outputs/tables/aha_taxonomy_77_patterns.csv'); domain = dict(zip(tax['Diagnostic pattern'], tax['AHA domain']))
pf0 = pq.ParquetFile(f'{CACHE}/probs_MGH_DeepECG-SL.parquet')
pats = sorted(n[:-10] for n in pf0.schema_arrow.names if n.endswith('_sig_model'))
miss = [p for p in pats if p not in THR]; print('patterns', len(pats), 'without a published threshold:', miss, flush=True)
recs = []; t0 = time.time()
for mi, model in enumerate(['DeepECG-SL', 'DeepECG-SSL']):
    for site in ['MGH', 'Emory']:
        pf = pq.ParquetFile(f'{CACHE}/probs_{site}_{model}.parquet'); names = set(pf.schema_arrow.names)
        for k in range(0, len(pats), 11):
            sub = [p for p in pats[k:k + 11] if p in THR]
            gtc = [f'{p}_bert_gt' if f'{p}_bert_gt' in names else f'{p}_bert_model' for p in sub]
            tb = pf.read(columns=[f'{p}_sig_model' for p in sub] + gtc)
            for p, g in zip(sub, gtc):
                s = tb.column(f'{p}_sig_model').to_numpy(zero_copy_only=False); raw = tb.column(g).to_numpy(zero_copy_only=False)
                ok = ~np.isnan(raw) & ~np.isnan(s)
                y = (raw >= (0.5 if g.endswith('_bert_gt') else BERT[p]['threshold']))[ok]; pr = (s >= THR[p][mi])[ok]
                recs.append(dict(model=model, site=site, pattern=p, domain=domain.get(p, ''), threshold=THR[p][mi], n=int(ok.sum()),
                                 tp=int((pr & y).sum()), fp=int((pr & ~y).sum()), tn=int((~pr & ~y).sum()), fn=int((~pr & y).sum())))
            print(model, site, k, round(time.time() - t0), 's', flush=True)
d = pd.DataFrame(recs)
pool = d.groupby(['model', 'pattern', 'domain', 'threshold'], as_index=False)[['n', 'tp', 'fp', 'tn', 'fn']].sum(); pool['site'] = 'Pooled'
d = pd.concat([d, pool], ignore_index=True)
def rates(x):
    x['sensitivity'] = x.tp / (x.tp + x.fn); x['specificity'] = x.tn / (x.tn + x.fp); x['ppv'] = x.tp / (x.tp + x.fp); x['npv'] = x.tn / (x.tn + x.fn)
    return x
d = rates(d); d['fp_per_1000_ecg'] = 1000 * d.fp / d.n; d['evaluable'] = (d.tp + d.fn) > 0
d.to_csv(OUT + 'fixed_threshold_per_pattern.csv', index=False)
e = d[d.evaluable]; out = []
for (model, site, dom), g in list(e.groupby(['model', 'site', 'domain'])) + [((m, s, 'All patterns'), g) for (m, s), g in e.groupby(['model', 'site'])]:
    tp, fp, tn, fn = (g[c].sum() for c in ('tp', 'fp', 'tn', 'fn'))
    out.append(dict(model=model, site=site, domain=dom, n_patterns=len(g), micro_sens=tp / (tp + fn), micro_spec=tn / (tn + fp), micro_ppv=tp / (tp + fp),
                    micro_npv=tn / (tn + fn), macro_sens=g.sensitivity.mean(), macro_spec=g.specificity.mean(), macro_ppv=g.ppv.mean(), macro_npv=g.npv.mean(),
                    median_ppv=g.ppv.median(), fp_per_1000_ecg_mean_per_pattern=g.fp_per_1000_ecg.mean(),
                    fp_flags_per_ecg=g.fp_per_1000_ecg.sum() / 1000, tp_flags_per_ecg=(1000 * g.tp / g.n).sum() / 1000))
o = pd.DataFrame(out); o.to_csv(OUT + 'fixed_threshold_by_domain.csv', index=False)
print(o[o.site == 'Pooled'].round(3).to_string()); print('done', round(time.time() - t0), 's')
