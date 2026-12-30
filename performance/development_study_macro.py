"""Development-study domain AUROCs on the same footing as HEEDB: the unweighted mean of per-pattern AUROCs, taken from
the development study's Supplementary Tables 11 (MHI), 16 (EPD) and 24 (EHC), over exactly the patterns that enter the
HEEDB macro-average for that model and domain. The domain rows of those tables are label-group AUROCs (an ECG is positive
when any member pattern is), which is a different quantity; they are kept in the output for reference.
Needs outputs/tables/per_pattern_metrics.csv (pooled_metrics.py).
Output: outputs/tables/development_study_domain_macro_auroc.csv and analyses/development_study_macro_vs_group.csv"""
import os
import openpyxl, pandas as pd
R = os.environ.get('HEEDB_ROOT', '/data/HEEDB') + '/'
os.makedirs(R + 'analyses', exist_ok=True)
SL, SSL = 'DeepECG-SL', 'DeepECG-SSL'
GROUPS = {'RHYTHM': 'Rhythm disorders', 'CONDUCTION': 'Conduction disorders', 'CHAMBER ENLARGEMENT': 'Chamber enlargement',
          'PERICARDITIS': 'Pericarditis', 'INFARCT, ISCHEMIA': 'Infarction/ischemia', 'OTHER': 'Other diagnoses'}
f = lambda v: float(str(v).split()[0])
s2 = pd.read_csv(R + 'outputs/tables/per_pattern_metrics.csv')
wb = openpyxl.load_workbook(R + 'Inputs/ref9_supplementary_tables.xlsx', read_only=True)
rows, cmp_ = [], []
for sheet, coh in (('Table 11', 'MHI'), ('Table 16', 'EPD'), ('Table 24', 'EHC')):
    pat, grp = {}, {}
    for r in wb[sheet].iter_rows(values_only=True):
        if not r or r[0] is None or not isinstance(r[1], (int, float)):
            continue
        n = str(r[0]).strip()
        if n in GROUPS:
            grp[GROUPS[n]] = (f(r[2]), f(r[3]))
        elif n != 'OVERALL':
            v = (f(r[2]), f(r[3]))
            assert pat.get(n, v) == v, (coh, n)   # the duplicated ST depression row carries the same values
            pat[n] = v
    pat.setdefault('Acute pericarditis', grp['Pericarditis'])  # single-pattern domain: listed only as its group row
    rec = {}
    for i, m in enumerate((SL, SSL)):
        sub = s2[(s2.Model == m) & s2.AUROC.notna()]
        for dom, g in sub.groupby('AHA domain'):
            names = list(g['Pattern'])
            miss = [x for x in names if x not in pat]
            assert not miss, (coh, m, dom, miss)
            vals = [pat[x][i] for x in names]
            rec.setdefault(dom, {})[m] = sum(vals) / len(vals)
            rec[dom]['n_' + m] = len(vals)
            rec[dom]['group_' + m] = grp[dom][i]
            cmp_.append(dict(cohort=coh, domain=dom, model=m, n_patterns=len(vals), dev_group=grp[dom][i],
                             dev_macro=sum(vals) / len(vals), heedb_macro=g.AUROC.mean()))
    for dom, d in rec.items():
        rows.append(dict(cohort=coh, domain=dom, **{SL: round(d[SL], 4), SSL: round(d[SSL], 4)},
                         source='Development study Suppl. Table %s, mean of per-pattern AUROCs' % sheet.split()[1],
                         n_patterns_SL=d['n_' + SL], n_patterns_SSL=d['n_' + SSL],
                         group_SL=d['group_' + SL], group_SSL=d['group_' + SSL]))
out = pd.DataFrame(rows)
out.to_csv(R + 'outputs/tables/development_study_domain_macro_auroc.csv', index=False)
c = pd.DataFrame(cmp_)
c['gap_macro'] = c.dev_macro - c.heedb_macro
c['gap_group'] = c.dev_group - c.heedb_macro
c.to_csv(R + 'analyses/development_study_macro_vs_group.csv', index=False)
pd.set_option('display.width', 200)
print(c.round(3).to_string())
for coh, g in c.groupby('cohort', sort=False):
    print(coh, 'gap (development - HEEDB) macro %.3f to %.3f; group %.3f to %.3f' % (g.gap_macro.min(), g.gap_macro.max(),
                                                                               g.gap_group.min(), g.gap_group.max()))
