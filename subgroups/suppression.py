"""Suppression by stratum/site/model, patterns lost per level, and a common-pattern-set
version of the subgroup AUROCs (mean of domain macro-AUROCs over patterns evaluable in every non-missing level
of the stratum at that site and model)."""
import os
import pandas as pd, numpy as np
R=os.environ.get('HEEDB_ROOT', '/data/HEEDB'); O=R+'/analyses/clustered/out/'; os.makedirs(O,exist_ok=True)
f=pd.read_parquet(R+'/demographics_analysis/cache/fairness_cells.parquet')
tax=pd.read_csv(R+'/outputs/tables/aha_taxonomy_77_patterns.csv'); dom=dict(zip(tax['Diagnostic pattern'],tax['AHA domain']))
f['domain']=f.diagnosis.map(dom); assert f.domain.notna().all()
s=f.groupby(['stratum','site','model']).agg(cells=('suppressed','size'),suppressed=('suppressed','sum')).reset_index()
s['pct']=100*s.suppressed/s.cells; s.to_csv(O+'suppression_by_stratum.csv',index=False); print(s.round(1).to_string())
print('total',len(f),f.suppressed.sum())
lost=(f[f.suppressed].groupby(['site','model','stratum','level']).diagnosis.apply(lambda x:'; '.join(sorted(x))).reset_index(name='patterns_suppressed'))
lost['n_suppressed']=lost.patterns_suppressed.str.count(';')+1; lost.to_csv(O+'suppression_patterns_by_level.csv',index=False)
top=f[f.suppressed].diagnosis.value_counts().head(10); print(top)
top.to_csv(O+'suppression_top_patterns.csv')
def macro(g):
    d=g.groupby('domain').auc.mean(); return d.mean(), len(d), len(g)
rows=[]
for (site,model,stratum),g in f.groupby(['site','model','stratum']):
    ok=g[~g.suppressed & g.auc.notna()]
    lv=[l for l in g.level.unique()]
    nonmiss=[l for l in lv if l!='Missing']
    # levels with any evaluable pattern
    sets={l:set(ok[ok.level==l].diagnosis) for l in nonmiss}
    sets={l:v for l,v in sets.items() if len(v)>0}
    common=set.intersection(*sets.values()) if sets else set()
    for l in lv:
        a=ok[ok.level==l]
        if len(a)==0: continue
        m_all,nd_all,np_all=macro(a)
        c=a[a.diagnosis.isin(common)]
        m_c,nd_c,np_c=macro(c) if len(c) else (np.nan,0,0)
        rows.append(dict(site=site,model=model,stratum=stratum,level=l,macro_all=m_all,domains_all=nd_all,patterns_all=np_all,
                         macro_common=m_c,domains_common=nd_c,patterns_common=np_c,n_common_set=len(common)))
d=pd.DataFrame(rows); d.to_csv(O+'subgroup_common_pattern_set.csv',index=False)
print(d[d.stratum!='cal_bin'].round(3).to_string())
