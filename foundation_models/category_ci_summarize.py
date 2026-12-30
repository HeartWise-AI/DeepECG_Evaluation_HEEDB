"""Turn the saved replicates of category_ci.py into 95% CIs.
Checks first that the rerun reproduces the original per-label and all-14 percentile CIs
(outputs/fm/comparison/model_comparison_pooled.json), then writes, for every model and for each diagnosis, category
and the all-14 macro: point estimate, raw 2.5/97.5 percentiles over the 100 subsamples of 80%, and the reported CI with
half-widths doubled (an 80% subsample without replacement has about a quarter of the full-sample variance; same rule as
performance/domain_ci_rescaled.py). Output: outputs/fm/comparison_ci_rerun/category_ci.csv"""
import glob, json, os, pickle, sys
import numpy as np, pandas as pd
R = os.environ.get('HEEDB_ROOT', '/data/HEEDB') + '/'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deepecg_labels import CATEGORIES_14
orig = json.load(open(R + 'outputs/fm/comparison/model_comparison_pooled.json'))
boots = [pickle.load(open(f, 'rb')) for f in sorted(glob.glob(R + 'outputs/fm/comparison_ci_rerun/boots/seed_*.pkl'))]
boots = [b for b in boots if b is not None]
assert len(boots) == 100, len(boots)
labels, models = orig['labels'], orig['models']
rows, worst = [], 0.0
for m in models:
    groups = {('label', l): [l] for l in labels}
    groups.update({('category', c): ls for c, ls in CATEGORIES_14.items()})
    groups[('all', 'All 14')] = labels
    for (kind, name), ls in groups.items():
        est = float(np.mean([orig['per_label'][m][l]['auc'] for l in ls]))
        bs = np.array([np.nanmean([b[m][l][0] for l in ls]) for b in boots])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        if kind == 'label':
            o = orig['per_label'][m][name]; worst = max(worst, abs(lo - o['auc_ci_lower']), abs(hi - o['auc_ci_upper']))
        if kind == 'all':
            o = orig['macro'][m]; worst = max(worst, abs(lo - o['macro_auc_ci_lower']), abs(hi - o['macro_auc_ci_upper']))
            assert abs(est - o['macro_auc']) < 1e-9
        if kind == 'category':
            assert abs(est - orig['macro_by_category'][name][m]) < 1e-9
        rows.append(dict(model=m, kind=kind, name=name, auroc=est, lo_80pct=lo, hi_80pct=hi,
                         ci_lower=est - 2 * (est - lo), ci_upper=est + 2 * (hi - est)))
print('max |rerun - original| percentile CI bound: %.2e' % worst)
assert worst < 1e-9, 'rerun does not reproduce the original CIs'
out = pd.DataFrame(rows)
out.to_csv(R + 'outputs/fm/comparison_ci_rerun/category_ci.csv', index=False)
print(out[out.kind != 'label'].round(4).to_string())
