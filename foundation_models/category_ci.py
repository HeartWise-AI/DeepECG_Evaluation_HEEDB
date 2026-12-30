"""Category-level 95% CIs for the four-model comparison (overall and by diagnostic category), which compare_models.py does not keep.
Reruns compare_models.main() unchanged (same seeds, same 100 subsamples of 80%), with outputs redirected to
outputs/fm/comparison_ci_rerun/ and every bootstrap replicate saved (boots/seed_XXXX.pkl). The per-label and all-14
CIs of the rerun must equal the original JSON (checked by category_ci_summarize.py).
usage: python3 category_ci.py   (about 1-3 h; run detached)"""
import os, sys, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_models as cm
OUT = cm.FM + '/comparison_ci_rerun'
BOOTS = OUT + '/boots'
os.makedirs(BOOTS, exist_ok=True)
cm.OUT = OUT
cm.N_JOBS = int(os.environ.get('N_JOBS', 40))
_orig = cm._boot


def _boot_saved(GT, PA, n, n_sub, seed):
    r = _orig(GT, PA, n, n_sub, seed)
    with open(f'{BOOTS}/seed_{seed:04d}.pkl', 'wb') as f:
        pickle.dump(r, f)
    return r


cm._boot = _boot_saved
if __name__ == '__main__':
    cm.main()
