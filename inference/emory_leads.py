"""Emory limb-lead correction.

In the HEEDB Emory (I0006) files, leads aVL and aVF are stored as -III/2 and III/2 instead of their standard
definitions. Both are recomputed from leads I and II before any model or signal analysis:
    aVL = I - II/2        aVF = II - I/2
MGH files follow the standard definitions and are left unchanged. Emory files are recognized by their MUSE_ basename.
Lead order: I, II, III, aVR, aVL, aVF, V1-V6; arrays are (samples, 12)."""
from pathlib import Path

import numpy as np


def fix_limb_leads(x):
    """Return a float64 copy of a (samples, 12) or (samples, 12, 1) array with aVL and aVF recomputed from I and II."""
    x = np.array(x, dtype=np.float64)
    x[:, 4] = x[:, 0] - x[:, 1] / 2
    x[:, 5] = x[:, 1] - x[:, 0] / 2
    return x


def load(path):
    """np.load with the correction applied to Emory recordings only."""
    x = np.load(path)
    return fix_limb_leads(x) if Path(path).name.startswith('MUSE_') else x
