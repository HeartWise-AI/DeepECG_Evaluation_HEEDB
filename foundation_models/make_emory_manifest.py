#!/usr/bin/env python3
"""Regenerate the Emory manifest (emory_manifest_local_n998843.parquet) with local npy paths.

The shipped Emory manifest is container-relative: its npy_path column points at
/volume/Harvard-Emory-ECG-preprocessed/ecg_npy/, which does not exist on this
box. run_fm_inference.py uses --path-col verbatim (no prefix rewrite), and
--npy-dir is unusable here because Emory and MGH share one npy store, so the
glob would pull in all ~10.2M MGH records. Hence this repointed copy.

Nothing else about the table changes -- same rows, same order, same columns.

    python3 make_emory_manifest.py [--check-existence]
"""
from __future__ import annotations

import argparse
import os
import random

import pandas as pd

ROOT = os.environ.get("HEEDB_ROOT", "/data/HEEDB")
SRC = f'{ROOT}/preprocessed/harvard_emory_ecg_data_full_2026_02_17_171724_n_998844.parquet'
OLD_PREFIX = '/volume/Harvard-Emory-ECG-preprocessed/ecg_npy/'
NEW_PREFIX = f'{ROOT}/preprocessed/ecg_npy/'
HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--check-existence', type=int, default=0,
                    help='stat this many randomly sampled npy and report the miss rate')
    args = ap.parse_args()

    df = pd.read_parquet(SRC)
    print(f'read {len(df):,} rows from {os.path.basename(SRC)}')

    # A handful of rows store an extraction ERROR STRING in npy_path rather than
    # a path (as of 2026-02-17 exactly one: 'File too short'). They carry
    # extracted=False, so unlike the MGH manifest that flag is trustworthy here.
    # Drop them -- passing them through would only produce NaN rows downstream.
    npy = df['npy_path'].astype(str)
    off_prefix = ~npy.str.startswith(OLD_PREFIX)
    if off_prefix.any():
        dropped = df.loc[off_prefix, ['basename', 'npy_path', 'extracted']]
        print(f'dropping {len(dropped)} row(s) whose npy_path is not a path:')
        for _, r in dropped.iterrows():
            print(f"  {r['basename']}  npy_path={r['npy_path']!r}  extracted={r['extracted']}")
        if bool(dropped['extracted'].any()):
            raise SystemExit(
                'a dropped row has extracted=True -- that contradicts the assumption '
                'above, inspect the manifest before trusting this script'
            )
        df = df.loc[~off_prefix].reset_index(drop=True)

    df['npy_path'] = df['npy_path'].astype(str).str.replace(OLD_PREFIX, NEW_PREFIX, regex=False)

    dups = int(df['basename'].duplicated().sum())
    if dups:
        print(f'WARNING: {dups} duplicated basenames -- these collide on the GT join key')

    out = os.path.join(HERE, f'emory_manifest_local_n{len(df)}.parquet')
    df.to_parquet(out, index=False)
    print(f'wrote {out}')

    if args.check_existence:
        random.seed(0)
        n = min(args.check_existence, len(df))
        sample = random.sample(df['npy_path'].tolist(), n)
        miss = sum(1 for p in sample if not os.path.exists(p))
        print(f'sampled {n:,} npy, missing {miss:,} ({100 * miss / n:.2f}%)')


if __name__ == '__main__':
    main()
