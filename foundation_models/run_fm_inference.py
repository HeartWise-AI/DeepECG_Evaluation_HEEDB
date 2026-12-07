#!/usr/bin/env python3
"""Run ECG-FM and/or ECGFounder over a HEEDB cohort and store native outputs.

Three modes:

  selftest    Load the model, run a handful of records, print output statistics.
              Costs seconds. Run this first in any new container.

  calibrate   Identify which output column is which label, empirically, by
              scoring every native output column against HEEDB ground truth on a
              small random subset. Needed because neither checkpoint stores label
              names (see fm_common.ECGFM_LABELS). Writes both a report and a
              proposed mapping, plus the list of record ids it consumed so the
              final evaluation can exclude them.

  infer       The real run. Writes sharded parquet of native model outputs keyed
              by `file_name`, resumable, with a provenance sidecar.

Outputs are NATIVE model columns (17 for ECG-FM, 150 for ECGFounder), not
DeepECG labels -- mapping is a separate cheap step, so a revised mapping never
costs another GPU-day. See fm_common's module docstring.

Examples
--------
  python run_fm_inference.py selftest  --model ecg-fm --npy-dir /app/data/ecg_npy
  python run_fm_inference.py calibrate --model ecg-founder --npy-dir /app/data/ecg_npy \
      --gt-csv /app/outputs/wcr_77_classes_20260327_ecg_machine_diagnosis_probabilities.csv
  python run_fm_inference.py infer     --model ecg-fm --npy-dir /app/data/ecg_npy \
      --out-dir /app/outputs/fm/emory --cohort emory
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import signal
import sys
import time
from typing import List, Optional

import numpy as np
import pandas as pd
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import fm_common as C  # noqa: E402
from deepecg_labels import DEEPECG_14, DEEPECG_47  # noqa: E402

_STOP = False


def _handle_signal(signum, frame):  # noqa: ARG001
    global _STOP
    _STOP = True
    print(f'\n[signal {signum}] finishing current shard, then stopping cleanly.', flush=True)


signal.signal(signal.SIGINT, _handle_signal)
signal.signal(signal.SIGTERM, _handle_signal)


# --------------------------------------------------------------------------
# Record discovery
# --------------------------------------------------------------------------

def resolve_records(args) -> List[C.Record]:
    """Build the (record_id, path) work list from a directory or a manifest.

    record_id is the DeepECG join key: the npy basename with `.base64`
    substituted for `.npy`, matching `file_name` in the DeepECG probability CSVs
    (Emory `MUSE_*.base64`, MGH `de_*.base64`).
    """
    if args.manifest:
        df = pd.read_csv(args.manifest) if args.manifest.endswith('.csv') \
            else pd.read_parquet(args.manifest)
        if args.path_col not in df.columns:
            raise SystemExit(
                f'--path-col {args.path_col!r} not in manifest. Columns: {list(df.columns)[:20]}'
            )
        paths = df[args.path_col].astype(str).tolist()
        if args.id_col and args.id_col in df.columns:
            ids = df[args.id_col].astype(str).tolist()
        else:
            ids = [os.path.basename(p) for p in paths]
    else:
        paths = sorted(glob.glob(os.path.join(args.npy_dir, '*.npy')))
        ids = [os.path.basename(p) for p in paths]

    def to_join_key(name: str) -> str:
        if name.endswith('.npy'):
            name = name[: -len('.npy')]
        if args.id_suffix and not name.endswith(args.id_suffix):
            name += args.id_suffix
        return name

    records = [C.Record(record_id=to_join_key(i), path=p) for i, p in zip(ids, paths)]

    if args.limit:
        records = records[: args.limit]
    if not records:
        raise SystemExit('no records found -- check --npy-dir / --manifest')
    return records


# --------------------------------------------------------------------------
# Core inference over a list of records
# --------------------------------------------------------------------------

def run_records(
    model_name: str,
    model: torch.nn.Module,
    records: List[C.Record],
    args,
    device: str,
) -> tuple[np.ndarray, List[str]]:
    """Return (n_records, n_outputs) sigmoid probabilities and per-record errors."""
    payload_dtype = torch.float16 if args.fp16 else torch.float32
    loader = C.make_loader(
        records,
        model_name,
        args.input_sample_rate,
        args.batch_size,
        args.num_workers,
        payload_dtype=payload_dtype,
        prefetch_factor=args.prefetch_factor,
    )
    n_out = C.MODEL_SPECS[model_name]['n_outputs']
    probs = np.full((len(records), n_out), np.nan, dtype=np.float32)
    errors: List[str] = [''] * len(records)

    amp_dtype = torch.float16 if args.fp16 else None
    done = 0
    for stacked, counts, idxs, errs in loader:
        for j, e in zip(idxs, errs):
            if e:
                errors[j] = e

        if stacked.shape[0] > 0:
            stacked = stacked.to(device, non_blocking=True).float()
            with torch.inference_mode():
                if amp_dtype is not None:
                    with torch.autocast(device_type='cuda', dtype=amp_dtype):
                        logits = C.forward_logits(model_name, model, stacked)
                else:
                    logits = C.forward_logits(model_name, model, stacked)
                batch_probs = torch.sigmoid(logits.float()).cpu().numpy()
            agg = C.aggregate_segments(batch_probs, counts, model_name)
        else:
            agg = np.full((len(counts), n_out), np.nan, dtype=np.float32)

        for row, j in zip(agg, idxs):
            probs[j] = row

        done += len(idxs)
        if args.progress_every and done % args.progress_every < len(idxs):
            print(f'    {done}/{len(records)} records', flush=True)

    return probs, errors


# --------------------------------------------------------------------------
# Mode: selftest
# --------------------------------------------------------------------------

def mode_selftest(args) -> None:
    device = args.device
    records = resolve_records(args)[: args.n_selftest]
    print(f'selftest: {len(records)} records, model={args.model}, device={device}')

    raw = np.load(records[0].path)
    print(f'  raw npy: shape={raw.shape} dtype={raw.dtype} '
          f'min={raw.min():.4f} max={raw.max():.4f} mean={raw.mean():.5f}')
    prepped = C.prepare_for_model(raw, args.model, args.input_sample_rate)
    print(f'  prepared: shape={prepped.shape} min={prepped.min():.4f} '
          f'max={prepped.max():.4f} mean={prepped.mean():.5f} std={prepped.std():.4f}')

    ckpt = args.ckpt or C.MODEL_SPECS[args.model]['default_ckpt']
    model = C.load_model(args.model, ckpt, device)
    probs, errors = run_records(args.model, model, records, args, device)

    n_bad = sum(1 for e in errors if e)
    print(f'  failures: {n_bad}/{len(records)}')
    cols = C.native_columns(args.model)
    df = pd.DataFrame(probs, columns=cols)
    desc = df.describe().T[['mean', 'min', 'max']]
    print('  per-column probability summary (first 20):')
    print(desc.head(20).to_string())

    # A model fed a wrong time base or wrong units collapses toward constant
    # output; flag that here rather than after a multi-day run.
    spread = float(np.nanmax(df.values) - np.nanmin(df.values))
    print(f'\n  overall probability spread: {spread:.4f}')
    if spread < 0.05:
        print('  WARNING: outputs are nearly constant -- suspect wrong sample rate, '
              'wrong units, or wrong lead order.')
    else:
        print('  Output spread looks plausible.')


# --------------------------------------------------------------------------
# Mode: calibrate  (identify which output column is which label)
# --------------------------------------------------------------------------

def _load_ground_truth(gt_csv: str, labels: List[str]) -> pd.DataFrame:
    """Read HEEDB BERT ground truth, binarised the same way the paper does.

    Ground truth is threshold(`<label>_bert_model`, BERT threshold). The
    probability CSVs also carry `<label>_bert_gt` columns, but those are all-NaN
    for the Emory cohort -- hence reconstructing from `_bert_model`.
    """
    head = pd.read_csv(gt_csv, nrows=0).columns.tolist()
    wanted = ['file_name'] + [f'{l}_bert_model' for l in labels if f'{l}_bert_model' in head]
    missing = [l for l in labels if f'{l}_bert_model' not in head]
    if missing:
        print(f'  note: {len(missing)} labels absent from GT csv, skipped: {missing[:6]}')
    gt = pd.read_csv(gt_csv, usecols=wanted)
    gt = gt.set_index('file_name')
    gt.columns = [c[: -len('_bert_model')] for c in gt.columns]
    return gt


def _auroc(y_true: np.ndarray, score: np.ndarray) -> float:
    """Rank-based AUROC; NaN when a class is absent."""
    ok = np.isfinite(score) & np.isfinite(y_true)
    y, s = y_true[ok], score[ok]
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = np.argsort(s, kind='mergesort')
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks over ties
    s_sorted = s[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i: j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def mode_calibrate(args) -> None:
    device = args.device
    rng = np.random.default_rng(args.seed)

    if not args.gt_csv:
        raise SystemExit('calibrate requires --gt-csv (a DeepECG *_probabilities.csv)')

    labels = DEEPECG_14 if args.model == 'ecg-fm' else DEEPECG_47
    print(f'calibrate: model={args.model}, target label set = {len(labels)} labels')

    all_records = resolve_records(args)
    idx = rng.choice(len(all_records), size=min(args.n_calibrate, len(all_records)), replace=False)
    records = [all_records[i] for i in sorted(idx)]
    print(f'  sampling {len(records)} of {len(all_records)} records (seed={args.seed})')

    ckpt = args.ckpt or C.MODEL_SPECS[args.model]['default_ckpt']
    model = C.load_model(args.model, ckpt, device)
    probs, errors = run_records(args.model, model, records, args, device)
    print(f'  inference done; failures: {sum(1 for e in errors if e)}')

    cols = C.native_columns(args.model)
    pred = pd.DataFrame(probs, columns=cols, index=[r.record_id for r in records])

    gt = _load_ground_truth(args.gt_csv, labels)
    thresholds = _load_bert_thresholds(args.bert_thresholds, gt.columns.tolist())

    common = pred.index.intersection(gt.index)
    if len(common) == 0:
        raise SystemExit(
            'no overlap between npy record ids and GT file_name. '
            f'example npy id: {pred.index[0]!r}; example GT id: {gt.index[0]!r}'
        )
    print(f'  matched {len(common)} records against ground truth')
    pred, gt = pred.loc[common], gt.loc[common]

    os.makedirs(args.out_dir, exist_ok=True)

    # Cache predictions so the assignment analysis can be redone without a GPU.
    pred_path = os.path.join(args.out_dir, f'calibration_predictions_{args.model}.parquet')
    pred.reset_index(names='file_name').to_parquet(pred_path, index=False, compression='zstd')
    print(f'  wrote {pred_path}')

    # Full AUROC matrix: every DeepECG label against every native column.
    # Independent per-label argmax is NOT trustworthy here -- HEEDB labels are
    # correlated, so one broadly discriminative column can win several labels at
    # once. The matrix is the evidence; the assignment below is the decision.
    usable_labels, y_by_label, n_pos_by_label = [], {}, {}
    for label in gt.columns:
        raw = gt[label].to_numpy()
        thr = thresholds.get(label, 0.5)
        y = np.where(np.isfinite(raw), (raw >= thr).astype(float), np.nan)
        n_pos = int(np.nansum(y == 1))
        n_pos_by_label[label] = n_pos
        if n_pos >= args.min_positives:
            usable_labels.append(label)
            y_by_label[label] = y

    matrix = pd.DataFrame(
        [[_auroc(y_by_label[l], pred[c].to_numpy()) for c in cols] for l in usable_labels],
        index=usable_labels,
        columns=cols,
    )
    matrix_path = os.path.join(args.out_dir, f'calibration_auroc_matrix_{args.model}.csv')
    matrix.to_csv(matrix_path)
    print(f'  wrote {matrix_path}')

    # One-to-one assignment maximising total AUROC. Enforcing a permutation stops
    # a single strong column being claimed by several labels, which is exactly the
    # failure mode of independent argmax.
    from scipy.optimize import linear_sum_assignment
    cost = -np.nan_to_num(matrix.to_numpy(), nan=0.0)
    row_idx, col_idx = linear_sum_assignment(cost)

    rows = []
    for r, c in zip(row_idx, col_idx):
        label = usable_labels[r]
        aurocs = matrix.iloc[r].to_numpy()
        order = np.argsort(-np.nan_to_num(aurocs, nan=-1))
        greedy_best = int(order[0])
        rows.append(dict(
            deepecg_label=label,
            n_positive=n_pos_by_label[label],
            assigned_column=cols[c],
            assigned_auroc=float(aurocs[c]),
            greedy_best_column=cols[greedy_best],
            greedy_best_auroc=float(aurocs[greedy_best]),
            agrees_with_greedy=bool(c == greedy_best),
            margin_over_second=float(aurocs[order[0]] - aurocs[order[1]]),
        ))
    for label in gt.columns:
        if label not in usable_labels:
            rows.append(dict(deepecg_label=label, n_positive=n_pos_by_label[label],
                             assigned_column=None, assigned_auroc=float('nan'),
                             greedy_best_column=None, greedy_best_auroc=float('nan'),
                             agrees_with_greedy=False, margin_over_second=float('nan')))

    report = pd.DataFrame(rows).sort_values('assigned_auroc', ascending=False)
    report_path = os.path.join(args.out_dir, f'calibration_{args.model}.csv')
    report.to_csv(report_path, index=False)
    print(f'\n  wrote {report_path}')
    print(report.to_string(index=False))

    proposed = {r['deepecg_label']: r['assigned_column']
                for r in rows if r['assigned_column']}

    mapping_path = os.path.join(args.out_dir, f'mapping_{args.model}.json')
    with open(mapping_path, 'w') as fh:
        json.dump(dict(
            model=args.model,
            checkpoint=ckpt,
            checkpoint_fingerprint=C.checkpoint_fingerprint(ckpt),
            n_calibration_records=len(common),
            seed=args.seed,
            gt_csv=args.gt_csv,
            method='one-to-one assignment maximising total AUROC (Hungarian)',
            deepecg_to_native=proposed,
            labels_without_enough_positives=[
                l for l in gt.columns if l not in usable_labels],
            hypothesised_ecgfm_names=C.ECGFM_LABELS if args.model == 'ecg-fm' else None,
        ), fh, indent=2)
    print(f'  wrote {mapping_path}')

    holdout_path = os.path.join(args.out_dir, f'calibration_holdout_{args.model}.txt')
    with open(holdout_path, 'w') as fh:
        fh.write('\n'.join(sorted(common)) + '\n')
    print(f'  wrote {holdout_path}  '
          f'({len(common)} ids -- EXCLUDE these from the reported evaluation, '
          f'because the column assignment was chosen on them)')

    disagree = [r for r in rows if r['assigned_column'] and not r['agrees_with_greedy']]
    weak = [r for r in rows if r['assigned_column'] and r['margin_over_second'] < 0.02]
    skipped = [l for l in gt.columns if l not in usable_labels]
    if disagree:
        print(f'\n  NOTE: {len(disagree)} label(s) where the one-to-one assignment differs '
              f'from the independent best column -- inspect the matrix for those.')
    if weak:
        print(f'  WARNING: {len(weak)} label(s) whose top column leads the runner-up by '
              f'<0.02 AUROC; not decisive.')
    if skipped:
        print(f'  WARNING: {len(skipped)} label(s) had <{args.min_positives} positives in '
              f'the calibration sample and were not assigned: {skipped}')
        print(f'           Raise --n-calibrate to resolve those.')


DEFAULT_BERT_THRESHOLDS = os.path.join(_HERE, 'bert_thresholds.json')


def _load_bert_thresholds(path: Optional[str], labels: List[str]) -> dict:
    """BERT thresholds keyed by label; falls back to 0.5 when unavailable.

    Defaults to the JSON exported from utils/constants.py, so the MGH container
    binarises ground truth identically without needing the DeepECG repo.
    """
    path = path or DEFAULT_BERT_THRESHOLDS
    if not os.path.exists(path):
        print(f'  note: {path} not found, using 0.5 for GT binarisation')
        return {}
    if path.endswith('.json'):
        with open(path) as fh:
            return {k: float(v) for k, v in json.load(fh).items()}
    df = pd.read_parquet(path) if path.endswith('.parquet') else pd.read_csv(path)
    key = 'labels' if 'labels' in df.columns else df.columns[0]
    return dict(zip(df[key].astype(str), df['threshold'].astype(float)))


# --------------------------------------------------------------------------
# Mode: infer
# --------------------------------------------------------------------------

def mode_infer(args) -> None:
    device = args.device
    records = resolve_records(args)
    out_dir = os.path.join(args.out_dir, args.model)
    os.makedirs(out_dir, exist_ok=True)

    ckpt = args.ckpt or C.MODEL_SPECS[args.model]['default_ckpt']
    fingerprint = C.checkpoint_fingerprint(ckpt)
    cols = C.native_columns(args.model)

    meta = dict(
        model=args.model,
        cohort=args.cohort,
        checkpoint=ckpt,
        checkpoint_fingerprint=fingerprint,
        n_records=len(records),
        shard_size=args.shard_size,
        batch_size=args.batch_size,
        fp16=args.fp16,
        input_sample_rate=args.input_sample_rate,
        model_sample_rate=C.MODEL_SPECS[args.model]['sample_rate'],
        model_n_samples=C.MODEL_SPECS[args.model]['n_samples'],
        segmented=C.MODEL_SPECS[args.model]['segmented'],
        standardized=C.MODEL_SPECS[args.model]['standardize'],
        lead_order=C.LEAD_ORDER,
        columns=cols,
        outputs='sigmoid probabilities, segment-aggregated',
        torch=torch.__version__,
    )
    with open(os.path.join(out_dir, 'run_meta.json'), 'w') as fh:
        json.dump(meta, fh, indent=2)

    print(f'infer: model={args.model} cohort={args.cohort} '
          f'records={len(records)} shards={-(-len(records)//args.shard_size)}')
    print(f'  checkpoint={ckpt} ({fingerprint})')
    print(f'  out={out_dir}')

    model = C.load_model(args.model, ckpt, device)

    n_shards = -(-len(records) // args.shard_size)
    t_start = time.time()
    n_done_records = 0

    for shard in range(n_shards):
        if _STOP:
            print('stopping as requested.')
            break
        shard_path = os.path.join(out_dir, f'shard_{shard:05d}.parquet')
        if os.path.exists(shard_path) and not args.overwrite:
            continue

        lo = shard * args.shard_size
        hi = min(lo + args.shard_size, len(records))
        chunk = records[lo:hi]

        t0 = time.time()
        probs, errors = run_records(args.model, model, chunk, args, device)
        dt = time.time() - t0

        df = pd.DataFrame(probs, columns=cols)
        df.insert(0, 'file_name', [r.record_id for r in chunk])
        tmp_path = shard_path + '.tmp'
        df.to_parquet(tmp_path, index=False, compression='zstd')
        os.replace(tmp_path, shard_path)  # atomic: a killed run never leaves a partial shard

        bad = [(chunk[i].record_id, e) for i, e in enumerate(errors) if e]
        if bad:
            with open(os.path.join(out_dir, f'errors_{shard:05d}.tsv'), 'w') as fh:
                for rid, err in bad:
                    fh.write(f'{rid}\t{err}\n')

        n_done_records += len(chunk)
        rate = len(chunk) / dt if dt > 0 else float('inf')
        elapsed = time.time() - t_start
        remaining = (len(records) - hi) / rate if rate > 0 else 0
        print(f'  shard {shard + 1}/{n_shards}  n={len(chunk)}  '
              f'{dt / 60:.1f} min  {rate:.0f} rec/s  failures={len(bad)}  '
              f'elapsed={elapsed / 3600:.2f} h  eta={remaining / 3600:.2f} h', flush=True)

    print(f'done. {n_done_records} records this session, '
          f'{time.time() - t_start:.0f}s total.')


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=['selftest', 'calibrate', 'infer'])
    p.add_argument('--model', required=True, choices=['ecg-fm', 'ecg-founder'])
    p.add_argument('--ckpt', default=None, help='defaults to the path in fm_common.MODEL_SPECS')

    src = p.add_argument_group('input')
    src.add_argument('--npy-dir', default=None, help='directory of *.npy (Emory layout)')
    src.add_argument('--manifest', default=None, help='CSV/parquet listing records (MGH layout)')
    src.add_argument('--path-col', default='npy_path', help='manifest column holding the npy path')
    src.add_argument('--id-col', default=None, help='manifest column holding the join key')
    src.add_argument('--id-suffix', default='.base64',
                     help="appended to ids to match DeepECG `file_name` (default '.base64')")
    src.add_argument('--input-sample-rate', type=float, default=250.0,
                     help='sample rate of the stored npy. Preprocessed HEEDB npy are 250 Hz (10 s).')
    src.add_argument('--limit', type=int, default=None, help='use only the first N records')

    out = p.add_argument_group('output')
    out.add_argument('--out-dir', default='/app/outputs/fm')
    out.add_argument('--cohort', default='unknown', help='label recorded in run_meta.json')
    out.add_argument('--shard-size', type=int, default=100_000)
    out.add_argument('--overwrite', action='store_true', help='redo shards that already exist')

    run = p.add_argument_group('runtime')
    run.add_argument('--device', default='cuda:0')
    run.add_argument('--batch-size', type=int, default=128, help='records per batch')
    run.add_argument('--num-workers', type=int, default=12,
                     help='capped automatically to what /dev/shm can hold')
    run.add_argument('--prefetch-factor', type=int, default=2)
    run.add_argument('--fp16', action='store_true', help='autocast to fp16 (recommended on A6000)')
    run.add_argument('--progress-every', type=int, default=20_000)

    cal = p.add_argument_group('calibrate / selftest')
    cal.add_argument('--gt-csv', default=None, help='DeepECG *_probabilities.csv for this cohort')
    cal.add_argument('--bert-thresholds', default=None, help='bert_threshold.parquet')
    cal.add_argument('--n-calibrate', type=int, default=20_000)
    cal.add_argument('--n-selftest', type=int, default=64)
    cal.add_argument('--min-positives', type=int, default=30)
    cal.add_argument('--seed', type=int, default=20260813)
    return p


def main() -> None:
    args = build_parser().parse_args()
    if not args.npy_dir and not args.manifest:
        raise SystemExit('need --npy-dir or --manifest')
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise SystemExit('CUDA requested but unavailable')

    payload_dtype = torch.float16 if args.fp16 else torch.float32
    capped, note = C.safe_num_workers(
        args.num_workers,
        args.model,
        args.batch_size,
        args.prefetch_factor,
        C.payload_bytes_per_sample(args.model, payload_dtype),
    )
    if note:
        print(f'[shm] {note}')
    args.num_workers = capped

    {'selftest': mode_selftest, 'calibrate': mode_calibrate, 'infer': mode_infer}[args.mode](args)


if __name__ == '__main__':
    main()
