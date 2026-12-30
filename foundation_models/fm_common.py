"""Shared machinery for running ECG-FM and ECGFounder over a HEEDB cohort.

Design note -- why native outputs are stored, not mapped ones
-------------------------------------------------------------
Inference over 11.2M ECGs costs days; the label mapping costs seconds. So this
module writes each model's FULL native output (17 logits for ECG-FM, 150 for
ECGFounder) keyed by `file_name`. Mapping onto the DeepECG 14/47 label sets is a
separate, cheap, re-runnable step. If the mapping is revised -- or if the
original manifests turn up -- nothing needs re-running on the GPU.

Preprocessing contracts were read off the models' own reference code, not guessed:

  ECG-FM      wanglab/ecg-fm `mimic_iv_ecg_finetuned.pt`, 17 labels.
              Reference: bowang-lab/ECG-FM notebooks/infer_quickstart.ipynb, which
              applies ecg_transform==0.1.3 transforms in this exact order:
                  ReorderLeads(I,II,III,aVR,aVL,aVF,V1..V6)
                  LinearResample(500 Hz)
                  HandleConstantLeads('zero')
                  Standardize()               <- PER-LEAD, over the whole record
                  SegmentNonoverlapping(2500) <- 5 s segments, AFTER standardizing
              A 10 s record therefore yields two 5 s segments, whose predictions
              are recombined per label with mean/max (see ECGFM_AGG).

  ECGFounder  PKUDigitalHealth/ECGFounder `12_lead_ECGFounder.pth`, 150 labels.
              config.json: input_size 5000, 500 Hz, 10 s, 12 leads -- i.e. the raw
              HEEDB npy shape exactly. No standardization in the reference
              pipeline; signals are fed in mV.

The preprocessed HEEDB npy read here are 10 s at 250 Hz (2500 samples, both sites).
They are resampled explicitly to each model's native 500 Hz; pass --input-sample-rate 250.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.interpolate import interp1d
from torch.utils.data import DataLoader, Dataset

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from deepecg_labels import DEEPECG_14, DEEPECG_47, DEEPECG_77  # noqa: E402

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

LEAD_ORDER = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']

ECGFM_SAMPLE_RATE = 500
ECGFM_SEGMENT_SAMPLES = ECGFM_SAMPLE_RATE * 5      # 2500 = 5 s
ECGFOUNDER_SAMPLE_RATE = 500
ECGFOUNDER_SAMPLES = ECGFOUNDER_SAMPLE_RATE * 10   # 5000 = 10 s

# ECG-FM's 17 labels with the per-label segment aggregation from the reference
# notebook's AGG_METHODS. The ORDER here is the notebook's dict order.
#
# !! The mapping from output column index -> label name is NOT recoverable from
# !! the checkpoint (no names stored) and label_def.csv is not public. Attempting
# !! to infer it from the criterion's pos_weight vector was inconclusive. So this
# !! order is a HYPOTHESIS. Run `run_fm_inference.py calibrate` to identify the
# !! columns empirically against HEEDB ground truth before trusting any result.
ECGFM_LABELS: List[str] = [
    'Poor data quality',
    'Sinus rhythm',
    'Premature ventricular contraction',
    'Tachycardia',
    'Ventricular tachycardia',
    'Supraventricular tachycardia with aberrancy',
    'Bradycardia',
    'Infarction',
    'Atrioventricular block',
    'Right bundle branch block',
    'Left bundle branch block',
    'Electronic pacemaker',
    'Atrial fibrillation',
    'Atrial flutter',
    'Accessory pathway conduction',
    '1st degree atrioventricular block',
    'Bifascicular block',
]

ECGFM_AGG: Dict[str, str] = {
    'Poor data quality': 'max',
    'Sinus rhythm': 'mean',
    'Premature ventricular contraction': 'max',
    'Tachycardia': 'mean',
    'Ventricular tachycardia': 'max',
    'Supraventricular tachycardia with aberrancy': 'max',
    'Bradycardia': 'mean',
    'Infarction': 'mean',
    'Atrioventricular block': 'mean',
    'Right bundle branch block': 'mean',
    'Left bundle branch block': 'mean',
    'Electronic pacemaker': 'max',
    'Atrial fibrillation': 'mean',
    'Atrial flutter': 'mean',
    'Accessory pathway conduction': 'mean',
    '1st degree atrioventricular block': 'mean',
    'Bifascicular block': 'mean',
}

# ECG-FM's released output order (header of its released prediction files). The mean/max rule is applied by this order,
# that is, by what each output was trained to detect. Column NAMES still follow ECGFM_LABELS above, so that stored files
# keep one schema; against that provisional order the rule differs for outputs 11 (1st degree AV block: mean) and
# 16 (electronic pacemaker: max).
ECGFM_RELEASED_ORDER: List[str] = [
    'Poor data quality', 'Sinus rhythm', 'Premature ventricular contraction', 'Tachycardia', 'Ventricular tachycardia',
    'Supraventricular tachycardia with aberrancy', 'Atrial fibrillation', 'Atrial flutter', 'Bradycardia',
    'Accessory pathway conduction', 'Atrioventricular block', '1st degree atrioventricular block', 'Bifascicular block',
    'Right bundle branch block', 'Left bundle branch block', 'Infarction', 'Electronic pacemaker',
]

# ECG-FM label -> DeepECG label, for the paper's 14-label intersection. This
# accounts for all 17 ECG-FM labels: the 3 left over ('Poor data quality',
# 'Atrioventricular block', 'Bifascicular block') have no 1:1 DeepECG counterpart
# and are unused, which is exactly how the published paper arrives at 14.
ECGFM_TO_DEEPECG: Dict[str, str] = {
    'Accessory pathway conduction': 'Wolff-Parkinson-White (Pre-excitation syndrome)',
    'Premature ventricular contraction': 'Premature ventricular complex',
    'Atrial fibrillation': 'Afib',
    'Sinus rhythm': 'Sinusal',
    'Supraventricular tachycardia with aberrancy': 'Supraventricular tachycardia',
    'Right bundle branch block': 'Right bundle branch block',
    'Ventricular tachycardia': 'Ventricular tachycardia',
    '1st degree atrioventricular block': '1st degree AV block',
    'Atrial flutter': 'Atrial flutter',
    'Electronic pacemaker': 'Ventricular paced',
    'Tachycardia': 'Atrial tachycardia (>= 100 BPM)',
    'Bradycardia': 'Bradycardia',
    'Infarction': 'Acute MI',
    'Left bundle branch block': 'Left bundle branch block',
}

ECGFOUNDER_N_LABELS = 150  # names not published; identified by calibration

MODEL_SPECS = {
    'ecg-fm': dict(
        n_outputs=17,
        sample_rate=ECGFM_SAMPLE_RATE,
        n_samples=ECGFM_SEGMENT_SAMPLES,
        segmented=True,
        standardize=True,
        default_ckpt='/app/weights/fm/mimic_iv_ecg_finetuned.pt',
    ),
    'ecg-founder': dict(
        n_outputs=ECGFOUNDER_N_LABELS,
        sample_rate=ECGFOUNDER_SAMPLE_RATE,
        n_samples=ECGFOUNDER_SAMPLES,
        segmented=False,
        standardize=False,
        default_ckpt='/app/weights/fm/12_lead_ECGFounder.pth',
    ),
}


def sanity_check_label_sets() -> None:
    assert len(ECGFM_LABELS) == 17, len(ECGFM_LABELS)
    assert set(ECGFM_AGG) == set(ECGFM_LABELS)
    assert set(ECGFM_TO_DEEPECG) <= set(ECGFM_LABELS)
    mapped = set(ECGFM_TO_DEEPECG.values())
    assert mapped == set(DEEPECG_14), sorted(mapped ^ set(DEEPECG_14))


sanity_check_label_sets()


# --------------------------------------------------------------------------
# Signal preprocessing -- faithful reimplementation of ecg_transform 0.1.3
# --------------------------------------------------------------------------

def to_leads_first(sig: np.ndarray) -> np.ndarray:
    """Return (12, n_samples), accepting either (n, 12) or (12, n)."""
    if sig.ndim == 3 and sig.shape[-1] == 1:
        sig = sig[..., 0]
    if sig.ndim != 2:
        raise ValueError(f'expected 2-D signal, got shape {sig.shape}')
    if sig.shape[0] == 12 and sig.shape[1] != 12:
        return sig
    if sig.shape[1] == 12:
        return sig.T
    raise ValueError(f'neither axis has 12 leads: {sig.shape}')


def linear_resample(sig: np.ndarray, current_fs: float, desired_fs: float) -> np.ndarray:
    """ecg_transform.t.common.LinearResample -- linear interpolation, no AA filter.

    Matched deliberately: using a better resampler here would make our ECG-FM
    inputs differ from every published ECG-FM number.
    """
    if current_fs == desired_fs:
        return sig
    n = sig.shape[1]
    desired_n = int(n * (desired_fs / current_fs))
    x = np.linspace(0, desired_n - 1, n)
    f = interp1d(x, sig, kind='linear', axis=-1)
    return f(np.arange(desired_n))


def handle_constant_leads(sig: np.ndarray) -> np.ndarray:
    """ecg_transform.t.common.HandleConstantLeads(strategy='zero')."""
    constant = (np.std(sig, axis=1) == 0)
    if np.any(constant):
        sig = sig.copy()
        sig[constant, :] = 0
    return sig


def standardize(sig: np.ndarray) -> np.ndarray:
    """ecg_transform.t.scale.Standardize -- per-lead zero-mean / unit-std."""
    mean = np.mean(sig, axis=1, keepdims=True)
    centered = sig - mean
    std = np.std(centered, axis=1, keepdims=True)
    return centered / (std + 1e-8)


def fit_length(sig: np.ndarray, n_samples: int) -> np.ndarray:
    """Right-pad with zeros or right-crop to exactly n_samples."""
    n = sig.shape[1]
    if n == n_samples:
        return sig
    if n > n_samples:
        return sig[:, :n_samples]
    return np.pad(sig, ((0, 0), (0, n_samples - n)), mode='constant')


def segment_nonoverlapping(sig: np.ndarray, seg_len: int) -> np.ndarray:
    """(12, n) -> (n_segments, 12, seg_len). Trailing remainder is dropped."""
    n_seg = sig.shape[1] // seg_len
    if n_seg == 0:
        return fit_length(sig, seg_len)[None, ...]
    usable = sig[:, : n_seg * seg_len]
    return usable.reshape(12, n_seg, seg_len).transpose(1, 0, 2)


def prepare_for_model(
    sig: np.ndarray,
    model: str,
    input_sample_rate: float,
) -> np.ndarray:
    """Raw npy -> (n_segments, 12, n_samples) float32 ready for the model."""
    spec = MODEL_SPECS[model]
    sig = to_leads_first(np.asarray(sig, dtype=np.float64))
    sig = linear_resample(sig, input_sample_rate, spec['sample_rate'])

    if model == 'ecg-fm':
        # Order matters: constant-lead handling and standardization both run over
        # the FULL record, before segmentation (per the reference notebook).
        sig = handle_constant_leads(sig)
        sig = standardize(sig)
        segs = segment_nonoverlapping(sig, spec['n_samples'])
    else:
        sig = fit_length(sig, spec['n_samples'])
        segs = sig[None, ...]

    return np.ascontiguousarray(segs, dtype=np.float32)


# --------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------

def load_ecgfm(ckpt_path: str, device: str) -> torch.nn.Module:
    """Build ECG-FM from its own checkpoint config.

    The HeartWise fork of fairseq-signals predates `build_model_from_checkpoint`,
    so the model is constructed directly. `no_pretrained_weights=True` stops it
    chasing the authors' cluster path for the pretrained encoder -- every weight
    comes from this checkpoint, which is verified by the strict load below.
    """
    from omegaconf import OmegaConf
    from fairseq_signals.dataclass.utils import merge_with_parent
    from fairseq_signals.models.classification.ecg_transformer_classifier import (
        ECGTransformerClassificationConfig,
        ECGTransformerClassificationModel,
    )

    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    cfg = OmegaConf.create(dict(ck['cfg']['model']))
    cfg.no_pretrained_weights = True
    cfg = merge_with_parent(ECGTransformerClassificationConfig(), cfg, remove_missing=False)

    model = ECGTransformerClassificationModel.build_model(cfg, task=None)
    missing, unexpected = model.load_state_dict(ck['model'], strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f'ECG-FM checkpoint did not load cleanly: '
            f'{len(missing)} missing, {len(unexpected)} unexpected. '
            f'missing={missing[:5]} unexpected={unexpected[:5]}'
        )
    if int(cfg.num_labels) != MODEL_SPECS['ecg-fm']['n_outputs']:
        raise RuntimeError(f'expected 17 labels, checkpoint has {cfg.num_labels}')

    return model.eval().to(device)


def load_ecgfounder(ckpt_path: str, device: str) -> torch.nn.Module:
    """Build ECGFounder (Net1D) with the authors' 12-lead hyperparameters."""
    vendor = os.path.join(_HERE, 'vendor')
    if vendor not in sys.path:
        sys.path.insert(0, vendor)
    from net1d import Net1D  # noqa: E402  (vendored from PKUDigitalHealth/ECGFounder)

    model = Net1D(
        in_channels=12,
        base_filters=64,
        ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
        kernel_size=16,
        stride=2,
        groups_width=16,
        verbose=False,
        use_bn=False,
        use_do=False,
        n_classes=ECGFOUNDER_N_LABELS,
    )
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state = ck['state_dict'] if isinstance(ck, dict) and 'state_dict' in ck else ck
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f'ECGFounder checkpoint did not load cleanly: '
            f'{len(missing)} missing, {len(unexpected)} unexpected. '
            f'missing={missing[:5]} unexpected={unexpected[:5]}'
        )
    return model.eval().to(device)


def load_model(model: str, ckpt_path: str, device: str) -> torch.nn.Module:
    if model == 'ecg-fm':
        return load_ecgfm(ckpt_path, device)
    if model == 'ecg-founder':
        return load_ecgfounder(ckpt_path, device)
    raise ValueError(f'unknown model {model!r}')


def forward_logits(model_name: str, model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Uniform forward returning raw logits (B, n_outputs)."""
    if model_name == 'ecg-fm':
        return model(source=x)['out']
    return model(x)


def checkpoint_fingerprint(path: str, n_bytes: int = 16 << 20) -> str:
    """Hash of the checkpoint head+tail -- cheap provenance for the results file."""
    size = os.path.getsize(path)
    h = hashlib.sha256()
    h.update(str(size).encode())
    with open(path, 'rb') as fh:
        h.update(fh.read(n_bytes))
        if size > 2 * n_bytes:
            fh.seek(-n_bytes, os.SEEK_END)
            h.update(fh.read(n_bytes))
    return h.hexdigest()[:32]


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------

@dataclass
class Record:
    record_id: str      # join key, e.g. 'MUSE_<yyyymmdd>_<hhmmss>_<n>.base64'
    path: str


class ECGRecordDataset(Dataset):
    """Loads raw npy and preprocesses per the target model's contract.

    Returns (segments, n_segments, index, error). Bad records yield a zero-length
    segment array and are reported as failures rather than killing the run --
    over 11M records, a handful of corrupt files is expected.

    `payload_dtype` controls what crosses the worker->parent boundary. Every
    preprocessed record is ~240 KB in float32, and DataLoader passes these through
    /dev/shm, which containers default to 64 MB. float16 halves that pressure and
    roughly doubles the number of workers that fit; it costs nothing when the
    forward pass runs under fp16 autocast anyway.
    """

    def __init__(
        self,
        records: Sequence[Record],
        model: str,
        input_sample_rate: float,
        payload_dtype: torch.dtype = torch.float32,
    ):
        self.records = list(records)
        self.model = model
        self.input_sample_rate = input_sample_rate
        self.payload_dtype = payload_dtype
        self.spec = MODEL_SPECS[model]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        try:
            sig = np.load(rec.path, mmap_mode='r')
            sig = np.asarray(sig)
            if not np.isfinite(sig).all():
                raise ValueError('non-finite samples')
            if os.environ.get('FM_FIX_LIMB_LEADS') == '1':
                # HEEDB Emory files store aVL as -III/2 and aVF as III/2; recompute both from I and II
                sig = np.array(to_leads_first(sig), dtype=np.float64)
                sig[4] = sig[0] - sig[1] / 2
                sig[5] = sig[1] - sig[0] / 2
            segs = prepare_for_model(sig, self.model, self.input_sample_rate)
            return torch.from_numpy(segs).to(self.payload_dtype), segs.shape[0], idx, ''
        except Exception as exc:  # noqa: BLE001 -- recorded, not swallowed
            n_samp = self.spec['n_samples']
            empty = torch.zeros(0, 12, n_samp, dtype=self.payload_dtype)
            return empty, 0, idx, f'{type(exc).__name__}: {exc}'


def collate(batch):
    segs = [b[0] for b in batch if b[1] > 0]
    counts = [b[1] for b in batch]
    idxs = [b[2] for b in batch]
    errs = [b[3] for b in batch]
    dtype = batch[0][0].dtype
    stacked = torch.cat(segs, dim=0) if segs else torch.zeros(0, 12, 1, dtype=dtype)
    return stacked, counts, idxs, errs


def shm_bytes(path: str = '/dev/shm') -> Optional[int]:
    """Total size of the shared-memory filesystem, or None if unavailable."""
    try:
        st = os.statvfs(path)
        return st.f_blocks * st.f_frsize
    except OSError:
        return None


def safe_num_workers(
    requested: int,
    model: str,
    batch_size: int,
    prefetch_factor: int,
    payload_bytes_per_sample: int,
) -> Tuple[int, str]:
    """Cap workers so in-flight DataLoader tensors fit in /dev/shm.

    Exceeding it does not degrade gracefully -- workers die with SIGBUS
    ("Bus error"), often hours into a run. Better to run slower than to crash at
    shard 63 of 103.
    """
    total = shm_bytes()
    if total is None or requested <= 0:
        return max(requested, 0), 'shm size unknown; leaving --num-workers as given'

    per_batch = batch_size * payload_bytes_per_sample
    budget = int(total * 0.6)  # leave headroom; torch also uses shm for bookkeeping
    max_workers = max(1, budget // max(per_batch * prefetch_factor, 1))

    if requested <= max_workers:
        return requested, ''
    return int(max_workers), (
        f'/dev/shm is {total / 1e6:.0f} MB; at batch-size {batch_size} that allows '
        f'~{max_workers} workers, not {requested}. Capping. '
        f'Relaunch the container with --shm-size=8g to use more.'
    )


def payload_bytes_per_sample(model: str, dtype: torch.dtype) -> int:
    spec = MODEL_SPECS[model]
    n_seg = 2 if spec['segmented'] else 1
    itemsize = torch.finfo(dtype).bits // 8
    return n_seg * 12 * spec['n_samples'] * itemsize


def make_loader(
    records: Sequence[Record],
    model: str,
    input_sample_rate: float,
    batch_size: int,
    num_workers: int,
    payload_dtype: torch.dtype = torch.float32,
    prefetch_factor: int = 2,
) -> DataLoader:
    ds = ECGRecordDataset(records, model, input_sample_rate, payload_dtype)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=num_workers > 0,
        drop_last=False,
        collate_fn=collate,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
    )


# --------------------------------------------------------------------------
# Segment aggregation
# --------------------------------------------------------------------------

def aggregate_segments(
    probs: np.ndarray,
    counts: Sequence[int],
    model_name: str,
) -> np.ndarray:
    """(total_segments, K) -> (n_records, K), applying per-label mean/max.

    ECGFounder is single-segment so this is a no-op reshape; ECG-FM records
    normally yield 2 segments, recombined exactly as the reference notebook does
    (`pred.groupby(index).agg(AGG_METHODS)`).
    """
    n_out = probs.shape[1]
    out = np.full((len(counts), n_out), np.nan, dtype=np.float32)

    if model_name == 'ecg-fm':
        use_max = np.array(
            [ECGFM_AGG[lab] == 'max' for lab in ECGFM_RELEASED_ORDER], dtype=bool
        )
    else:
        use_max = np.zeros(n_out, dtype=bool)

    pos = 0
    for i, c in enumerate(counts):
        if c == 0:
            continue
        chunk = probs[pos: pos + c]
        pos += c
        if c == 1:
            out[i] = chunk[0]
        else:
            mean_agg = chunk.mean(axis=0)
            max_agg = chunk.max(axis=0)
            out[i] = np.where(use_max, max_agg, mean_agg)
    return out


# --------------------------------------------------------------------------
# Output columns
# --------------------------------------------------------------------------

def native_columns(model_name: str) -> List[str]:
    """Column names for the stored native outputs.

    ECG-FM columns carry the hypothesised names AND the index, so a calibration
    result can correct the names without any ambiguity about which column is
    which. ECGFounder columns are index-only -- its 150 names are unpublished.
    """
    if model_name == 'ecg-fm':
        return [f'ecgfm_{i:02d}_{lab}' for i, lab in enumerate(ECGFM_LABELS)]
    return [f'ecgfounder_{i:03d}' for i in range(ECGFOUNDER_N_LABELS)]
