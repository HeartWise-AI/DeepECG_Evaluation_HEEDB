#!/usr/bin/env bash
# Run ECG-FM and ECGFounder over one HEEDB cohort (settings used in the study).
#
#   ./run_fm.sh <mgh|emory> <selftest|calibrate|infer> [ecg-fm|ecg-founder]
#
# Required environment variables:
#   HEEDB_ROOT       working directory (preprocessed/, outputs/ ...)
#   CKPT_ECGFM       ECG-FM checkpoint      (mimic_iv_ecg_finetuned.pt, 17 outputs)
#   CKPT_FOUNDER     ECGFounder checkpoint  (12_lead_ECGFounder.pth, 150 outputs)
#   FAIRSEQ_SIGNALS  path to a fairseq-signals checkout (needed by ECG-FM)
# Optional: FM_DEVICE (default cuda:0), FM_WORKERS (32), N_CALIBRATE (100000).
#
# The preprocessed HEEDB npy are 10 s at 250 Hz for both sites, so the input sample
# rate is 250; the code upsamples linearly to each model's native 500 Hz. Passing 500
# fails silently (ECGFounder zero-pads 5 s; ECG-FM halves apparent heart rates).
set -euo pipefail
COHORT="${1:?cohort: mgh|emory}"; MODE="${2:-infer}"; ONLY_MODEL="${3:-}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE"
ROOT="${HEEDB_ROOT:?set HEEDB_ROOT}"
case "$COHORT" in
  mgh)   MANIFEST=$ROOT/preprocessed/harvard_emory_ecg_data_merged_2025_10_11_012710_n_10608417.parquet
         GT_CSV=$ROOT/outputs/wcr_77_classes_20251130_ecg_machine_diagnosis_probabilities.csv ;;
  emory) MANIFEST=$HERE/emory_manifest_local_n998843.parquet   # written by make_emory_manifest.py
         GT_CSV=$ROOT/outputs/wcr_77_classes_20260327_ecg_machine_diagnosis_probabilities.csv ;;
  *) echo "unknown cohort: $COHORT" >&2; exit 2 ;;
esac
OUT_DIR=$ROOT/outputs/fm/$COHORT; CAL_DIR=$ROOT/outputs/fm/calibration_$COHORT; LOG_DIR=$ROOT/outputs/fm/logs
mkdir -p "$OUT_DIR" "$CAL_DIR" "$LOG_DIR"
export PYTHONPATH="${FAIRSEQ_SIGNALS:?set FAIRSEQ_SIGNALS}${PYTHONPATH:+:$PYTHONPATH}"
ckpt_for() { [[ "$1" == ecg-fm ]] && echo "${CKPT_ECGFM:?}" || echo "${CKPT_FOUNDER:?}"; }
[[ "$COHORT" == emory ]] && export FM_FIX_LIMB_LEADS=1   # recompute aVL and aVF (see inference/emory_leads.py)
MODELS=(ecg-founder ecg-fm); [[ -n "$ONLY_MODEL" ]] && MODELS=("$ONLY_MODEL")
for MODEL in "${MODELS[@]}"; do
  echo "=============== $COHORT / $MODEL / $MODE ==============="
  COMMON=(--manifest "$MANIFEST" --path-col npy_path --id-col basename --input-sample-rate 250
          --ckpt "$(ckpt_for "$MODEL")" --cohort "$COHORT" --device "${FM_DEVICE:-cuda:0}"
          --batch-size 128 --num-workers "${FM_WORKERS:-32}" --fp16)
  case "$MODE" in
    selftest)  python3 run_fm_inference.py selftest --model "$MODEL" "${COMMON[@]}" --n-selftest 64 ;;
    calibrate) python3 run_fm_inference.py calibrate --model "$MODEL" "${COMMON[@]}" --gt-csv "$GT_CSV" \
                 --out-dir "$CAL_DIR" --n-calibrate "${N_CALIBRATE:-100000}" 2>&1 | tee "$LOG_DIR/calibrate_${COHORT}_${MODEL}.log" ;;
    infer)     python3 run_fm_inference.py infer --model "$MODEL" "${COMMON[@]}" --out-dir "$OUT_DIR" \
                 --shard-size 100000 2>&1 | tee -a "$LOG_DIR/infer_${COHORT}_${MODEL}.log" ;;
    *) echo "unknown mode: $MODE (selftest|calibrate|infer)" >&2; exit 2 ;;
  esac
done
echo "done: $COHORT $MODE"
