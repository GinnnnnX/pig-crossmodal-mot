#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${EXPERIMENT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python}"
TRACKER_NAME="${TRACKER_NAME:-phase-ByteTrack}"
SPLITS="${SPLITS:-day night transition}"
RUN_PREPARE="${RUN_PREPARE:-1}"
RUN_TRACKING="${RUN_TRACKING:-1}"
RUN_EVAL="${RUN_EVAL:-1}"

CKPT="${CKPT:-${EXPERIMENT_DIR}/../../night-mot/weights/bytetrack/oinknight_yolox_x.pth.tar}"
DEVICE="${DEVICE:-gpu}"
FP16="${FP16:-1}"
TRACK_BUFFER="${TRACK_BUFFER:-30}"
TRACK_THRESH="${TRACK_THRESH:-0.5}"
MATCH_THRESH="${MATCH_THRESH:-0.8}"
TRACKEVAL_CORES="${TRACKEVAL_CORES:-8}"

if [[ "${RUN_PREPARE}" == "1" ]]; then
  "${PYTHON_BIN}" prepare_phase_dataset.py --overwrite --splits ${SPLITS}
fi

if [[ "${RUN_TRACKING}" == "1" ]]; then
  for split in ${SPLITS}; do
    args=(
      run_bytetrack_phase.py
      --split "${split}"
      --tracker-name "${TRACKER_NAME}"
      --ckpt "${CKPT}"
      --device "${DEVICE}"
      --track-buffer "${TRACK_BUFFER}"
      --track-thresh "${TRACK_THRESH}"
      --match-thresh "${MATCH_THRESH}"
      --overwrite
    )
    if [[ "${DEVICE}" == "gpu" && "${FP16}" == "1" ]]; then
      args+=(--fp16)
    fi
    "${PYTHON_BIN}" "${args[@]}"
  done
fi

if [[ "${RUN_EVAL}" == "1" ]]; then
  "${PYTHON_BIN}" evaluate_phase_splits.py \
    --trackers "${TRACKER_NAME}" \
    --splits ${SPLITS} \
    --overwrite-layout \
    --parallel \
    --num-parallel-cores "${TRACKEVAL_CORES}"
  "${PYTHON_BIN}" summarize_phase_results.py
fi
