#!/usr/bin/env bash
set -euo pipefail

EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${EXPERIMENT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python}"
SOURCE_TRACKER="${SOURCE_TRACKER:-phase-ByteTrack}"
TRACKER_NAME="${TRACKER_NAME:-phase-HIA-FTO}"
SPLITS="${SPLITS:-day night transition}"
RUN_PREPARE="${RUN_PREPARE:-1}"
RUN_SOURCE_TRACKING="${RUN_SOURCE_TRACKING:-0}"
RUN_HIA_TRACKING="${RUN_HIA_TRACKING:-1}"
RUN_EVAL="${RUN_EVAL:-1}"

CKPT="${CKPT:-${EXPERIMENT_DIR}/../../night-mot/weights/bytetrack/oinknight_yolox_x.pth.tar}"
DEVICE="${DEVICE:-gpu}"
FP16="${FP16:-1}"
TRACK_BUFFER="${TRACK_BUFFER:-30}"
TRACK_THRESH="${TRACK_THRESH:-0.5}"
MATCH_THRESH="${MATCH_THRESH:-0.8}"
TRACKEVAL_CORES="${TRACKEVAL_CORES:-8}"

HIA_DET_THRESH="${HIA_DET_THRESH:-0.45}"
HIA_NEW_TRACK_THRESH="${HIA_NEW_TRACK_THRESH:-0.75}"
HIA_HIGH_NEW_TRACK_THRESH="${HIA_HIGH_NEW_TRACK_THRESH:-0.90}"
HIA_MATCH_THRESH="${HIA_MATCH_THRESH:-0.48}"
HIA_TRACK_BUFFER="${HIA_TRACK_BUFFER:-30}"
HIA_TRANSITION_BUFFER_BOOST="${HIA_TRANSITION_BUFFER_BOOST:-0.2}"
HIA_COUNT_SLACK="${HIA_COUNT_SLACK:-0.0}"
HIA_MOTION_GATE="${HIA_MOTION_GATE:-0.16}"
HIA_RELATION_RADIUS="${HIA_RELATION_RADIUS:-0.18}"
HIA_RELATION_MOTION_WEIGHT="${HIA_RELATION_MOTION_WEIGHT:-0.10}"
HIA_INERTIA_WEIGHT="${HIA_INERTIA_WEIGHT:-0.25}"
HIA_MIN_ACTIVE_IOU="${HIA_MIN_ACTIVE_IOU:-0.005}"
HIA_MIN_LOST_IOU="${HIA_MIN_LOST_IOU:-0.0}"
HIA_ACTIVE_MOTION_GATE_COST="${HIA_ACTIVE_MOTION_GATE_COST:-0.78}"
HIA_LOST_MOTION_GATE_COST="${HIA_LOST_MOTION_GATE_COST:-1.05}"
HIA_TRANSITION_GATE_RELAX="${HIA_TRANSITION_GATE_RELAX:-0.18}"
HIA_RERANK_MARGIN="${HIA_RERANK_MARGIN:-0.06}"
HIA_PROTO_RERANK_WEIGHT="${HIA_PROTO_RERANK_WEIGHT:-0.12}"
HIA_HUB_RERANK_WEIGHT="${HIA_HUB_RERANK_WEIGHT:-0.04}"
HIA_RELATION_RERANK_WEIGHT="${HIA_RELATION_RERANK_WEIGHT:-0.02}"
HIA_MAX_RERANK_CANDIDATES="${HIA_MAX_RERANK_CANDIDATES:-3}"

if [[ "${RUN_PREPARE}" == "1" ]]; then
  "${PYTHON_BIN}" prepare_phase_dataset.py --overwrite --splits ${SPLITS}
fi

if [[ "${RUN_SOURCE_TRACKING}" == "1" ]]; then
  for split in ${SPLITS}; do
    args=(
      run_bytetrack_phase.py
      --split "${split}"
      --tracker-name "${SOURCE_TRACKER}"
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

if [[ "${RUN_HIA_TRACKING}" == "1" ]]; then
  for split in ${SPLITS}; do
    "${PYTHON_BIN}" run_hia_fto_phase.py \
      --split "${split}" \
      --tracker-name "${TRACKER_NAME}" \
      --source-tracker "${SOURCE_TRACKER}" \
      --det-thresh "${HIA_DET_THRESH}" \
      --new-track-thresh "${HIA_NEW_TRACK_THRESH}" \
      --high-new-track-thresh "${HIA_HIGH_NEW_TRACK_THRESH}" \
      --match-thresh "${HIA_MATCH_THRESH}" \
      --track-buffer "${HIA_TRACK_BUFFER}" \
      --transition-buffer-boost "${HIA_TRANSITION_BUFFER_BOOST}" \
      --count-slack "${HIA_COUNT_SLACK}" \
      --motion-gate "${HIA_MOTION_GATE}" \
      --relation-radius "${HIA_RELATION_RADIUS}" \
      --relation-motion-weight "${HIA_RELATION_MOTION_WEIGHT}" \
      --inertia-weight "${HIA_INERTIA_WEIGHT}" \
      --min-active-iou "${HIA_MIN_ACTIVE_IOU}" \
      --min-lost-iou "${HIA_MIN_LOST_IOU}" \
      --active-motion-gate-cost "${HIA_ACTIVE_MOTION_GATE_COST}" \
      --lost-motion-gate-cost "${HIA_LOST_MOTION_GATE_COST}" \
      --transition-gate-relax "${HIA_TRANSITION_GATE_RELAX}" \
      --rerank-margin "${HIA_RERANK_MARGIN}" \
      --proto-rerank-weight "${HIA_PROTO_RERANK_WEIGHT}" \
      --hub-rerank-weight "${HIA_HUB_RERANK_WEIGHT}" \
      --relation-rerank-weight "${HIA_RELATION_RERANK_WEIGHT}" \
      --max-rerank-candidates "${HIA_MAX_RERANK_CANDIDATES}" \
      --overwrite
  done
fi

if [[ "${RUN_EVAL}" == "1" ]]; then
  "${PYTHON_BIN}" evaluate_phase_splits.py \
    --trackers "${SOURCE_TRACKER}" "${TRACKER_NAME}" \
    --splits ${SPLITS} \
    --overwrite-layout \
    --parallel \
    --num-parallel-cores "${TRACKEVAL_CORES}"
  "${PYTHON_BIN}" summarize_phase_results.py
fi
