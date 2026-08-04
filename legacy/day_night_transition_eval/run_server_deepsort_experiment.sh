#!/usr/bin/env bash
set -euo pipefail

cd /home/pig/projects/PyProject_Pig/code/experiments/day_night_transition_eval

source /home/pig/miniconda3/etc/profile.d/conda.sh
conda activate pig

DEEPSORT_MODEL="${DEEPSORT_MODEL:-/home/pig/projects/PyProject_Pig/code/night-mot/weights/deepsort/mars-small128.pb}"

python run_deepsort_phase.py --split day --reid-model "${DEEPSORT_MODEL}" --overwrite
python run_deepsort_phase.py --split night --reid-model "${DEEPSORT_MODEL}" --overwrite
python run_deepsort_phase.py --split transition --reid-model "${DEEPSORT_MODEL}" --overwrite

python evaluate_phase_splits.py \
  --trackers phase-ByteTrack phase-DeepSORT \
  --splits day night transition \
  --overwrite-layout
