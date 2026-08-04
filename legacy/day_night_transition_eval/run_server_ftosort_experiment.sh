#!/usr/bin/env bash
set -euo pipefail

cd /home/pig/projects/PyProject_Pig/code/experiments/day_night_transition_eval

source /home/pig/miniconda3/etc/profile.d/conda.sh
conda activate pig

python run_ftosort_phase.py --split day --overwrite
python run_ftosort_phase.py --split night --overwrite
python run_ftosort_phase.py --split transition --overwrite

python evaluate_phase_splits.py \
  --trackers phase-ByteTrack phase-FTO-SORT \
  --splits day night transition \
  --overwrite-layout
