# Day/Night/Transition MOT Evaluation

This folder is an isolated experiment. It does not modify the existing `night-mot` baseline workflow.

Goal: evaluate the same tracker separately on OinkTrack day, night, and day-night transition sequences to answer whether the largest degradation comes from night itself or from the transition period.

## Server One-Shot Run

On the server, from the experiment folder:

```bash
cd /home/pig/projects/PyProject_Pig/code/experiments/day_night_transition_eval
source /home/pig/miniconda3/etc/profile.d/conda.sh
conda activate pig

CKPT=/home/pig/projects/PyProject_Pig/code/night-mot/weights/bytetrack/oinknight_yolox_x.pth.tar \
bash run_server_phase_experiment.sh
```

Default behavior:

- builds the independent phase dataset;
- runs the same ByteTrack checkpoint on `day`, `night`, and `transition`;
- evaluates with TrackEval;
- writes a comparison CSV with day-to-night and day-to-transition drops.

To evaluate existing predictions without rerunning tracking:

```bash
RUN_PREPARE=0 RUN_TRACKING=0 bash run_server_phase_experiment.sh
```

## HIA-FTO Association Experiment

`HIA-FTO` is a lightweight plug-in tracker for testing the proposed hub-guided inertial association idea. It reuses saved detector outputs from `phase-ByteTrack` and only changes the association / track-management logic.

Implemented components:

- shared hub state from crop appearance, box geometry, and local pig-group relation;
- adaptive association weights for IoU, motion, direction, appearance, hub, and relation cues;
- inertia prediction with velocity and acceleration;
- transition-stage partial freezing for RGB/NIR/shared prototype updates;
- FTO-style count-aware new-track suppression and longer transition retention.

On the server, after `phase-ByteTrack` detections already exist:

```bash
cd /home/pig/projects/PyProject_Pig/code/experiments/day_night_transition_eval
source /home/pig/miniconda3/etc/profile.d/conda.sh
conda activate pig

RUN_PREPARE=0 RUN_SOURCE_TRACKING=0 bash run_server_hia_fto_experiment.sh
```

If detections do not exist yet, run source ByteTrack first:

```bash
CKPT=/home/pig/projects/PyProject_Pig/code/night-mot/weights/bytetrack/oinknight_yolox_x.pth.tar \
RUN_SOURCE_TRACKING=1 bash run_server_hia_fto_experiment.sh
```

Quick transition-only test:

```bash
RUN_PREPARE=0 RUN_SOURCE_TRACKING=0 SPLITS="transition" bash run_server_hia_fto_experiment.sh
```

Useful knobs:

```bash
HIA_MATCH_THRESH=0.72
HIA_TRACK_BUFFER=30
HIA_TRANSITION_BUFFER_BOOST=1.0
HIA_COUNT_SLACK=2.0
HIA_INERTIA_WEIGHT=0.50
HIA_RELATION_MOTION_WEIGHT=0.35
HIA_RELATION_RADIUS=0.18
```

Outputs:

```text
runs/predictions/phase-HIA-FTO/<split>/<seq>.txt
runs/predictions/phase-HIA-FTO/<split>/hia_fto_run_summary.json
```

Evaluate against the ByteTrack baseline:

```bash
python evaluate_phase_splits.py --trackers phase-ByteTrack phase-HIA-FTO --splits day night transition --overwrite-layout
python summarize_phase_results.py
```

## 1. Build Phase Splits

```powershell
cd G:\PyProject_Pig\code\experiments\day_night_transition_eval
python .\prepare_phase_dataset.py --dry-run
python .\prepare_phase_dataset.py --overwrite
```

Default splits:

- `day`: `C1D-1`, `C1D-2`, `C1D-3`, `C2D-1`, `C2D-2`
- `night`: `C1N-1`, `C1N-2`, `C1N-3`, `C2N-1`, `C2N-2`, `C2N-3`, `C2N-4`
- `transition`: `C1DN-1`, `C1ND-1`, `C2DN-1`, `C2ND-1`

Optional directional transition check:

```powershell
python .\prepare_phase_dataset.py --splits day_to_night night_to_day --overwrite
```

## 2. Produce Tracker Predictions

Prediction layout expected by the evaluator:

```text
runs/predictions/<tracker>/<split>/<seq>.txt
```

Each file must use MOTChallenge format:

```text
frame,id,bb_left,bb_top,bb_width,bb_height,conf,-1,-1,-1
```

For ByteTrack, after placing an OinkTrack/OinkNight-compatible checkpoint at
`G:\PyProject_Pig\code\night-mot\weights\bytetrack\oinknight_yolox_x.pth.tar`,
run:

```powershell
python .\run_bytetrack_phase.py --split day --overwrite
python .\run_bytetrack_phase.py --split night --overwrite
python .\run_bytetrack_phase.py --split transition --overwrite
```

Do not use the generic COCO `yolox_x.pth` checkpoint as the result model; it is only a pretraining weight and is not a trained pig detector.

If predictions already exist elsewhere on the server, copy them into this experiment layout:

```bash
python collect_phase_predictions.py --source-dir /path/to/day_txts --tracker phase-ByteTrack --split day --overwrite
python collect_phase_predictions.py --source-dir /path/to/night_txts --tracker phase-ByteTrack --split night --overwrite
python collect_phase_predictions.py --source-dir /path/to/transition_txts --tracker phase-ByteTrack --split transition --overwrite
```

## 3. Evaluate Splits

```powershell
python .\evaluate_phase_splits.py --trackers phase-ByteTrack --overwrite-layout
```

Outputs:

- `runs/trackeval_results/OinkPhase-day_compact_summary.csv`
- `runs/trackeval_results/OinkPhase-night_compact_summary.csv`
- `runs/trackeval_results/OinkPhase-transition_compact_summary.csv`
- `runs/trackeval_results/OinkPhase_phase_comparison.csv`
- `runs/trackeval_results/OinkPhase_phase_interpretation.md`

Main interpretation:

- `day_to_night_drop_HOTA`, `day_to_night_drop_IDF1`, `day_to_night_drop_MOTA`: night degradation relative to day.
- `day_to_transition_drop_HOTA`, `day_to_transition_drop_IDF1`, `day_to_transition_drop_MOTA`: transition degradation relative to day.
- If transition drop is larger than night drop, the modality switching period is the sharper failure point.
- If night drop is larger or similar, the main problem is sustained NIR/night perception degradation.
- `FP`, `FN`, `IDSW`, and `Frag` are raw error counts. Use them for error decomposition, but compare the main degradation with HOTA/MOTA/IDF1 because the phase splits have different lengths.
