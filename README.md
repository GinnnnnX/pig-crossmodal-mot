# Pig Cross-Modal MOT

Reproducible multi-object tracking baselines for pigs across RGB, NIR, day,
night, and transition conditions. The repository keeps source code, datasets,
weights, and experiment outputs strictly separate so it can be safely used as
a GitHub project and developed locally in PyCharm while running on `pig-gpu`.

## Included baselines

| Baseline | Detector | Association implementation | Intended use |
| --- | --- | --- | --- |
| ByteTrack | YOLO | BoxMOT | motion-first standard baseline |
| BoT-SORT | YOLO | BoxMOT | camera motion / appearance-aware baseline |
| DeepSORT | YOLO | deep-sort-realtime | classical appearance baseline |
| OC-SORT | YOLO | BoxMOT | observation-centric motion baseline |
| StrongSORT | YOLO | BoxMOT | strong appearance baseline |
| DeepOCSORT | YOLO | BoxMOT | motion and appearance baseline |

The detector is deliberately decoupled from the trackers. Use a generic YOLO
weight only for pipeline smoke tests. For a real pig benchmark, point
`--weights` to a pig detector trained on the supplied data.

## Repository layout

```text
src/pigmot/                 reusable CLI, dataset adapter, trackers, evaluation
configs/                    versioned examples and baseline defaults
data/                       reserved location only; actual data is ignored
weights/                    local or server weights only; ignored
outputs/                    MOTChallenge predictions and evaluations; ignored
legacy/                     source-only snapshot of prior transition research
scripts/                    local setup, server setup, and Git-safe sync
```

Existing folders under `G:\PyProject_Pig` are not inputs to this project and
are never moved or edited by the setup scripts.

## Data contract

The first adapter expects either a video, an image directory, one MOTChallenge
sequence, or a root containing MOTChallenge sequences:

```text
<dataset_root>/
  test/
    sequence_001/
      img1/000001.jpg
      gt/gt.txt                 # required only for evaluation
      seqinfo.ini               # recommended
```

Prediction files use the standard 10-column MOTChallenge format. See
[`docs/DATA_CONTRACT.md`](docs/DATA_CONTRACT.md) before wiring in a new data
source. Dataset-specific conversion belongs in `src/pigmot/dataset.py`, never
in a tracker implementation.

## Local PyCharm setup

Run once in PowerShell:

```powershell
cd G:\PyProject_Pig\pig-crossmodal-mot
powershell -ExecutionPolicy Bypass -File .\scripts\setup_local.ps1 -InstallTorch
```

Open this repository root in PyCharm and select
`.venv\Scripts\python.exe` as the project interpreter. The package is installed
editable, so source edits take effect immediately.

## Server setup

The server checkout is `/home/pig/projects/pig-crossmodal-mot`.

```powershell
cd G:\PyProject_Pig\pig-crossmodal-mot
.\scripts\sync_to_server.ps1
ssh pig-gpu "source /home/pig/miniconda3/etc/profile.d/conda.sh; cd /home/pig/projects/pig-crossmodal-mot; bash scripts/bootstrap_server_env.sh"
```

The bootstrap creates a dedicated `pigmot` Conda environment by cloning the
existing GPU-ready `pig` environment once. It then verifies CUDA PyTorch and
installs tracker and evaluation dependencies without changing the shared
environment or downloading a dataset. Public detector/ReID weights are
downloaded only on first use or by the optional smoke test.

## Run a baseline

```bash
pigmot list-baselines

pigmot track \
  --source /home/pig/data/pig_mot/test \
  --tracker bytetrack \
  --weights /home/pig/projects/pig-crossmodal-mot/weights/pig_detector.pt \
  --output outputs/tracks \
  --device 0
```

For a COCO smoke test, use `--weights yolo11n.pt --classes 19`. For a custom
single-class pig detector, use its own class index, commonly `--classes 0`.

```bash
pigmot track --source /path/to/test --tracker deepsort --weights pig_detector.pt --classes 0
pigmot track --source /path/to/test --tracker ocsort --weights pig_detector.pt --classes 0
pigmot track --source /path/to/test --tracker strongsort --weights pig_detector.pt --classes 0 --reid-weights weights/reid/lmbn_n_duke.pt
```

## Evaluate

Run all trackers first, then evaluate their prediction folders against a MOT
test split:

```bash
pigmot evaluate \
  --dataset-root /home/pig/data/pig_mot \
  --prediction-root outputs/tracks \
  --split test \
  --trackers bytetrack botsort deepsort ocsort strongsort deepocsort
```

The compact CSV reports HOTA, DetA, AssA, MOTA, IDF1, FP, FN, IDSW, and Frag.
Compare association and detection metrics together; an ID-switch reduction
alone can hide missed detections.

## Quality checks

```bash
pigmot doctor
pytest
ruff check src tests
```

## Legacy research

`legacy/day_night_transition_eval/` preserves the prior phase-specific
ByteTrack, DeepSORT, FTO-SORT, and HIA-FTO source scripts. It is intentionally
isolated: it contains no copied data, weights, results, or third-party source
trees, and its historical absolute paths must be updated before rerunning.
