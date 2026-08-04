#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path


EXPERIMENT_DIR = Path(__file__).resolve().parent
CODE_DIR = EXPERIMENT_DIR.parents[1]
NIGHT_MOT_DIR = CODE_DIR / "night-mot"
TRACKER_SCRIPTS = NIGHT_MOT_DIR / "scripts" / "trackers"
sys.path.insert(0, str(TRACKER_SCRIPTS))

import run_bytetrack as bytetrack_runner  # noqa: E402


DEFAULT_DATASET_DIR = EXPERIMENT_DIR / "data" / "phase_mot_dataset"
DEFAULT_PRED_ROOT = EXPERIMENT_DIR / "runs" / "predictions"
DEFAULT_DET_ROOT = EXPERIMENT_DIR / "runs" / "detections"
DEFAULT_BYTETRACK_ROOT = NIGHT_MOT_DIR / "external" / "ByteTrack"
DEFAULT_EXP_FILE = NIGHT_MOT_DIR / "configs" / "bytetrack_oinknight_exp.py"
DEFAULT_CKPT = NIGHT_MOT_DIR / "weights" / "bytetrack" / "oinknight_yolox_x.pth.tar"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the existing ByteTrack wrapper on independent phase splits."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--split", default="transition")
    parser.add_argument("--tracker-name", default="phase-ByteTrack")
    parser.add_argument("--pred-root", type=Path, default=DEFAULT_PRED_ROOT)
    parser.add_argument("--detection-root", type=Path, default=DEFAULT_DET_ROOT)
    parser.add_argument("--bytetrack-root", type=Path, default=DEFAULT_BYTETRACK_ROOT)
    parser.add_argument("--exp-file", type=Path, default=DEFAULT_EXP_FILE)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--fuse", action="store_true")
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--nms", type=float, default=None)
    parser.add_argument("--tsize", type=int, default=None)
    parser.add_argument("--track-thresh", type=float, default=0.5)
    parser.add_argument("--track-buffer", type=int, default=30)
    parser.add_argument("--match-thresh", type=float, default=0.8)
    parser.add_argument("--aspect-ratio-thresh", type=float, default=100.0)
    parser.add_argument("--min-box-area", type=float, default=10.0)
    parser.add_argument("--fps", type=int, default=1)
    parser.add_argument("--seqs", nargs="+", default=None)
    parser.add_argument("--save-detections", action="store_true", default=True)
    parser.add_argument("--no-save-detections", action="store_false", dest="save_detections")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.dataset_dir = args.dataset_dir.resolve()
    args.output_dir = (args.pred_root.resolve() / args.tracker_name / args.split).resolve()
    args.detection_dir = (args.detection_root.resolve() / args.tracker_name / args.split).resolve()

    official = bytetrack_runner.ensure_official_imports(args.bytetrack_root.resolve())
    _cv2, torch, _preproc, get_exp, _BYTETracker, fuse_model, _postprocess = official
    exp, model, device = bytetrack_runner.load_model(args, torch, get_exp, fuse_model)
    seqs = args.seqs if args.seqs else bytetrack_runner.read_seqmap(args.dataset_dir, args.split)
    print(f"split: {args.split}")
    print(f"tracker: {args.tracker_name}")
    print(f"sequences: {', '.join(seqs)}")
    for seq in seqs:
        bytetrack_runner.run_sequence(args, seq, official, exp, model, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
