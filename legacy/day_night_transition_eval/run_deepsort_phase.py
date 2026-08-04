#!/usr/bin/env python3
"""Run official DeepSORT on phase-split OinkTrack detections."""

from __future__ import annotations

import argparse
import configparser
import csv
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


EXPERIMENT_DIR = Path(__file__).resolve().parent
CODE_DIR = EXPERIMENT_DIR.parents[1]
DEFAULT_DATASET_DIR = EXPERIMENT_DIR / "data" / "phase_mot_dataset"
DEFAULT_PRED_ROOT = EXPERIMENT_DIR / "runs" / "predictions"
DEFAULT_DETECTION_ROOT = EXPERIMENT_DIR / "runs" / "detections" / "phase-ByteTrack"
DEFAULT_FEATURE_ROOT = EXPERIMENT_DIR / "runs" / "deepsort_features" / "phase-ByteTrack"
DEFAULT_DEEPSORT_ROOT = CODE_DIR / "night-mot" / "external" / "deep_sort"
DEFAULT_REID_MODEL = CODE_DIR / "night-mot" / "weights" / "deepsort" / "mars-small128.pb"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run official DeepSORT using existing phase-ByteTrack detections."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--split", default="transition")
    parser.add_argument("--tracker-name", default="phase-DeepSORT")
    parser.add_argument("--pred-root", type=Path, default=DEFAULT_PRED_ROOT)
    parser.add_argument("--detection-root", type=Path, default=DEFAULT_DETECTION_ROOT)
    parser.add_argument("--feature-root", type=Path, default=DEFAULT_FEATURE_ROOT)
    parser.add_argument("--deepsort-root", type=Path, default=DEFAULT_DEEPSORT_ROOT)
    parser.add_argument("--reid-model", type=Path, default=DEFAULT_REID_MODEL)
    parser.add_argument("--seqs", nargs="+", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--min-confidence", type=float, default=0.3)
    parser.add_argument("--nms-max-overlap", type=float, default=1.0)
    parser.add_argument("--max-cosine-distance", type=float, default=0.2)
    parser.add_argument("--nn-budget", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_seqmap(dataset_dir: Path, split: str) -> list[str]:
    seqmap = dataset_dir / f"{split}_seqmap.txt"
    if not seqmap.exists():
        raise FileNotFoundError(f"Missing seqmap: {seqmap}")
    return [
        line.strip()
        for line in seqmap.read_text(encoding="utf-8").splitlines()
        if line.strip() and line.strip() != "name"
    ]


def image_files(seq_dir: Path) -> dict[int, Path]:
    parser = configparser.ConfigParser()
    parser.read(seq_dir / "seqinfo.ini", encoding="utf-8")
    extension = parser.get("Sequence", "imExt", fallback=".jpg")
    files = sorted((seq_dir / "img1").glob(f"*{extension}"))
    if not files:
        files = sorted((seq_dir / "img1").glob("*.jpg")) + sorted(
            (seq_dir / "img1").glob("*.png")
        )
    if not files:
        raise FileNotFoundError(f"No images found under {seq_dir / 'img1'}")
    return {int(path.stem): path for path in files}


def read_mot_detections(path: Path) -> dict[int, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Missing detector output: {path}")
    by_frame: dict[int, list[list[float]]] = defaultdict(list)
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if len(row) < 7:
                continue
            frame_id = int(float(row[0]))
            x, y, width, height, confidence = map(float, row[2:7])
            if width > 0 and height > 0:
                by_frame[frame_id].append(
                    [frame_id, -1.0, x, y, width, height, confidence, -1.0, -1.0, -1.0]
                )
    return {
        frame_id: np.asarray(rows, dtype=np.float32)
        for frame_id, rows in by_frame.items()
    }


def import_box_encoder(deepsort_root: Path):
    if not (deepsort_root / "tools" / "generate_detections.py").exists():
        raise FileNotFoundError(f"Missing official DeepSORT checkout: {deepsort_root}")
    sys.path.insert(0, str(deepsort_root.resolve()))
    try:
        from tools.generate_detections import create_box_encoder
    except Exception as exc:
        raise RuntimeError(
            "Unable to import official DeepSORT feature generation. "
            "Install the TensorFlow dependencies from external/deep_sort/requirements-gpu.txt."
        ) from exc
    return create_box_encoder


def write_features(
    detections: dict[int, np.ndarray],
    frames: dict[int, Path],
    encoder,
    output_path: Path,
) -> None:
    rows_out: list[np.ndarray] = []
    for frame_id in sorted(detections):
        image_path = frames.get(frame_id)
        if image_path is None:
            raise FileNotFoundError(f"No image for frame {frame_id}")
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"Failed to read image: {image_path}")
        rows = detections[frame_id]
        features = encoder(image, rows[:, 2:6].copy())
        rows_out.extend(np.r_[(row, feature)] for row, feature in zip(rows, features))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output = np.asarray(rows_out, dtype=np.float32)
    if output.size == 0:
        output = np.empty((0, 138), dtype=np.float32)
    np.save(output_path, output, allow_pickle=False)


def run_sequence(args: argparse.Namespace, seq: str, encoder) -> None:
    seq_dir = args.dataset_dir / args.split / seq
    feature_path = args.feature_root / args.split / f"{seq}.npy"
    output_path = args.pred_root / args.tracker_name / args.split / f"{seq}.txt"
    if output_path.exists() and not args.overwrite:
        print(f"skip existing: {output_path}")
        return

    detections = read_mot_detections(
        args.detection_root / args.split / seq / "det" / "det.txt"
    )
    write_features(detections, image_files(seq_dir), encoder, feature_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "deep_sort_app.py",
        "--sequence_dir",
        str(seq_dir),
        "--detection_file",
        str(feature_path),
        "--output_file",
        str(output_path),
        "--min_confidence",
        str(args.min_confidence),
        "--nms_max_overlap",
        str(args.nms_max_overlap),
        "--max_cosine_distance",
        str(args.max_cosine_distance),
        "--nn_budget",
        str(args.nn_budget),
        "--display",
        "False",
    ]
    subprocess.run(command, cwd=args.deepsort_root, check=True)
    print(f"{seq}: {output_path}")


def main() -> int:
    args = parse_args()
    for field in [
        "dataset_dir",
        "pred_root",
        "detection_root",
        "feature_root",
        "deepsort_root",
        "reid_model",
    ]:
        setattr(args, field, getattr(args, field).resolve())
    if not args.reid_model.exists():
        raise FileNotFoundError(
            f"Missing DeepSORT MARS ReID model: {args.reid_model}\n"
            "Place mars-small128.pb there before running this baseline."
        )

    create_box_encoder = import_box_encoder(args.deepsort_root)
    encoder = create_box_encoder(str(args.reid_model), batch_size=args.batch_size)
    seqs = args.seqs or read_seqmap(args.dataset_dir, args.split)
    print(f"split: {args.split}")
    print(f"tracker: {args.tracker_name}")
    print(f"sequences: {', '.join(seqs)}")
    for seq in seqs:
        run_sequence(args, seq, encoder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
