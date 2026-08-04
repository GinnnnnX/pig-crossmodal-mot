#!/usr/bin/env python3
from __future__ import annotations

import argparse
import configparser
import csv
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


EXPERIMENT_DIR = Path(__file__).resolve().parent
CODE_DIR = EXPERIMENT_DIR.parents[1]
DEFAULT_DATASET_DIR = EXPERIMENT_DIR / "data" / "phase_mot_dataset"
DEFAULT_PRED_ROOT = EXPERIMENT_DIR / "runs" / "predictions"
DEFAULT_DET_ROOT = EXPERIMENT_DIR / "runs" / "detections" / "phase-ByteTrack"
DEFAULT_FTOSORT_ROOT = CODE_DIR / "night-mot" / "external" / "FTO-SORT"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the official FTO-SORT tracker class on the phase-split OinkTrack "
            "dataset, using existing MOT-format detector outputs."
        )
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--split", default="transition")
    parser.add_argument("--tracker-name", default="phase-FTO-SORT")
    parser.add_argument("--pred-root", type=Path, default=DEFAULT_PRED_ROOT)
    parser.add_argument("--detection-root", type=Path, default=DEFAULT_DET_ROOT)
    parser.add_argument("--ftosort-root", type=Path, default=DEFAULT_FTOSORT_ROOT)
    parser.add_argument("--seqs", nargs="+", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--no-official-first-frame-warmup",
        action="store_false",
        dest="official_first_frame_warmup",
        help="Disable the extra first-frame updates used by official track_txt.py.",
    )
    parser.set_defaults(official_first_frame_warmup=True)
    return parser.parse_args()


def read_seqmap(dataset_dir: Path, split: str) -> list[str]:
    seqmap = dataset_dir / f"{split}_seqmap.txt"
    if not seqmap.exists():
        raise FileNotFoundError(f"Missing seqmap: {seqmap}")
    lines = [line.strip() for line in seqmap.read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line and line != "name"]


def read_seqinfo(seq_dir: Path) -> tuple[int, str]:
    seqinfo = seq_dir / "seqinfo.ini"
    if not seqinfo.exists():
        return 30, ".jpg"
    parser = configparser.ConfigParser()
    parser.read(seqinfo, encoding="utf-8")
    section = parser["Sequence"]
    fps = section.getint("frameRate", fallback=30)
    ext = section.get("imExt", fallback=".jpg")
    return fps, ext


def load_mot_detections(det_file: Path) -> dict[int, np.ndarray]:
    if not det_file.exists():
        raise FileNotFoundError(f"Missing detections: {det_file}")

    by_frame: dict[int, list[list[float]]] = defaultdict(list)
    with det_file.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if len(row) < 7:
                continue
            frame = int(float(row[0]))
            x = float(row[2])
            y = float(row[3])
            w = float(row[4])
            h = float(row[5])
            conf = float(row[6])
            if w <= 0 or h <= 0:
                continue
            # Official FTOSORT.update expects N x [x1, y1, x2, y2, conf, cls].
            by_frame[frame].append([x, y, x + w, y + h, conf, 0.0])

    return {
        frame: np.asarray(dets, dtype=np.float32)
        for frame, dets in by_frame.items()
    }


def import_ftosort(ftosort_root: Path):
    if not (ftosort_root / "boxmot" / "trackers" / "ftosort" / "fto_sort.py").exists():
        raise FileNotFoundError(f"Missing official FTO-SORT checkout: {ftosort_root}")
    sys.path.insert(0, str(ftosort_root))
    from boxmot import FTOSORT  # noqa: WPS433

    return FTOSORT


def write_results(path: Path, rows: list[list[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        for row in rows:
            handle.write(
                f"{int(row[0])},{int(row[1])},"
                f"{float(row[2]):.2f},{float(row[3]):.2f},"
                f"{float(row[4]):.2f},{float(row[5]):.2f},"
                f"{float(row[6]):.4f},-1,-1,-1\n"
            )


def run_sequence(args: argparse.Namespace, seq: str, FTOSORT) -> Path:
    seq_dir = args.dataset_dir / args.split / seq
    img_dir = seq_dir / "img1"
    det_file = args.detection_root / args.split / seq / "det" / "det.txt"
    output_file = args.pred_root / args.tracker_name / args.split / f"{seq}.txt"

    if output_file.exists() and not args.overwrite:
        print(f"skip existing: {output_file}")
        return output_file

    fps, ext = read_seqinfo(seq_dir)
    image_files = sorted(img_dir.glob(f"*{ext}"))
    if not image_files:
        image_files = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    if not image_files:
        raise FileNotFoundError(f"No images found in {img_dir}")

    detections_by_frame = load_mot_detections(det_file)
    tracker = FTOSORT(
        reid_weights=Path("weights/MSMT17/osnet_x0_25_msmt17.pt"),
        with_reid=False,
        frame_rate=fps,
    )

    tracking_rows: list[list[float]] = []
    empty_dets = np.empty((0, 6), dtype=np.float32)

    for frame_index, image_file in enumerate(image_files):
        frame_id = int(image_file.stem)
        img = cv2.imread(str(image_file))
        if img is None:
            raise RuntimeError(f"Failed to read image: {image_file}")
        dets = detections_by_frame.get(frame_id, empty_dets)

        if frame_index == 0 and args.official_first_frame_warmup and dets.size > 0:
            # Official track_txt.py updates the first frame three extra times
            # before the normal update so save_txts emits first-frame tracks.
            tracker.update(dets, img)
            tracker.update(dets, img)
            tracker.update(dets, img)

        tracker.update(dets, img)
        tracking_rows.extend(tracker.save_txts(frame_index))

    write_results(output_file, tracking_rows)
    print(f"{seq}: {len(tracking_rows)} rows -> {output_file}")
    return output_file


def main() -> int:
    args = parse_args()
    args.dataset_dir = args.dataset_dir.resolve()
    args.pred_root = args.pred_root.resolve()
    args.detection_root = args.detection_root.resolve()
    args.ftosort_root = args.ftosort_root.resolve()

    FTOSORT = import_ftosort(args.ftosort_root)
    seqs = args.seqs if args.seqs else read_seqmap(args.dataset_dir, args.split)
    print(f"split: {args.split}")
    print(f"tracker: {args.tracker_name}")
    print(f"official ftosort: {args.ftosort_root}")
    print(f"detections: {args.detection_root}")
    print(f"sequences: {', '.join(seqs)}")

    for seq in seqs:
        run_sequence(args, seq, FTOSORT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
