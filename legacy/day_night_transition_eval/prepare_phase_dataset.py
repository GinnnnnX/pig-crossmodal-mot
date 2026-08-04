#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path


EXPERIMENT_DIR = Path(__file__).resolve().parent
CODE_DIR = EXPERIMENT_DIR.parents[1]
REPO_DIR = CODE_DIR.parent
NIGHT_MOT_SCRIPTS = CODE_DIR / "night-mot" / "scripts"
sys.path.insert(0, str(NIGHT_MOT_SCRIPTS))

from prepare_night_dataset import (  # noqa: E402
    apply_mask,
    annotation_to_mot,
    build_fps_video,
    extract_frames,
    find_mask_dir,
    write_seqinfo,
)


DEFAULT_OLINK_ROOT = REPO_DIR / "Olink"
DEFAULT_OUT_DIR = EXPERIMENT_DIR / "data" / "phase_mot_dataset"

DEFAULT_PHASE_SPLIT = {
    "day": ["C1D-1", "C1D-2", "C1D-3", "C2D-1", "C2D-2"],
    "night": ["C1N-1", "C1N-2", "C1N-3", "C2N-1", "C2N-2", "C2N-3", "C2N-4"],
    "transition": ["C1DN-1", "C1ND-1", "C2DN-1", "C2ND-1"],
    "day_to_night": ["C1DN-1", "C2DN-1"],
    "night_to_day": ["C1ND-1", "C2ND-1"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build independent OinkTrack MOT phase splits for day/night/transition evaluation."
    )
    parser.add_argument("--olink-root", type=Path, default=DEFAULT_OLINK_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--fps", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--split-json",
        type=Path,
        default=None,
        help="Optional JSON split file. Defaults to OinkTrack day/night/transition phase splits.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["day", "night", "transition"],
        help="Phase splits to build. Add day_to_night/night_to_day for directional transition checks.",
    )
    return parser.parse_args()


def load_split(path: Path | None) -> dict[str, list[str]]:
    if path is None:
        return {key: list(value) for key, value in DEFAULT_PHASE_SPLIT.items()}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {key: list(value) for key, value in data.items()}


def select_splits(split: dict[str, list[str]], names: list[str]) -> dict[str, list[str]]:
    missing = sorted(set(names) - set(split))
    if missing:
        raise KeyError(f"Unknown split(s): {', '.join(missing)}")
    return {name: split[name] for name in names}


def discover_sequences(olink_root: Path, expected_names: set[str]) -> dict[str, Path]:
    seqs: dict[str, Path] = {}
    for seq_name in sorted(expected_names):
        candidates = [olink_root / seq_name]
        candidates.extend(
            container / seq_name
            for container in sorted(olink_root.glob(f"{seq_name}-*"))
            if container.is_dir()
        )
        candidates.extend(path for path in sorted(olink_root.glob(f"*/{seq_name}")) if path.is_dir())
        for candidate in candidates:
            if (candidate / "annotation.json").exists() and (candidate / "raw_videos").exists():
                seqs[seq_name] = candidate
                break
    return seqs


def convert_sequence(
    seq_name: str,
    seq_dir: Path,
    split_name: str,
    out_dir: Path,
    mask_dir: Path,
    fps: int,
    overwrite: bool,
) -> None:
    dst_seq = out_dir / split_name / seq_name
    if dst_seq.exists():
        if overwrite:
            shutil.rmtree(dst_seq)
        else:
            print(f"skip existing: {dst_seq}")
            return

    with tempfile.TemporaryDirectory() as temp_root:
        video = build_fps_video(seq_dir / "raw_videos", Path(temp_root), fps)
        if video is None:
            raise RuntimeError(f"{seq_name}: no video produced")
        extract_frames(video, dst_seq / "img1", fps)

    mask_name = "C1_mask.png" if seq_name.startswith("C1") else "C2_mask.png"
    apply_mask(dst_seq / "img1", mask_dir / mask_name)
    annotation_to_mot(seq_dir / "annotation.json", dst_seq / "gt" / "gt.txt")
    write_seqinfo(dst_seq, fps)


def write_seqmaps(out_dir: Path, split: dict[str, list[str]]) -> None:
    for split_name, sequences in split.items():
        (out_dir / f"{split_name}_seqmap.txt").write_text(
            "name\n" + "\n".join(sequences) + "\n",
            encoding="utf-8",
        )


def main() -> int:
    args = parse_args()
    olink_root = args.olink_root.resolve()
    out_dir = args.out_dir.resolve()
    split = select_splits(load_split(args.split_json), args.splits)

    expected = {seq for seqs in split.values() for seq in seqs}
    discovered = discover_sequences(olink_root, expected)
    missing = sorted(expected - set(discovered))

    print(f"raw root: {olink_root}")
    print(f"output:   {out_dir}")
    print("phase splits:")
    for split_name, sequences in split.items():
        print(f"  {split_name}: {', '.join(sequences)}")

    if missing:
        print("missing expected sequences:")
        for seq in missing:
            print(f"  {seq}")
        return 2

    if args.dry_run:
        return 0

    if not shutil.which("ffmpeg"):
        print("ffmpeg is required and was not found in PATH")
        return 2

    mask_dir = find_mask_dir(olink_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_name, sequences in split.items():
        for seq_name in sequences:
            print(f"convert {seq_name} -> {split_name}")
            convert_sequence(
                seq_name=seq_name,
                seq_dir=discovered[seq_name],
                split_name=split_name,
                out_dir=out_dir,
                mask_dir=mask_dir,
                fps=args.fps,
                overwrite=args.overwrite,
            )

    write_seqmaps(out_dir, split)
    (out_dir / "phase_manifest.json").write_text(
        json.dumps(
            {
                "olink_root": str(olink_root),
                "out_dir": str(out_dir),
                "fps": args.fps,
                "split": split,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
