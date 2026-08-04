#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = EXPERIMENT_DIR / "data" / "phase_mot_dataset"
DEFAULT_PRED_ROOT = EXPERIMENT_DIR / "runs" / "predictions"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy existing MOTChallenge tracker outputs into this phase experiment layout."
    )
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--tracker", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--pred-root", type=Path, default=DEFAULT_PRED_ROOT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_seqmap(dataset_dir: Path, split: str) -> list[str]:
    seqmap = dataset_dir / f"{split}_seqmap.txt"
    if not seqmap.exists():
        raise FileNotFoundError(f"Missing seqmap: {seqmap}")
    lines = [line.strip() for line in seqmap.read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line and line != "name"]


def main() -> int:
    args = parse_args()
    source_dir = args.source_dir.resolve()
    out_dir = args.pred_root.resolve() / args.tracker / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    missing: list[Path] = []
    for seq in read_seqmap(args.dataset_dir.resolve(), args.split):
        src = source_dir / f"{seq}.txt"
        dst = out_dir / f"{seq}.txt"
        if not src.exists():
            missing.append(src)
            continue
        if dst.exists() and not args.overwrite:
            raise FileExistsError(f"Prediction already exists: {dst}; pass --overwrite.")
        shutil.copy2(src, dst)
        print(f"{src} -> {dst}")

    if missing:
        print("missing tracker outputs:")
        for path in missing:
            print(f"  {path}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
