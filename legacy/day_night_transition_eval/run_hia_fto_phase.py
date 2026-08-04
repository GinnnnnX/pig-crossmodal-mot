#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from hia_fto_tracker import HiaFtoConfig, run_hia_fto_sequence


EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = EXPERIMENT_DIR / "data" / "phase_mot_dataset"
DEFAULT_PRED_ROOT = EXPERIMENT_DIR / "runs" / "predictions"
DEFAULT_DET_ROOT = EXPERIMENT_DIR / "runs" / "detections"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run HIA-FTO on saved detector outputs. This is a lightweight "
            "association experiment and does not rerun the detector."
        )
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--split", default="transition")
    parser.add_argument("--tracker-name", default="phase-HIA-FTO")
    parser.add_argument("--source-tracker", default="phase-ByteTrack")
    parser.add_argument("--pred-root", type=Path, default=DEFAULT_PRED_ROOT)
    parser.add_argument("--detection-root", type=Path, default=DEFAULT_DET_ROOT)
    parser.add_argument("--seqs", nargs="+", default=None)
    parser.add_argument("--det-thresh", type=float, default=0.25)
    parser.add_argument("--new-track-thresh", type=float, default=0.55)
    parser.add_argument("--high-new-track-thresh", type=float, default=0.70)
    parser.add_argument("--match-thresh", type=float, default=0.72)
    parser.add_argument("--track-buffer", type=int, default=30)
    parser.add_argument("--transition-buffer-boost", type=float, default=1.0)
    parser.add_argument("--count-slack", type=float, default=2.0)
    parser.add_argument("--count-momentum", type=float, default=0.98)
    parser.add_argument("--proto-momentum", type=float, default=0.85)
    parser.add_argument("--hub-momentum", type=float, default=0.80)
    parser.add_argument("--motion-gate", type=float, default=0.16)
    parser.add_argument("--relation-radius", type=float, default=0.18)
    parser.add_argument("--relation-motion-weight", type=float, default=0.35)
    parser.add_argument("--inertia-weight", type=float, default=0.50)
    parser.add_argument("--min-active-iou", type=float, default=0.005)
    parser.add_argument("--min-lost-iou", type=float, default=0.0)
    parser.add_argument("--active-motion-gate-cost", type=float, default=0.78)
    parser.add_argument("--lost-motion-gate-cost", type=float, default=1.05)
    parser.add_argument("--transition-gate-relax", type=float, default=0.18)
    parser.add_argument("--rerank-margin", type=float, default=0.06)
    parser.add_argument("--proto-rerank-weight", type=float, default=0.12)
    parser.add_argument("--hub-rerank-weight", type=float, default=0.04)
    parser.add_argument("--relation-rerank-weight", type=float, default=0.02)
    parser.add_argument("--max-rerank-candidates", type=int, default=3)
    parser.add_argument("--min-box-area", type=float, default=10.0)
    parser.add_argument("--appearance-bins", type=int, default=16)
    parser.add_argument("--no-appearance", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--summary-json", type=Path, default=None)
    return parser.parse_args()


def read_seqmap(dataset_dir: Path, split: str) -> list[str]:
    seqmap = dataset_dir / f"{split}_seqmap.txt"
    if not seqmap.exists():
        raise FileNotFoundError(f"Missing seqmap: {seqmap}")
    lines = [line.strip() for line in seqmap.read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line and line != "name"]


def build_config(args: argparse.Namespace) -> HiaFtoConfig:
    return HiaFtoConfig(
        det_thresh=args.det_thresh,
        new_track_thresh=args.new_track_thresh,
        high_new_track_thresh=args.high_new_track_thresh,
        match_thresh=args.match_thresh,
        track_buffer=args.track_buffer,
        transition_buffer_boost=args.transition_buffer_boost,
        count_slack=args.count_slack,
        count_momentum=args.count_momentum,
        proto_momentum=args.proto_momentum,
        hub_momentum=args.hub_momentum,
        motion_gate=args.motion_gate,
        relation_radius=args.relation_radius,
        relation_motion_weight=args.relation_motion_weight,
        inertia_weight=args.inertia_weight,
        min_active_iou=args.min_active_iou,
        min_lost_iou=args.min_lost_iou,
        active_motion_gate_cost=args.active_motion_gate_cost,
        lost_motion_gate_cost=args.lost_motion_gate_cost,
        transition_gate_relax=args.transition_gate_relax,
        rerank_margin=args.rerank_margin,
        proto_rerank_weight=args.proto_rerank_weight,
        hub_rerank_weight=args.hub_rerank_weight,
        relation_rerank_weight=args.relation_rerank_weight,
        max_rerank_candidates=args.max_rerank_candidates,
        min_box_area=args.min_box_area,
        appearance_bins=args.appearance_bins,
        use_appearance=not args.no_appearance,
        max_frames=args.max_frames,
    )


def main() -> int:
    args = parse_args()
    dataset_dir = args.dataset_dir.resolve()
    pred_root = args.pred_root.resolve()
    detection_root = args.detection_root.resolve()
    seqs = args.seqs if args.seqs else read_seqmap(dataset_dir, args.split)
    config = build_config(args)

    print(f"split: {args.split}")
    print(f"tracker: {args.tracker_name}")
    print(f"source detections: {args.source_tracker}")
    print(f"sequences: {', '.join(seqs)}")

    summaries = []
    for seq in seqs:
        seq_dir = dataset_dir / args.split / seq
        det_file = detection_root / args.source_tracker / args.split / seq / "det" / "det.txt"
        output_file = pred_root / args.tracker_name / args.split / f"{seq}.txt"
        summary = run_hia_fto_sequence(
            seq_dir=seq_dir,
            det_file=det_file,
            output_file=output_file,
            split=args.split,
            config=config,
            overwrite=args.overwrite,
        )
        summaries.append(summary)
        print(
            f"{seq}: {summary['frames']} frames, {summary['detections']} detections, "
            f"{summary['outputs']} outputs, {summary['tracks']} created tracks"
        )

    summary_json = args.summary_json
    if summary_json is None:
        summary_json = pred_root / args.tracker_name / args.split / "hia_fto_run_summary.json"
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"summary: {summary_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
