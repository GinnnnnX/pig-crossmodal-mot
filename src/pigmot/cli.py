"""Command-line entry points for reproducible pig MOT baselines."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

from pigmot.dataset import discover_sequences
from pigmot.detector import YoloDetector
from pigmot.evaluate import EvaluationRequest, evaluate
from pigmot.mot import MotRecord, MotWriter
from pigmot.trackers import BASELINES, create_tracker


def _add_track_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--source", type=Path, required=True, help="Video, image directory, MOT sequence, or root."
    )
    parser.add_argument("--tracker", choices=sorted(BASELINES), required=True)
    parser.add_argument(
        "--weights", default="yolo11n.pt", help="YOLO or trained pig-detector weights."
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/tracks"))
    parser.add_argument(
        "--run-name", default=None, help="Output subdirectory; defaults to tracker name."
    )
    parser.add_argument(
        "--device", default="0", help="Ultralytics/BoxMOT device, e.g. 0, 1, or cpu."
    )
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--image-size", type=int, default=960)
    parser.add_argument("--classes", type=int, nargs="*", default=None)
    parser.add_argument("--reid-weights", type=Path, default=None)
    parser.add_argument("--half", action="store_true", help="Use FP16 where supported.")
    parser.add_argument("--overwrite", action="store_true")


def _command_track(args: argparse.Namespace) -> int:
    sequences = discover_sequences(args.source)
    detector = YoloDetector(
        weights=args.weights,
        confidence=args.confidence,
        iou=args.iou,
        image_size=args.image_size,
        device=args.device,
        classes=args.classes,
        half=args.half,
    )
    run_name = args.run_name or args.tracker
    for sequence in sequences:
        output_path = args.output / run_name / f"{sequence.name}.txt"
        tracker = create_tracker(
            name=args.tracker,
            device=args.device,
            half=args.half,
            confidence=args.confidence,
            reid_weights=args.reid_weights,
        )
        written = 0
        with MotWriter(output_path, overwrite=args.overwrite) as writer:
            for frame_id, frame in sequence.frames():
                detections = detector.predict(frame)
                for tracked in tracker.update(detections, frame):
                    x1, y1, x2, y2 = map(float, tracked.box_xyxy)
                    writer.write(
                        MotRecord(
                            frame_id=frame_id,
                            track_id=tracked.track_id,
                            left=x1,
                            top=y1,
                            width=x2 - x1,
                            height=y2 - y1,
                            confidence=tracked.confidence,
                        )
                    )
                    written += 1
        print(f"{sequence.name}: {written} records -> {output_path}")
    return 0


def _command_evaluate(args: argparse.Namespace) -> int:
    summary = evaluate(
        EvaluationRequest(
            dataset_root=args.dataset_root,
            prediction_root=args.prediction_root,
            output_root=args.output,
            split=args.split,
            benchmark=args.benchmark,
            trackers=args.trackers,
            parallel=args.parallel,
            num_parallel_cores=args.num_parallel_cores,
            overwrite_layout=args.overwrite_layout,
        )
    )
    if summary is not None:
        print(f"Compact summary: {summary}")
    return 0


def _command_list_baselines(_: argparse.Namespace) -> int:
    for name, description in BASELINES.items():
        print(f"{name:<12} {description}")
    return 0


def _command_doctor(_: argparse.Namespace) -> int:
    packages = {
        "ultralytics": "base",
        "boxmot": "trackers",
        "deep_sort_realtime": "trackers",
        "trackeval": "evaluation",
    }
    missing = []
    for package, group in packages.items():
        try:
            module = importlib.import_module(package)
            version = getattr(module, "__version__", "installed")
            print(f"OK      {package:<20} {version}")
        except ImportError:
            print(f"MISSING {package:<20} install dependency group: {group}")
            missing.append(package)
    try:
        import torch

        cuda_state = f"cuda={torch.version.cuda} available={torch.cuda.is_available()}"
        print(f"torch={torch.__version__} {cuda_state}")
    except ImportError:
        print("MISSING torch                install a PyTorch build for your platform")
        missing.append("torch")
    return 1 if missing else 0


def _command_smoke_test(args: argparse.Namespace) -> int:
    import numpy as np

    detector = YoloDetector(
        weights=args.weights,
        confidence=0.25,
        iou=0.7,
        image_size=640,
        device=args.device,
        classes=None,
        half=args.half,
    )
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    detections = detector.predict(frame)
    detector_message = "Detector smoke test completed"
    print(f"{detector_message}: {len(detections.boxes_xyxy)} detections on a synthetic frame.")
    for name in BASELINES:
        tracker = create_tracker(
            name,
            args.device,
            args.half,
            confidence=0.25,
            reid_weights=args.reid_weights,
        )
        records = tracker.update(detections, frame)
        print(f"OK      {name:<12} initialized; synthetic update produced {len(records)} records")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pigmot", description="Cross-modal pig MOT baseline runner."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    track = subparsers.add_parser("track", help="Run one detector-tracker baseline.")
    _add_track_arguments(track)
    track.set_defaults(handler=_command_track)

    evaluate_parser = subparsers.add_parser(
        "evaluate", help="Evaluate MOTChallenge predictions with TrackEval."
    )
    evaluate_parser.add_argument("--dataset-root", type=Path, required=True)
    evaluate_parser.add_argument("--prediction-root", type=Path, default=Path("outputs/tracks"))
    evaluate_parser.add_argument("--output", type=Path, default=Path("outputs/evaluations"))
    evaluate_parser.add_argument("--split", default="test")
    evaluate_parser.add_argument("--benchmark", default="PigMOT")
    evaluate_parser.add_argument("--trackers", choices=sorted(BASELINES), nargs="+", required=True)
    evaluate_parser.add_argument("--parallel", action="store_true")
    evaluate_parser.add_argument("--num-parallel-cores", type=int, default=8)
    evaluate_parser.add_argument("--overwrite-layout", action="store_true")
    evaluate_parser.set_defaults(handler=_command_evaluate)

    list_baselines = subparsers.add_parser("list-baselines", help="List available baseline names.")
    list_baselines.set_defaults(handler=_command_list_baselines)

    doctor = subparsers.add_parser("doctor", help="Check runtime dependencies and CUDA visibility.")
    doctor.set_defaults(handler=_command_doctor)

    smoke = subparsers.add_parser(
        "smoke-test", help="Download public test weights and initialize every baseline."
    )
    smoke.add_argument("--weights", default="yolo11n.pt")
    smoke.add_argument("--device", default="0")
    smoke.add_argument("--reid-weights", type=Path, default=None)
    smoke.add_argument("--half", action="store_true")
    smoke.set_defaults(handler=_command_smoke_test)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))
