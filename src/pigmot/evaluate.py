"""TrackEval adapter for standard MOTChallenge sequence directories."""

from __future__ import annotations

import csv
import shutil
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EvaluationRequest:
    dataset_root: Path
    prediction_root: Path
    output_root: Path
    split: str
    benchmark: str
    trackers: list[str]
    parallel: bool
    num_parallel_cores: int
    overwrite_layout: bool


def _sequence_names(dataset_root: Path, split: str) -> list[str]:
    split_root = dataset_root / split
    seqmap = dataset_root / f"{split}_seqmap.txt"
    if seqmap.exists():
        return [
            row.strip()
            for row in seqmap.read_text(encoding="utf-8").splitlines()
            if row.strip() and row.strip() != "name"
        ]
    if not split_root.is_dir():
        raise FileNotFoundError(f"Missing dataset split directory: {split_root}")
    sequences = sorted(path.name for path in split_root.iterdir() if (path / "img1").is_dir())
    if not sequences:
        raise FileNotFoundError(f"No MOT sequences found in {split_root}")
    return sequences


def _prediction_file(prediction_root: Path, tracker: str, sequence: str) -> Path:
    candidates = [
        prediction_root / tracker / f"{sequence}.txt",
        prediction_root / tracker / "data" / f"{sequence}.txt",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    expected = " or ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Missing prediction for {tracker}/{sequence}: {expected}")


def _prepare_layout(request: EvaluationRequest) -> tuple[Path, Path, Path, list[str]]:
    sequences = _sequence_names(request.dataset_root, request.split)
    layout_root = request.output_root / "_trackeval_layout"
    if layout_root.exists():
        if not request.overwrite_layout:
            raise FileExistsError(
                f"TrackEval layout exists at {layout_root}. Pass --overwrite-layout to rebuild it."
            )
        shutil.rmtree(layout_root)

    benchmark_split = f"{request.benchmark}-{request.split}"
    gt_root = layout_root / "gt"
    trackers_root = layout_root / "trackers"
    for sequence in sequences:
        source_sequence = request.dataset_root / request.split / sequence
        source_gt = source_sequence / "gt" / "gt.txt"
        if not source_gt.is_file():
            raise FileNotFoundError(f"Missing ground truth: {source_gt}")
        target_sequence = gt_root / benchmark_split / sequence
        (target_sequence / "gt").mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_gt, target_sequence / "gt" / "gt.txt")
        source_info = source_sequence / "seqinfo.ini"
        if source_info.is_file():
            shutil.copy2(source_info, target_sequence / "seqinfo.ini")

    for tracker in request.trackers:
        destination = trackers_root / benchmark_split / tracker / "data"
        destination.mkdir(parents=True, exist_ok=True)
        for sequence in sequences:
            shutil.copy2(
                _prediction_file(request.prediction_root, tracker, sequence),
                destination / f"{sequence}.txt",
            )

    seqmap = layout_root / "seqmaps" / f"{benchmark_split}.txt"
    seqmap.parent.mkdir(parents=True, exist_ok=True)
    seqmap.write_text("name\\n" + "\\n".join(sequences) + "\\n", encoding="utf-8")
    return gt_root, trackers_root, seqmap, sequences


def _write_compact_summary(
    output_root: Path, benchmark: str, split: str, trackers: list[str]
) -> Path | None:
    rows: list[dict[str, str]] = []
    benchmark_split = f"{benchmark}-{split}"
    for tracker in trackers:
        candidates = [
            output_root / benchmark_split / tracker / "pedestrian_summary.txt",
            output_root / tracker / "pedestrian_summary.txt",
        ]
        summary = next((path for path in candidates if path.is_file()), None)
        if summary is None:
            continue
        contents = [
            line.split() for line in summary.read_text(encoding="utf-8").splitlines() if line
        ]
        if len(contents) < 2:
            continue
        row = {"tracker": tracker, **dict(zip(contents[0], contents[1]))}
        rows.append(row)
    if not rows:
        return None

    preferred = ["tracker", "HOTA", "DetA", "AssA", "MOTA", "IDF1", "FP", "FN", "IDSW", "Frag"]
    fields = [field for field in preferred if any(field in row for row in rows)]
    destination = output_root / f"{benchmark}-{split}_compact_summary.csv"
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row.get(field, "") for field in fields} for row in rows)
    return destination


def evaluate(request: EvaluationRequest) -> Path | None:
    try:
        import trackeval
    except ImportError as exc:
        raise RuntimeError("Install the 'evaluation' dependency group before evaluation.") from exc

    request = EvaluationRequest(
        dataset_root=request.dataset_root.expanduser().resolve(),
        prediction_root=request.prediction_root.expanduser().resolve(),
        output_root=request.output_root.expanduser().resolve(),
        split=request.split,
        benchmark=request.benchmark,
        trackers=request.trackers,
        parallel=request.parallel,
        num_parallel_cores=request.num_parallel_cores,
        overwrite_layout=request.overwrite_layout,
    )
    gt_root, trackers_root, seqmap, sequences = _prepare_layout(request)
    print(f"Evaluating sequences: {', '.join(sequences)}")

    evaluator_config = trackeval.Evaluator.get_default_eval_config()
    evaluator_config.update(
        {
            "DISPLAY_LESS_PROGRESS": True,
            "OUTPUT_SUMMARY": True,
            "OUTPUT_DETAILED": True,
            "PLOT_CURVES": False,
            "USE_PARALLEL": request.parallel,
            "NUM_PARALLEL_CORES": request.num_parallel_cores,
        }
    )
    dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dataset_config.update(
        {
            "GT_FOLDER": str(gt_root),
            "TRACKERS_FOLDER": str(trackers_root),
            "OUTPUT_FOLDER": str(request.output_root),
            "TRACKERS_TO_EVAL": request.trackers,
            "CLASSES_TO_EVAL": ["pedestrian"],
            "BENCHMARK": request.benchmark,
            "SPLIT_TO_EVAL": request.split,
            "INPUT_AS_ZIP": False,
            "DO_PREPROC": False,
            "TRACKER_SUB_FOLDER": "data",
            "OUTPUT_SUB_FOLDER": "",
            "SEQMAP_FILE": str(seqmap),
        }
    )
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    trackeval.Evaluator(evaluator_config).evaluate(
        [trackeval.datasets.MotChallenge2DBox(dataset_config)], metrics
    )
    return _write_compact_summary(
        request.output_root, request.benchmark, request.split, request.trackers
    )
