#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path


EXPERIMENT_DIR = Path(__file__).resolve().parent
CODE_DIR = EXPERIMENT_DIR.parents[1]
DEFAULT_DATASET_DIR = EXPERIMENT_DIR / "data" / "phase_mot_dataset"
DEFAULT_PRED_ROOT = EXPERIMENT_DIR / "runs" / "predictions"
DEFAULT_WORK_DIR = EXPERIMENT_DIR / "runs" / "trackeval"
DEFAULT_OUTPUT_DIR = EXPERIMENT_DIR / "runs" / "trackeval_results"

TRACKER_SEARCH_ROOTS = [
    CODE_DIR / "night-mot" / "external" / "MOTIP" / "TrackEval",
    CODE_DIR / "night-mot" / "external" / "MeMOTR" / "TrackEval",
]

HIGHER_IS_BETTER = ["HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDP", "IDR", "DetRe", "DetPr"]
ERROR_METRICS = ["FP", "FN", "IDSW", "Frag"]
COMPACT_METRICS = ["HOTA", "DetA", "AssA", "MOTA", "IDF1", "FP", "FN", "IDSW", "Frag"]
METRIC_ALIASES = {
    "FP": "CLR_FP",
    "FN": "CLR_FN",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate tracker predictions separately on day/night/transition OinkTrack splits."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--pred-root", type=Path, default=DEFAULT_PRED_ROOT)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--benchmark", default="OinkPhase")
    parser.add_argument("--splits", nargs="+", default=["day", "night", "transition"])
    parser.add_argument("--trackers", nargs="+", default=None)
    parser.add_argument("--overwrite-layout", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--parallel", action="store_true")
    parser.add_argument("--num-parallel-cores", type=int, default=8)
    return parser.parse_args()


def read_seqmap(dataset_dir: Path, split: str) -> list[str]:
    seqmap = dataset_dir / f"{split}_seqmap.txt"
    if not seqmap.exists():
        raise FileNotFoundError(f"Missing seqmap: {seqmap}")
    lines = [line.strip() for line in seqmap.read_text(encoding="utf-8").splitlines()]
    return [line for line in lines if line and line != "name"]


def discover_trackers(pred_root: Path) -> list[str]:
    if not pred_root.exists():
        return []
    return sorted(path.name for path in pred_root.iterdir() if path.is_dir())


def ensure_clean(path: Path, overwrite: bool) -> None:
    if path.exists() and overwrite:
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_gt(dataset_dir: Path, work_dir: Path, benchmark_split: str, split: str, seqs: list[str]) -> Path:
    gt_root = work_dir / "gt"
    for seq in seqs:
        src_seq = dataset_dir / split / seq
        src_gt = src_seq / "gt" / "gt.txt"
        src_info = src_seq / "seqinfo.ini"
        if not src_gt.exists():
            raise FileNotFoundError(f"Missing gt: {src_gt}")
        dst_seq = gt_root / benchmark_split / seq
        (dst_seq / "gt").mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_gt, dst_seq / "gt" / "gt.txt")
        if src_info.exists():
            shutil.copy2(src_info, dst_seq / "seqinfo.ini")
    return gt_root


def prediction_file(pred_root: Path, tracker: str, split: str, seq: str) -> Path:
    candidates = [
        pred_root / tracker / split / f"{seq}.txt",
        pred_root / tracker / f"{seq}.txt",
        pred_root / tracker / "data" / f"{seq}.txt",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Missing prediction for tracker={tracker}, split={split}, seq={seq}. "
        f"Checked: {', '.join(str(path) for path in candidates)}"
    )


def copy_predictions(
    pred_root: Path,
    work_dir: Path,
    benchmark_split: str,
    split: str,
    trackers: list[str],
    seqs: list[str],
) -> Path:
    trackers_root = work_dir / "trackers"
    for tracker in trackers:
        data_dir = trackers_root / benchmark_split / tracker / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        for seq in seqs:
            shutil.copy2(prediction_file(pred_root, tracker, split, seq), data_dir / f"{seq}.txt")
    return trackers_root


def write_seqmap(work_dir: Path, benchmark_split: str, seqs: list[str]) -> Path:
    seqmap_dir = work_dir / "seqmaps"
    seqmap_dir.mkdir(parents=True, exist_ok=True)
    seqmap = seqmap_dir / f"{benchmark_split}.txt"
    seqmap.write_text("name\n" + "\n".join(seqs) + "\n", encoding="utf-8")
    return seqmap


def import_trackeval():
    try:
        import trackeval

        return trackeval
    except ImportError:
        for candidate in TRACKER_SEARCH_ROOTS:
            if (candidate / "trackeval").exists():
                sys.path.insert(0, str(candidate))
                break
    try:
        import trackeval

        return trackeval
    except ImportError as exc:
        raise SystemExit(
            "TrackEval is not installed and no vendored TrackEval was found. "
            "Install it or clone official tracker repos first."
        ) from exc


def run_trackeval(
    args: argparse.Namespace,
    split: str,
    gt_root: Path,
    trackers_root: Path,
    seqmap: Path,
    trackers: list[str],
) -> None:
    trackeval = import_trackeval()

    eval_config = trackeval.Evaluator.get_default_eval_config()
    eval_config["DISPLAY_LESS_PROGRESS"] = True
    eval_config["OUTPUT_SUMMARY"] = True
    eval_config["OUTPUT_DETAILED"] = True
    eval_config["PLOT_CURVES"] = False
    eval_config["USE_PARALLEL"] = args.parallel
    eval_config["NUM_PARALLEL_CORES"] = args.num_parallel_cores

    dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dataset_config.update(
        {
            "GT_FOLDER": str(gt_root),
            "TRACKERS_FOLDER": str(trackers_root),
            "OUTPUT_FOLDER": str(args.output_dir.resolve()),
            "TRACKERS_TO_EVAL": trackers,
            "CLASSES_TO_EVAL": ["pedestrian"],
            "BENCHMARK": args.benchmark,
            "SPLIT_TO_EVAL": split,
            "INPUT_AS_ZIP": False,
            "DO_PREPROC": False,
            "TRACKER_SUB_FOLDER": "data",
            "OUTPUT_SUB_FOLDER": "",
            "SEQMAP_FILE": str(seqmap),
        }
    )

    metrics = [
        trackeval.metrics.HOTA(),
        trackeval.metrics.CLEAR(),
        trackeval.metrics.Identity(),
    ]
    evaluator = trackeval.Evaluator(eval_config)
    evaluator.evaluate([trackeval.datasets.MotChallenge2DBox(dataset_config)], metrics)


def parse_summary(output_dir: Path, benchmark: str, split: str, trackers: list[str]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    benchmark_split = f"{benchmark}-{split}"
    for tracker in trackers:
        summary_candidates = [
            output_dir / benchmark_split / tracker / "pedestrian_summary.txt",
            output_dir / tracker / "pedestrian_summary.txt",
        ]
        summary = next((path for path in summary_candidates if path.exists()), summary_candidates[0])
        if not summary.exists():
            continue
        lines = [line.strip() for line in summary.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(lines) < 2:
            continue
        row = {"tracker": tracker, "split": split}
        row.update(dict(zip(lines[0].split(), lines[1].split())))
        rows.append(row)
    return rows


def write_compact_summary(output_dir: Path, benchmark: str, split: str, rows: list[dict[str, str]]) -> Path | None:
    if not rows:
        return None
    normalized_rows = [normalize_metric_aliases(row) for row in rows]
    headers = ["tracker", "split"] + [
        metric for metric in COMPACT_METRICS if any(metric in row for row in normalized_rows)
    ]
    out_csv = output_dir / f"{benchmark}-{split}_compact_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for row in normalized_rows:
            writer.writerow({header: row.get(header, "") for header in headers})
    print(f"summary: {out_csv}")
    return out_csv


def normalize_metric_aliases(row: dict[str, str]) -> dict[str, str]:
    normalized = dict(row)
    for target, source in METRIC_ALIASES.items():
        if target not in normalized and source in normalized:
            normalized[target] = normalized[source]
    return normalized


def to_float(value: str | None) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def write_phase_comparison(output_dir: Path, benchmark: str, splits: list[str], rows: list[dict[str, str]]) -> Path | None:
    if not rows:
        return None
    by_tracker: dict[str, dict[str, dict[str, str]]] = {}
    for row in rows:
        normalized = normalize_metric_aliases(row)
        by_tracker.setdefault(normalized["tracker"], {})[normalized["split"]] = normalized

    headers = ["tracker"]
    for split in splits:
        headers.extend(f"{split}_{metric}" for metric in COMPACT_METRICS)
    for phase in ["night", "transition", "day_to_night", "night_to_day"]:
        if phase in splits and "day" in splits:
            headers.extend(f"day_to_{phase}_drop_{metric}" for metric in HIGHER_IS_BETTER)
            headers.extend(f"day_to_{phase}_increase_{metric}" for metric in ERROR_METRICS)

    out_rows: list[dict[str, str | float]] = []
    for tracker, split_rows in by_tracker.items():
        out: dict[str, str | float] = {"tracker": tracker}
        for split in splits:
            row = split_rows.get(split, {})
            for metric in COMPACT_METRICS:
                out[f"{split}_{metric}"] = row.get(metric, "")
        day = split_rows.get("day", {})
        for phase in ["night", "transition", "day_to_night", "night_to_day"]:
            phase_row = split_rows.get(phase)
            if not day or not phase_row:
                continue
            for metric in HIGHER_IS_BETTER:
                day_value = to_float(day.get(metric))
                phase_value = to_float(phase_row.get(metric))
                if day_value is not None and phase_value is not None:
                    out[f"day_to_{phase}_drop_{metric}"] = round(day_value - phase_value, 6)
            for metric in ERROR_METRICS:
                day_value = to_float(day.get(metric))
                phase_value = to_float(phase_row.get(metric))
                if day_value is not None and phase_value is not None:
                    out[f"day_to_{phase}_increase_{metric}"] = round(phase_value - day_value, 6)
        out_rows.append(out)

    out_csv = output_dir / f"{benchmark}_phase_comparison.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for row in out_rows:
            writer.writerow({header: row.get(header, "") for header in headers})
    print(f"comparison: {out_csv}")
    return out_csv


def evaluate_split(args: argparse.Namespace, split: str, trackers: list[str]) -> list[dict[str, str]]:
    dataset_dir = args.dataset_dir.resolve()
    pred_root = args.pred_root.resolve()
    work_dir = args.work_dir.resolve()
    benchmark_split = f"{args.benchmark}-{split}"
    split_work = work_dir / split
    ensure_clean(split_work, args.overwrite_layout)

    seqs = read_seqmap(dataset_dir, split)
    gt_root = copy_gt(dataset_dir, split_work, benchmark_split, split, seqs)
    trackers_root = copy_predictions(pred_root, split_work, benchmark_split, split, trackers, seqs)
    seqmap = write_seqmap(split_work, benchmark_split, seqs)

    print(f"[{split}] sequences: {', '.join(seqs)}")
    if args.prepare_only:
        return []

    run_trackeval(args, split, gt_root, trackers_root, seqmap, trackers)
    rows = parse_summary(args.output_dir.resolve(), args.benchmark, split, trackers)
    write_compact_summary(args.output_dir.resolve(), args.benchmark, split, rows)
    return rows


def main() -> int:
    args = parse_args()
    trackers = args.trackers or discover_trackers(args.pred_root.resolve())
    if not trackers:
        print(f"No trackers found under {args.pred_root.resolve()}.")
        print("Expected layout: runs/predictions/<tracker>/<split>/<seq>.txt")
        return 2

    all_rows: list[dict[str, str]] = []
    for split in args.splits:
        all_rows.extend(evaluate_split(args, split, trackers))

    if not args.prepare_only:
        write_phase_comparison(args.output_dir.resolve(), args.benchmark, args.splits, all_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
