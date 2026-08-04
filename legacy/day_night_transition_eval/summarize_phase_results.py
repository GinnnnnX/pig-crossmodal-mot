#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path


EXPERIMENT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULT_DIR = EXPERIMENT_DIR / "runs" / "trackeval_results"
PRIMARY_METRICS = ["HOTA", "MOTA", "IDF1"]
ERROR_METRICS = ["FP", "FN", "IDSW", "Frag"]
SPLITS = ["day", "night", "transition", "day_to_night", "night_to_day"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize day/night/transition MOT degradation into a Markdown report."
    )
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    parser.add_argument("--benchmark", default="OinkPhase")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing result CSV: {path}")
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_float(value: str | None) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def metric(row: dict[str, str], split: str, name: str) -> float | None:
    return as_float(row.get(f"{split}_{name}"))


def fmt(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.3f}"


def signed_delta_text(delta: float | None) -> str:
    if delta is None:
        return "-"
    if delta > 0:
        return f"drop {delta:.3f}"
    if delta < 0:
        return f"gain {-delta:.3f}"
    return "no change"


def lowest_split(row: dict[str, str], metric_name: str) -> tuple[str | None, float | None]:
    values = [(split, metric(row, split, metric_name)) for split in ["day", "night", "transition"]]
    values = [(split, value) for split, value in values if value is not None]
    if not values:
        return None, None
    return min(values, key=lambda item: item[1])


def make_report(rows: list[dict[str, str]], benchmark: str) -> str:
    lines = [
        "# Day/Night/Transition Tracking Result Summary",
        "",
        "Purpose: determine whether the tracker fails mainly in sustained night/NIR scenes or during day-night transition.",
        "",
        "Primary metrics: HOTA, MOTA, IDF1. Error decomposition: FP, FN, IDSW, Frag.",
        "Because phase splits have different lengths, raw error counts should be interpreted as supporting evidence rather than normalized degradation magnitude.",
        "",
    ]

    for row in rows:
        tracker = row.get("tracker", "unknown")
        lines.extend([f"## {tracker}", ""])
        lines.append("| split | HOTA | MOTA | IDF1 | FP | FN | IDSW | Frag |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for split in SPLITS:
            values = [metric(row, split, name) for name in PRIMARY_METRICS + ERROR_METRICS]
            if all(value is None for value in values):
                continue
            lines.append(f"| {split} | " + " | ".join(fmt(value) for value in values) + " |")

        lines.append("")
        lines.append("| comparison | HOTA | MOTA | IDF1 |")
        lines.append("|---|---:|---:|---:|")
        night_deltas = [as_float(row.get(f"day_to_night_drop_{name}")) for name in PRIMARY_METRICS]
        transition_deltas = [as_float(row.get(f"day_to_transition_drop_{name}")) for name in PRIMARY_METRICS]
        lines.append("| day -> night | " + " | ".join(signed_delta_text(value) for value in night_deltas) + " |")
        lines.append(
            "| day -> transition | "
            + " | ".join(signed_delta_text(value) for value in transition_deltas)
            + " |"
        )

        lines.append("")
        lowest = [lowest_split(row, name) for name in PRIMARY_METRICS]
        lowest_names = [f"{name}: {split} ({fmt(value)})" for name, (split, value) in zip(PRIMARY_METRICS, lowest)]
        lines.append("Lowest split by primary metric: " + "; ".join(lowest_names))

        transition_lowest_count = sum(1 for split, _value in lowest if split == "transition")
        night_lowest_count = sum(1 for split, _value in lowest if split == "night")
        if transition_lowest_count >= 2:
            lines.append(
                "Conclusion: transition is the dominant failure phase under this tracker/checkpoint."
            )
        elif night_lowest_count >= 2:
            lines.append("Conclusion: sustained night/NIR tracking is the dominant failure phase.")
        else:
            lines.append("Conclusion: failure source is mixed; inspect per-sequence results.")
        lines.append("")

    lines.append(f"Source CSV: `{benchmark}_phase_comparison.csv`")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    result_dir = args.result_dir.resolve()
    comparison_csv = result_dir / f"{args.benchmark}_phase_comparison.csv"
    rows = read_csv(comparison_csv)
    report = make_report(rows, args.benchmark)
    output = args.output.resolve() if args.output else result_dir / f"{args.benchmark}_phase_interpretation.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    print(f"report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
