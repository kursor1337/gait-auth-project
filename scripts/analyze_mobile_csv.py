"""Compare accelerometer recordings exported by the Android and iOS app."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np

COLUMNS = ("timestamp_ns", "ax_m_s2", "ay_m_s2", "az_m_s2")
PERIOD_NS = 50_000_000
MAX_GAP_NS = 150_000_000
WINDOW_SAMPLES = 200
STRIDE_SAMPLES = 100


def count_windows(start: int, end: int) -> int:
    """Count grid points at 20 Hz, including the first sample of the run."""
    grid_samples = (end - start) // PERIOD_NS + 1
    return max(0, 1 + (grid_samples - WINDOW_SAMPLES) // STRIDE_SAMPLES)


def analyze(path: Path, platform: str) -> tuple[dict, list[float], list[dict]]:
    intervals_ns: list[int] = []
    gaps: list[dict] = []
    previous = start = None
    samples = windows = duplicates = resets = invalid = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not set(COLUMNS).issubset(reader.fieldnames):
            raise ValueError(f"{path}: expected columns {', '.join(COLUMNS)}")
        for row in reader:
            try:
                timestamp = int(row["timestamp_ns"])
                finite = all(math.isfinite(float(row[axis])) for axis in COLUMNS[1:])
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{reader.line_num}: malformed sensor sample") from error
            samples += 1
            delta = None if previous is None else timestamp - previous
            if delta is not None and delta > MAX_GAP_NS:
                gaps.append(dict(platform=platform, file=str(path), csv_line=reader.line_num,
                                 previous_timestamp_ns=previous, timestamp_ns=timestamp,
                                 interval_ms=delta / 1e6))
            duplicates += delta == 0
            resets += delta is not None and delta < 0

            if not finite or delta is None or delta < 0 or delta > MAX_GAP_NS:
                if start is not None:
                    windows += count_windows(start, previous)
                start = timestamp if finite else None
            elif delta > 0:
                intervals_ns.append(delta)

            previous = timestamp if finite else None
            invalid += not finite
    if start is not None:
        windows += count_windows(start, previous)

    intervals_ms = [delta / 1e6 for delta in intervals_ns]
    # Match the app's frequency convention. Long gaps are counted separately.
    frequency = len(intervals_ns) * 1e9 / sum(intervals_ns) if intervals_ns else None
    positive_intervals = len(intervals_ns) + len(gaps)
    summary = dict(
        platform=platform, file=str(path), samples=samples, measured_hz=frequency,
        intervals_used=len(intervals_ns), gaps=len(gaps),
        gap_fraction=len(gaps) / positive_intervals if positive_intervals else None,
        max_gap_ms=max((gap["interval_ms"] for gap in gaps), default=0.0),
        duplicate_timestamps=duplicates, clock_resets=resets,
        invalid_samples=invalid, usable_windows=windows,
    )
    for percentile in (5, 50, 95, 99):
        summary[f"interval_p{percentile}_ms"] = (
            float(np.percentile(intervals_ms, percentile)) if intervals_ms else None
        )
    return summary, intervals_ms, gaps


def plot_intervals(recordings: list[tuple[dict, list[float]]], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    bins = np.linspace(0, MAX_GAP_NS / 1e6, 61)
    for index, (summary, intervals) in enumerate(recordings, start=1):
        if intervals:
            weights = np.full(len(intervals), 100 / len(intervals))
            label = f"{index}. {summary['platform']} · {Path(summary['file']).name}"
            ax.hist(intervals, bins=bins, weights=weights, histtype="step", linewidth=1.7, label=label)
    ax.axvline(PERIOD_NS / 1e6, color="grey", linestyle="--", label="Requested interval (50 ms)")
    ax.set(xlabel="Interval between sensor samples (ms)",
           ylabel="Share of intervals per bin (%)", title="Accelerometer sampling intervals")
    ax.legend()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--android", type=Path, action="append", default=[], metavar="CSV")
    parser.add_argument("--iphone", type=Path, action="append", default=[], metavar="CSV")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    paths = [("Android", path) for path in args.android] + [("iPhone", path) for path in args.iphone]
    if not paths:
        parser.error("pass at least one --android or --iphone CSV")

    recordings = []
    all_gaps = []
    for platform, path in paths:
        try:
            summary, intervals, gaps = analyze(path, platform)
        except (OSError, ValueError, csv.Error) as error:
            parser.error(str(error))
        recordings.append((summary, intervals))
        all_gaps.extend(gaps)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = [summary for summary, _ in recordings]
    write_csv(args.output_dir / "summary.csv", list(summaries[0]), summaries)
    write_csv(args.output_dir / "gaps.csv",
              ["platform", "file", "csv_line", "previous_timestamp_ns", "timestamp_ns", "interval_ms"],
              all_gaps)
    plot_intervals(recordings, args.output_dir / "intervals.png")

    for summary in summaries:
        frequency = summary["measured_hz"]
        rate = "n/a" if frequency is None else f"{frequency:.2f} Hz"
        print(f"{summary['platform']} {summary['file']}: {rate}, {summary['samples']} samples, "
              f"{summary['gaps']} gaps, {summary['usable_windows']} usable windows")
    print(f"Reports: {args.output_dir}")


if __name__ == "__main__":
    main()
