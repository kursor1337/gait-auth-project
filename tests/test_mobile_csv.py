import csv

from scripts.analyze_mobile_csv import COLUMNS, analyze


def test_mobile_analysis_matches_app_window_and_gap_rules(tmp_path):
    path = tmp_path / "capture.csv"
    times = [i * 50_000_000 for i in range(300)]
    times += [16_000_000_000 + i * 50_000_000 for i in range(200)]
    times += [times[-1], 0]
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        writer.writerows((time, 1, 2, 3) for time in times)

    summary, intervals, gaps = analyze(path, "Android")

    assert summary["measured_hz"] == 20
    assert summary["usable_windows"] == 3
    assert summary["duplicate_timestamps"] == 1
    assert summary["clock_resets"] == 1
    assert summary["gaps"] == 1
    assert summary["max_gap_ms"] == 1050
    assert gaps[0]["csv_line"] == 302
    assert set(intervals) == {50}


def test_invalid_axes_reset_grid_and_threshold_gap_is_allowed(tmp_path):
    path = tmp_path / "capture.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        writer.writerows((i * 50_000_000, 1, 2, 3) for i in range(199))
        writer.writerow((199 * 50_000_000, "NaN", 2, 3))
        writer.writerows((i * 50_000_000, 1, 2, 3) for i in (200, *range(203, 400)))

    summary, _, gaps = analyze(path, "iPhone")

    assert summary["invalid_samples"] == 1
    assert summary["usable_windows"] == 1
    assert gaps == []
