"""
data_loader.py
================
Loads raw IMU (accelerometer / gyroscope) data for the gait-based continuous
authentication pipeline.

Semester 2 milestone: "Data preparation and synthesis (WISDM/UCI HAR)".

Supported sources
------------------
1. WISDM (Wireless Sensor Data Mining) — raw accelerometer logs.
   Dataset page: https://www.cis.fordham.edu/wisdm/dataset.php
2. UCI HAR — pre-segmented accelerometer + gyroscope signals.
   Dataset page: https://archive.ics.uci.edu/ml/datasets/human+activity+recognition+using+smartphones
3. A synthetic generator, used so the rest of the pipeline (preprocessing,
   segmentation, augmentation, model I/O shapes) can be developed and unit
   tested without first downloading either public dataset.

Both public datasets are distributed under their own licenses — download them
yourself from the links above and point `load_wisdm` / `load_uci_har` at the
local files. Nothing is fetched automatically here.

Common output format
---------------------
Every loader returns a single pandas DataFrame with the columns:

    subject_id : str/int   - anonymized identifier of the person
    timestamp  : float     - seconds since the start of the recording
    ax, ay, az : float     - accelerometer axes (g)
    gx, gy, gz : float     - gyroscope axes (deg/s); NaN if unavailable
    activity   : str       - 'walking' (only walking segments are kept)

Keeping one common schema means `preprocessing.py` and `augmentation.py`
never need to know which dataset a segment came from.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from pathlib import Path

COMMON_COLUMNS = ["subject_id", "timestamp", "ax", "ay", "az", "gx", "gy", "gz", "activity"]


def load_wisdm(raw_path: str | Path) -> pd.DataFrame:
    """
    Parse the WISDM raw accelerometer log.

    Expected raw line format (as distributed by WISDM):
        user,activity,timestamp,x-accel,y-accel,z-accel;

    Gyroscope data is not part of the classic WISDM v1 release, so gx/gy/gz
    are filled with NaN. If you use WISDM v2 (phone+watch, which includes
    a gyroscope), see `_load_wisdm_v2` below and swap it in.
    """
    raw_path = Path(raw_path)
    rows = []
    with open(raw_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip().rstrip(";")
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 6:
                continue
            user, activity, ts, x, y, z = parts[:6]
            try:
                rows.append(
                    (user, float(ts) / 1e9, float(x), float(y), float(z), activity)
                )
            except ValueError:
                # malformed line (WISDM's raw export has a few of these) — skip it
                continue

    df = pd.DataFrame(rows, columns=["subject_id", "timestamp", "ax", "ay", "az", "activity"])
    df["gx"] = np.nan
    df["gy"] = np.nan
    df["gz"] = np.nan
    df = df[COMMON_COLUMNS]

    walking_labels = {"Walking", "walking", "WALKING"}
    df = df[df["activity"].isin(walking_labels)].reset_index(drop=True)
    return df


def load_uci_har(dataset_root: str | Path, split: str = "train") -> pd.DataFrame:
    """
    Parse the UCI HAR "Inertial Signals" folder for one split ('train' or
    'test'). UCI HAR ships pre-segmented, pre-filtered 2.56s windows at
    50 Hz — this loader flattens them back into a continuous per-subject
    stream so the same sliding-window segmentation in `preprocessing.py`
    can be reused, rather than relying on UCI's own fixed windows.

    Expected directory layout (as distributed by UCI):
        dataset_root/<split>/Inertial Signals/
            total_acc_x_<split>.txt, total_acc_y_<split>.txt, total_acc_z_<split>.txt
            body_gyro_x_<split>.txt, body_gyro_y_<split>.txt, body_gyro_z_<split>.txt
        dataset_root/<split>/subject_<split>.txt
        dataset_root/<split>/y_<split>.txt   (activity labels, 1 = WALKING per activity_labels.txt)
    """
    dataset_root = Path(dataset_root)
    signals_dir = dataset_root / split / "Inertial Signals"

    def _load_signal(name: str) -> np.ndarray:
        return np.loadtxt(signals_dir / f"{name}_{split}.txt")

    ax = _load_signal("total_acc_x")
    ay = _load_signal("total_acc_y")
    az = _load_signal("total_acc_z")
    gx = _load_signal("body_gyro_x")
    gy = _load_signal("body_gyro_y")
    gz = _load_signal("body_gyro_z")

    subjects = np.loadtxt(dataset_root / split / f"subject_{split}.txt").astype(int)
    labels = np.loadtxt(dataset_root / split / f"y_{split}.txt").astype(int)

    fs = 50.0  # UCI HAR sampling rate
    rows = []
    # UCI HAR's own windows carry no absolute timestamp, so t0 must accumulate
    # per subject across their windows in file order (not reset to 0 for each
    # window) -- otherwise every walking window gets the same 0..2.56s range
    # and preprocess_dataset's sort_values("timestamp") interleaves samples
    # from unrelated windows into a scrambled, unusable "signal".
    next_t = {}
    for i in range(ax.shape[0]):
        if labels[i] != 1:  # 1 = WALKING in the UCI HAR activity_labels.txt map (6 is LAYING)
            continue
        subj = subjects[i]
        n = ax.shape[1]
        t0 = next_t.get(subj, 0.0)
        for j in range(n):
            rows.append(
                (
                    subj,
                    t0 + j / fs,
                    ax[i, j], ay[i, j], az[i, j],
                    gx[i, j], gy[i, j], gz[i, j],
                    "walking",
                )
            )
        next_t[subj] = t0 + n / fs
    df = pd.DataFrame(rows, columns=COMMON_COLUMNS)
    return df


def generate_synthetic_gait(
    n_subjects: int = 5,
    seconds_per_subject: float = 60.0,
    fs: float = 50.0,
    seed: int | None = 42,
) -> pd.DataFrame:
    """
    Generate a small synthetic multi-subject "walking" dataset so the
    preprocessing / segmentation / augmentation / model code can be built
    and unit-tested before real WISDM/UCI HAR data is downloaded.

    This is NOT a substitute for the real datasets in the final report —
    it exists purely as a development/testing fixture, and is explicitly
    called out as such in the Interim Report.

    Each subject gets a slightly different stride frequency and per-axis
    gravity offset, so a classifier trained on this data at least has a
    (trivial) signal to separate subjects by, which is useful for smoke
    tests of the downstream pipeline.
    """
    rng = np.random.default_rng(seed)
    n_samples = int(seconds_per_subject * fs)
    t = np.arange(n_samples) / fs

    rows = []
    for subj in range(n_subjects):
        stride_freq = rng.uniform(1.6, 2.2)  # Hz, typical walking cadence range
        phase = rng.uniform(0, 2 * np.pi)
        gravity_bias = rng.uniform(-0.05, 0.05, size=3)
        gyro_scale = rng.uniform(0.8, 1.2)

        ax = 0.9 * np.sin(2 * np.pi * stride_freq * t + phase) + gravity_bias[0]
        ay = 0.5 * np.sin(2 * np.pi * stride_freq * t + phase + 1.0) + gravity_bias[1]
        az = 9.8 + 0.3 * np.sin(2 * np.pi * 2 * stride_freq * t) + gravity_bias[2]

        gx = gyro_scale * 20 * np.cos(2 * np.pi * stride_freq * t + phase)
        gy = gyro_scale * 15 * np.cos(2 * np.pi * stride_freq * t + phase + 0.5)
        gz = gyro_scale * 10 * np.cos(2 * np.pi * stride_freq * t)

        noise = rng.normal(0, 0.05, size=(n_samples, 6))
        ax, ay, az = ax + noise[:, 0], ay + noise[:, 1], az + noise[:, 2]
        gx, gy, gz = gx + noise[:, 3], gy + noise[:, 4], gz + noise[:, 5]

        for j in range(n_samples):
            rows.append((f"synthetic_{subj}", t[j], ax[j], ay[j], az[j], gx[j], gy[j], gz[j], "walking"))

    return pd.DataFrame(rows, columns=COMMON_COLUMNS)


if __name__ == "__main__":
    # quick manual smoke test: python -m src.data_loader
    df = generate_synthetic_gait(n_subjects=3, seconds_per_subject=10)
    print(df.groupby("subject_id").size())
    print(df.head())
