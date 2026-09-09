"""
preprocessing.py
=================
IMU signal preprocessing and sliding-window segmentation.

Semester 2 milestone: "Development of signal preprocessing and segmentation
algorithms".

Pipeline (per subject, per continuous recording):
    raw (ax..gz)
      -> low-pass Butterworth filter   (remove high-frequency sensor noise)
      -> per-axis z-score normalization
      -> sliding-window segmentation   (fixed-length overlapping windows)

Window length follows the literature-review finding that 5-10s windows
trade off recognition accuracy against authentication latency; this module
defaults to 5s with 50% overlap, both exposed as parameters.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

AXES = ["ax", "ay", "az", "gx", "gy", "gz"]


def butterworth_lowpass_filter(
    signal: np.ndarray, cutoff_hz: float, fs: float, order: int = 4
) -> np.ndarray:
    """Zero-phase low-pass filter applied along axis 0."""
    nyquist = 0.5 * fs
    normal_cutoff = cutoff_hz / nyquist
    if not (0 < normal_cutoff < 1):
        raise ValueError(f"cutoff_hz={cutoff_hz} is invalid for fs={fs} (nyquist={nyquist})")
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    return filtfilt(b, a, signal, axis=0)


def zscore_normalize(signal: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Per-column (per-axis) z-score normalization."""
    mean = signal.mean(axis=0, keepdims=True)
    std = signal.std(axis=0, keepdims=True)
    return (signal - mean) / (std + eps)


def sliding_window_segments(
    signal: np.ndarray, window_size: int, step_size: int
) -> np.ndarray:
    """
    Split a (T, C) signal into overlapping windows.

    Returns an array of shape (n_windows, window_size, C). The tail of the
    signal shorter than one window is dropped.
    """
    if window_size <= 0 or step_size <= 0:
        raise ValueError("window_size and step_size must both be positive")
    n_samples = signal.shape[0]
    windows = []
    start = 0
    while start + window_size <= n_samples:
        windows.append(signal[start : start + window_size])
        start += step_size
    if not windows:
        return np.empty((0, window_size, signal.shape[1]))
    return np.stack(windows)


def preprocess_subject(
    df_subject: pd.DataFrame,
    fs: float = 50.0,
    cutoff_hz: float = 10.0,
    window_seconds: float = 5.0,
    overlap: float = 0.5,
) -> np.ndarray:
    """
    Run the full pipeline for a single subject's continuous recording and
    return an array of segmented, filtered, normalized windows with shape
    (n_windows, window_size, 6).

    `df_subject` must already be sorted by timestamp and contain only one
    subject's data (see `preprocess_dataset` for the multi-subject driver).
    """
    signal = df_subject[AXES].to_numpy(dtype=float)

    # gyroscope may be all-NaN (e.g. WISDM v1) — only filter/normalize axes
    # that actually have data, leave NaN axes as zeros so shapes stay fixed.
    signal = np.nan_to_num(signal, nan=0.0)

    filtered = butterworth_lowpass_filter(signal, cutoff_hz=cutoff_hz, fs=fs)
    normalized = zscore_normalize(filtered)

    window_size = int(round(window_seconds * fs))
    step_size = max(1, int(round(window_size * (1 - overlap))))
    return sliding_window_segments(normalized, window_size, step_size)


def preprocess_dataset(
    df: pd.DataFrame,
    fs: float = 50.0,
    cutoff_hz: float = 10.0,
    window_seconds: float = 5.0,
    overlap: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run `preprocess_subject` for every subject in `df` and stack the
    results. Returns (X, y) where X has shape (N, window_size, 6) and y
    holds the subject_id for every window (the authentication label).
    """
    X_list, y_list = [], []
    for subject_id, group in df.groupby("subject_id"):
        group = group.sort_values("timestamp")
        windows = preprocess_subject(
            group, fs=fs, cutoff_hz=cutoff_hz, window_seconds=window_seconds, overlap=overlap
        )
        if len(windows) == 0:
            continue
        X_list.append(windows)
        y_list.extend([subject_id] * len(windows))

    if not X_list:
        raise ValueError("No windows produced — check input data and window_seconds vs. recording length")

    X = np.concatenate(X_list, axis=0)
    y = np.array(y_list)
    return X, y


if __name__ == "__main__":
    # quick manual smoke test: python -m src.preprocessing
    from data_loader import generate_synthetic_gait

    df = generate_synthetic_gait(n_subjects=3, seconds_per_subject=30)
    X, y = preprocess_dataset(df, window_seconds=5.0, overlap=0.5)
    print("X shape:", X.shape, "| y shape:", y.shape, "| classes:", np.unique(y))
