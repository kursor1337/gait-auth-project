"""
Sanity tests for the data/preprocessing/augmentation pipeline.

These do NOT require TensorFlow — they cover everything up to (but not
including) model.py, which is the boundary of the Semester 2 milestone
that doesn't require a trained model.

Run with: pytest tests/ -v
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data_loader import generate_synthetic_gait
from preprocessing import (
    butterworth_lowpass_filter,
    zscore_normalize,
    sliding_window_segments,
    preprocess_dataset,
)
from augmentation import add_gaussian_noise, random_scaling, time_warp, augment_dataset


def test_synthetic_data_shape():
    df = generate_synthetic_gait(n_subjects=3, seconds_per_subject=10, fs=50.0)
    assert set(df["subject_id"].unique()) == {"synthetic_0", "synthetic_1", "synthetic_2"}
    assert len(df) == 3 * 10 * 50
    assert set(["ax", "ay", "az", "gx", "gy", "gz"]).issubset(df.columns)


def test_butterworth_filter_reduces_high_freq_noise():
    fs = 50.0
    t = np.arange(0, 5, 1 / fs)
    clean = np.sin(2 * np.pi * 1.0 * t)  # 1 Hz gait-like signal
    noisy = clean + 0.5 * np.sin(2 * np.pi * 20.0 * t)  # + 20 Hz noise
    filtered = butterworth_lowpass_filter(noisy.reshape(-1, 1), cutoff_hz=5.0, fs=fs)
    # filtering should bring the signal much closer to the clean one than the noisy one was
    err_before = np.mean((noisy - clean) ** 2)
    err_after = np.mean((filtered.flatten() - clean) ** 2)
    assert err_after < err_before


def test_zscore_normalize_output_stats():
    rng = np.random.default_rng(0)
    signal = rng.normal(5.0, 2.0, size=(1000, 3))
    normed = zscore_normalize(signal)
    assert np.allclose(normed.mean(axis=0), 0, atol=1e-6)
    assert np.allclose(normed.std(axis=0), 1, atol=1e-6)


def test_sliding_window_shapes_and_overlap():
    signal = np.arange(1000).reshape(-1, 1).astype(float)
    windows = sliding_window_segments(signal, window_size=100, step_size=50)
    assert windows.shape == (19, 100, 1)  # (1000 - 100) // 50 + 1 = 19
    # 50% overlap: second half of window i should equal first half of window i+1
    assert np.allclose(windows[0, 50:, 0], windows[1, :50, 0])


def test_preprocess_dataset_end_to_end():
    df = generate_synthetic_gait(n_subjects=2, seconds_per_subject=15, fs=50.0)
    X, y = preprocess_dataset(df, fs=50.0, window_seconds=5.0, overlap=0.5)
    assert X.shape[1:] == (250, 6)  # 5s * 50Hz, 6 axes
    assert len(X) == len(y)
    assert set(np.unique(y)) == {"synthetic_0", "synthetic_1"}


def test_augmentation_functions_preserve_shape():
    window = np.random.default_rng(1).normal(size=(250, 6))
    for fn in (add_gaussian_noise, random_scaling, time_warp):
        out = fn(window)
        assert out.shape == window.shape
        assert not np.allclose(out, window)  # actually changed something


def test_augment_dataset_expands_by_factor():
    X = np.random.default_rng(2).normal(size=(10, 250, 6))
    y = np.array(["a"] * 5 + ["b"] * 5)
    X_aug, y_aug = augment_dataset(X, y, factor=3)
    assert X_aug.shape == (30, 250, 6)
    assert y_aug.shape == (30,)
    # original data preserved as the first 10 rows
    assert np.allclose(X_aug[:10], X)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_augmentation_seed_controls_transform_parameters():
    X = np.random.default_rng(2).normal(size=(10, 250, 6))
    y = np.arange(len(X))
    first, _ = augment_dataset(X, y, factor=2, seed=17)
    second, _ = augment_dataset(X, y, factor=2, seed=17)
    np.testing.assert_array_equal(first, second)
