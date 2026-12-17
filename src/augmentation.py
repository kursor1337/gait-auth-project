"""
augmentation.py
================
Data synthesis / augmentation for segmented IMU windows.

Semester 2 milestone: "Data preparation and synthesis". Covers the
noise-injection, scaling, and time-warping techniques identified in the
Literature Review (Section 5) as standard for inertial sensor data; GAN- and
diffusion-based synthesis are noted there as later-stage extensions and are
out of scope for this milestone.

All functions operate on a single window of shape (window_size, n_axes) and
return a window of the same shape, so they compose directly with the output
of `preprocessing.sliding_window_segments`.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline


def add_gaussian_noise(window: np.ndarray, sigma: float = 0.05, seed: int | None = None) -> np.ndarray:
    """Inject per-sample Gaussian noise — simulates sensor noise variability."""
    rng = np.random.default_rng(seed)
    return window + rng.normal(0.0, sigma, size=window.shape)


def random_scaling(window: np.ndarray, sigma: float = 0.1, seed: int | None = None) -> np.ndarray:
    """Scale each axis by an independent random factor near 1.0 — simulates
    differences in stride amplitude / device grip."""
    rng = np.random.default_rng(seed)
    factors = rng.normal(1.0, sigma, size=(1, window.shape[1]))
    return window * factors


def time_warp(window: np.ndarray, sigma: float = 0.2, n_knots: int = 4, seed: int | None = None) -> np.ndarray:
    """
    Smoothly warp the time axis using a cubic spline over `n_knots` random
    control points, then resample back onto the original number of time
    steps. Simulates natural variation in walking pace within a window.
    """
    rng = np.random.default_rng(seed)
    n_samples = window.shape[0]

    knot_xs = np.linspace(0, n_samples - 1, num=n_knots + 2)
    knot_ys = knot_xs + rng.normal(0, sigma * n_samples / n_knots, size=knot_xs.shape)
    knot_ys[0], knot_ys[-1] = 0, n_samples - 1  # anchor endpoints
    knot_ys = np.sort(knot_ys)

    warp_curve = CubicSpline(knot_xs, knot_ys)(np.arange(n_samples))
    warp_curve = np.clip(warp_curve, 0, n_samples - 1)

    warped = np.empty_like(window)
    original_idx = np.arange(n_samples)
    for axis in range(window.shape[1]):
        warped[:, axis] = np.interp(warp_curve, original_idx, window[:, axis])
    return warped


def augment_dataset(
    X: np.ndarray,
    y: np.ndarray,
    factor: int = 2,
    noise_sigma: float = 0.05,
    scale_sigma: float = 0.1,
    warp_sigma: float = 0.2,
    seed: int | None = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Expand a windowed dataset by `factor`x using a random combination of
    the three techniques above. Original windows are kept, so the returned
    arrays have length len(X) * factor (original + (factor-1) synthetic
    copies per window).
    """
    rng = np.random.default_rng(seed)
    X_aug, y_aug = [X], [y]

    for _ in range(factor - 1):
        copy = X.copy()
        for i in range(len(copy)):
            choice = rng.integers(0, 3)
            transform_seed = int(rng.integers(0, 2**32))
            if choice == 0:
                copy[i] = add_gaussian_noise(copy[i], sigma=noise_sigma, seed=transform_seed)
            elif choice == 1:
                copy[i] = random_scaling(copy[i], sigma=scale_sigma, seed=transform_seed)
            else:
                copy[i] = time_warp(copy[i], sigma=warp_sigma, seed=transform_seed)
        X_aug.append(copy)
        y_aug.append(y.copy())

    return np.concatenate(X_aug, axis=0), np.concatenate(y_aug, axis=0)


if __name__ == "__main__":
    # quick manual smoke test: python -m src.augmentation
    from data_loader import generate_synthetic_gait
    from preprocessing import preprocess_dataset

    df = generate_synthetic_gait(n_subjects=2, seconds_per_subject=20)
    X, y = preprocess_dataset(df, window_seconds=5.0, overlap=0.5)
    X_aug, y_aug = augment_dataset(X, y, factor=3)
    print("before:", X.shape, "-> after augmentation:", X_aug.shape)
