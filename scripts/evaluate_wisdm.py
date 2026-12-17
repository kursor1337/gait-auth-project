"""Reproducible WISDM verification experiment. Run with python -m scripts.evaluate_wisdm."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score, roc_curve

from src.augmentation import augment_dataset
from src.data_loader import load_wisdm
from src.model import build_cnn_lstm
from src.preprocessing import butterworth_lowpass_filter, sliding_window_segments

FS = 20
WINDOW = 10 * FS
MAX_GAP = 0.15
DATA = Path(__file__).resolve().parents[1] / "data/wisdm/WISDM_ar_v1.1_raw.txt"


def windows_for_block(block):
    """Resample within runs in file order, splitting gaps and clock resets."""
    t = block.timestamp.to_numpy()
    signal = block[["ax", "ay", "az"]].to_numpy()
    valid = (t > 0) & np.isfinite(t) & np.isfinite(signal).all(axis=1)
    boundaries = np.flatnonzero(
        (np.diff(t) < 0) | (np.diff(t) > MAX_GAP) | ~valid[:-1] | ~valid[1:]
    ) + 1
    batches = []
    for indices in np.split(np.arange(len(t)), boundaries):
        if not len(indices) or not valid[indices[0]]:
            continue
        times, first = np.unique(t[indices], return_index=True)
        times -= times[0]
        grid = np.arange(int(np.floor(times[-1] * FS + 1e-8)) + 1) / FS
        if len(grid) < WINDOW:
            continue
        values = np.column_stack([
            np.interp(grid, times, axis) for axis in signal[indices[first]].T
        ])
        batches.append(sliding_window_segments(values, WINDOW, WINDOW // 2))

    if not batches:
        return np.empty((0, WINDOW, 3), dtype=np.float32)
    # Each inference window supplies its own filter context and scaling.
    filtered = butterworth_lowpass_filter(np.concatenate(batches).swapaxes(0, 1), 8, FS)
    filtered = filtered.swapaxes(0, 1)
    return ((filtered - filtered.mean(axis=1, keepdims=True))
            / (filtered.std(axis=1, keepdims=True) + 1e-8)).astype(np.float32)


def load_splits(path):
    splits = {}
    for subject, block in load_wisdm(path).groupby("subject_id"):
        boundaries = (round(0.6 * len(block)), round(0.8 * len(block)))
        # Keep equal-timestamp samples on the same side of each boundary.
        cuts = []
        timestamps = block.timestamp.to_numpy()
        for cut in boundaries:
            while 0 < cut < len(block) and timestamps[cut - 1] == timestamps[cut]:
                cut += 1
            cuts.append(cut)
        parts = (block.iloc[:cuts[0]], block.iloc[cuts[0]:cuts[1]], block.iloc[cuts[1]:])
        splits[subject] = tuple(windows_for_block(part) for part in parts)
    return splits


def dataset(parts, owner, strangers, split):
    positives = parts[owner][split]
    negatives = np.concatenate([parts[s][split] for s in strangers])
    return (np.concatenate([positives, negatives]),
            np.r_[np.ones(len(positives)), np.zeros(len(negatives))])


def build_model(architecture):
    model = build_cnn_lstm((WINDOW, 3))
    if architecture == "cnn_lstm":
        return model
    # Keep the convolutional trunk and classification head of CNN-LSTM.
    x = tf.keras.layers.GlobalAveragePooling1D()(model.layers[6].output)
    for layer in model.layers[8:]:
        x = layer.__class__.from_config(layer.get_config())(x)
    cnn = tf.keras.Model(model.input, x)
    cnn.compile(optimizer="adam", loss="binary_crossentropy")
    return cnn


def fit_and_calibrate(architecture, factor, train, validation, seed, epochs):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    x, y = augment_dataset(*train, factor=factor, seed=seed)
    model = build_model(architecture)
    model.fit(
        x, y, validation_data=validation, batch_size=32, epochs=epochs, verbose=0,
        class_weight={label: len(y) / (2 * (y == label).sum()) for label in (0, 1)},
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)],
    )
    scores = model.predict(validation[0], verbose=0).ravel()
    fpr, tpr, thresholds = roc_curve(validation[1], scores)
    # Resolve equal validation errors in favor of lower false acceptance.
    threshold = float(thresholds[np.argmax(tpr - fpr)])
    return model, threshold


def evaluate(architecture, factor, train, validation, test, seed, epochs):
    model, threshold = fit_and_calibrate(architecture, factor, train, validation, seed, epochs)
    scores = model.predict(test[0], verbose=0).ravel()
    labels = test[1].astype(bool)
    prediction = scores >= threshold
    far = float(prediction[~labels].mean())
    frr = float((~prediction[labels]).mean())
    return dict(
        threshold=threshold if np.isfinite(threshold) else None,
        accuracy=float((prediction == labels).mean()),
        balanced_accuracy=1 - (far + frr) / 2,
        auc=float(roc_auc_score(labels, scores)), far=far, frr=frr,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--owners", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tf.config.experimental.enable_op_determinism()
    parts = load_splits(args.data)
    eligible = [s for s, splits in parts.items() if all(len(x) for x in splits)]
    if len(eligible) < 4 or not 1 <= args.owners <= len(eligible) or args.epochs < 1:
        parser.error("Require at least four eligible subjects, a valid owner count and positive epochs.")
    rng = np.random.default_rng(args.seed)
    owners = rng.choice(eligible, args.owners, replace=False)
    runs = []
    print(f"Subjects with usable windows in every split: {len(eligible)}/{len(parts)}")
    for owner in owners:
        others = rng.permutation([s for s in eligible if s != owner])
        holdout = max(1, round(0.2 * len(others)))
        test_ids, val_ids, train_ids = np.split(others, [holdout, 2 * holdout])
        train = dataset(parts, owner, train_ids, 0)
        validation = dataset(parts, owner, val_ids, 1)
        test = dataset(parts, owner, test_ids, 2)
        run = dict(owner=str(owner), seed=int(rng.integers(2**31)),
                   stranger_ids=[ids.tolist() for ids in (train_ids, val_ids, test_ids)],
                   window_counts=[np.bincount(y.astype(int)).tolist() for _, y in
                                  (train, validation, test)], metrics={})
        for architecture, factor in (("cnn_lstm", 1), ("cnn_lstm", 2), ("cnn", 2)):
            key = f"{architecture}_aug{factor}"
            metrics = evaluate(architecture, factor, train, validation, test, run["seed"], args.epochs)
            run["metrics"][key] = metrics
            print(f"Owner {owner} {key}: {metrics}", flush=True)
        runs.append(run)

    summary = {
        config: {
            metric: dict(mean=float(np.mean(values)), std=float(np.std(values)))
            for metric in ("accuracy", "balanced_accuracy", "auc", "far", "frr")
            for values in [[r["metrics"][config][metric] for r in runs]]
        }
        for config in runs[0]["metrics"]
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(
        seed=args.seed, epochs=args.epochs, tensorflow=tf.__version__,
        eligible_subjects=eligible, window_seconds=WINDOW / FS, sample_rate=FS,
        max_gap=MAX_GAP, runs=runs, summary=summary,
    ), indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
