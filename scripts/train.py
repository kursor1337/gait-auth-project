"""
train.py
========
Semester 3 milestone: "Model training and software implementation".

Evaluates the CNN-LSTM architecture from `src/model.py` on real IMU data
(WISDM and UCI HAR) in two framings, to answer "is this architecture any
good":

1. Closed-set identification (multiclass, all enrolled subjects) — the
   standard way to sanity-check that the CNN-LSTM feature extractor can
   tell gait patterns apart at all.
2. Owner-vs-stranger authentication (binary) — the actual thesis target
   (>85% accuracy telling the owner from a stranger on a 10s window).
   Negatives are split into subjects seen during training (holdout on
   time only) and subjects never seen at all, because a continuous-auth
   service on a real phone will always be tested against strangers it
   has never met. This is repeated for several different "owner" choices
   per dataset and averaged (mean +/- std), since a single subject's
   result is too noisy (35-ish test windows) to trust on its own -- see
   the first exploratory run in git history / chat log, where FRR=0.0000
   for one lucky owner turned out not to be representative.

Data-quality note: `augmentation.py`'s three techniques are applied to the
*training* windows only (never to test windows) to reduce overfitting --
the first run without augmentation memorized the ~2-3k training windows
within a handful of epochs (train accuracy -> 100%, val_loss climbing).

Run with: python -m scripts.train
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data_loader import load_wisdm, load_uci_har
from preprocessing import preprocess_dataset
from augmentation import augment_dataset
from model import build_cnn_lstm

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

WINDOW_SECONDS = 10.0  # thesis's "10-second gait fragment" target
OVERLAP = 0.5
AUGMENT_FACTOR = 2  # training windows only: original + 1 augmented copy
TRAIN_FRACTION = 0.8  # temporal split: first 80% of each subject's windows
UNSEEN_IMPOSTOR_FRACTION = 0.2  # fraction of non-owner subjects held out entirely
N_OWNERS_PER_DATASET = 5
EPOCHS = 20
BATCH_SIZE = 32
SEED = 42


def load_wisdm_windows() -> tuple[np.ndarray, np.ndarray]:
    # WISDM is sampled at ~20 Hz (measured from raw timestamps), not the
    # 50 Hz used by the synthetic generator -- cutoff must stay below the
    # Nyquist frequency (10 Hz) for that fs.
    df = load_wisdm(DATA_DIR / "wisdm" / "WISDM_ar_v1.1_raw.txt")
    return preprocess_dataset(df, fs=20.0, cutoff_hz=8.0, window_seconds=WINDOW_SECONDS, overlap=OVERLAP)


def load_uci_har_windows() -> tuple[np.ndarray, np.ndarray]:
    root = DATA_DIR / "uci_har"
    # train/test in the original UCI release are disjoint subject sets;
    # combining them just gives us a bigger, more diverse subject pool for
    # our own temporal train/test split (we don't use UCI's official split).
    df = pd.concat([load_uci_har(root, "train"), load_uci_har(root, "test")], ignore_index=True)
    return preprocess_dataset(df, fs=50.0, cutoff_hz=10.0, window_seconds=WINDOW_SECONDS, overlap=OVERLAP)


DATASETS = {
    "WISDM": load_wisdm_windows,
    "UCI HAR": load_uci_har_windows,
}


def temporal_split(n: int, train_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    """Indices [0, split) go to train, [split, n) go to test -- windows are
    already in time order within a subject because preprocess_subject
    sorts by timestamp before segmenting."""
    split = int(round(n * train_fraction))
    return np.arange(0, split), np.arange(split, n)


def shuffle_together(X: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    idx = rng.permutation(len(X))
    return X[idx], y[idx]


def fit_with_augmentation(model, X_train, y_train, rng, class_weight=None):
    if AUGMENT_FACTOR > 1:
        X_train, y_train = augment_dataset(X_train, y_train, factor=AUGMENT_FACTOR, seed=int(rng.integers(0, 1_000_000)))
    # Keras' validation_split takes an unshuffled contiguous tail of the
    # training arrays. Our arrays are built by concatenating per-subject (or
    # per-class) blocks, so an unshuffled split would hand the validation
    # metric a slice dominated by whichever subject happens to be last --
    # shuffling first makes the internal validation split actually
    # representative (this is what caused the wild val_accuracy swings in
    # the first exploratory run).
    X_train, y_train = shuffle_together(X_train, y_train, rng)
    early_stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    model.fit(
        X_train, y_train,
        epochs=EPOCHS, batch_size=BATCH_SIZE, validation_split=0.1,
        class_weight=class_weight, callbacks=[early_stop], verbose=0,
    )


def run_multiclass_identification(X: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> float:
    subjects = np.unique(y)
    label_to_idx = {s: i for i, s in enumerate(subjects)}
    y_idx = np.array([label_to_idx[s] for s in y])

    train_mask = np.zeros(len(y), dtype=bool)
    test_mask = np.zeros(len(y), dtype=bool)
    for s in subjects:
        pos = np.where(y == s)[0]
        train_pos, test_pos = temporal_split(len(pos), TRAIN_FRACTION)
        train_mask[pos[train_pos]] = True
        test_mask[pos[test_pos]] = True

    X_train, y_train = X[train_mask], y_idx[train_mask]
    X_test, y_test = X[test_mask], y_idx[test_mask]

    model = build_cnn_lstm(input_shape=X.shape[1:], task="multiclass", num_classes=len(subjects))
    fit_with_augmentation(model, X_train, y_train, rng)
    _, acc = model.evaluate(X_test, y_test, verbose=0)
    print(
        f"  closed-set identification ({len(subjects)} subjects): test accuracy = {acc:.4f} "
        f"(chance = {1/len(subjects):.4f}) | train windows={len(X_train)} test windows={len(X_test)}"
    )
    return acc


def run_owner_vs_stranger_once(X: np.ndarray, y: np.ndarray, owner, rng: np.random.Generator) -> dict:
    subjects = np.unique(y)
    others = np.array([s for s in subjects if s != owner])
    shuffled_others = rng.permutation(others)
    n_unseen = max(1, int(round(len(others) * UNSEEN_IMPOSTOR_FRACTION)))
    unseen_impostors = set(shuffled_others[:n_unseen])
    seen_impostors = set(shuffled_others[n_unseen:])

    owner_pos = np.where(y == owner)[0]
    owner_train_pos, owner_test_pos = temporal_split(len(owner_pos), TRAIN_FRACTION)
    X_owner_train, X_owner_test = X[owner_pos[owner_train_pos]], X[owner_pos[owner_test_pos]]

    X_seen_train_list, X_seen_test_list = [], []
    for s in seen_impostors:
        pos = np.where(y == s)[0]
        train_pos, test_pos = temporal_split(len(pos), TRAIN_FRACTION)
        X_seen_train_list.append(X[pos[train_pos]])
        X_seen_test_list.append(X[pos[test_pos]])
    X_seen_train = np.concatenate(X_seen_train_list, axis=0)
    X_seen_test = np.concatenate(X_seen_test_list, axis=0)
    X_unseen_test = X[np.isin(y, list(unseen_impostors))]

    X_train = np.concatenate([X_owner_train, X_seen_train], axis=0)
    y_train = np.concatenate([np.ones(len(X_owner_train)), np.zeros(len(X_seen_train))])

    # Owner data is a small minority of the training set (one subject vs.
    # the rest) -- class_weight keeps the loss from just always predicting
    # "stranger".
    n_pos, n_neg = len(X_owner_train), len(X_seen_train)
    class_weight = {1: n_neg / n_pos, 0: 1.0}

    model = build_cnn_lstm(input_shape=X.shape[1:], task="binary")
    fit_with_augmentation(model, X_train, y_train, rng, class_weight=class_weight)

    def far_frr(X_pos: np.ndarray, X_neg: np.ndarray) -> dict:
        X_eval = np.concatenate([X_pos, X_neg], axis=0)
        y_eval = np.concatenate([np.ones(len(X_pos)), np.zeros(len(X_neg))])
        _, acc, auc = model.evaluate(X_eval, y_eval, verbose=0)
        proba = model.predict(X_eval, verbose=0).ravel()
        pred = (proba >= 0.5).astype(int)
        frr = float(np.mean(pred[: len(X_pos)] == 0))  # owner windows classified as stranger
        far = float(np.mean(pred[len(X_pos):] == 1))  # stranger windows classified as owner
        return dict(accuracy=float(acc), auc=float(auc), far=far, frr=frr)

    return dict(
        owner=owner,
        seen=far_frr(X_owner_test, X_seen_test),
        unseen=far_frr(X_owner_test, X_unseen_test),
    )


def run_owner_vs_stranger_averaged(X: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> None:
    subjects = np.unique(y)
    n_owners = min(N_OWNERS_PER_DATASET, len(subjects))
    owners = rng.choice(subjects, size=n_owners, replace=False)

    results = []
    for owner in owners:
        r = run_owner_vs_stranger_once(X, y, owner, rng)
        results.append(r)
        print(
            f"  owner={owner}: seen-impostor acc={r['seen']['accuracy']:.4f} FAR={r['seen']['far']:.4f} FRR={r['seen']['frr']:.4f} | "
            f"UNSEEN-stranger acc={r['unseen']['accuracy']:.4f} AUC={r['unseen']['auc']:.4f} "
            f"FAR={r['unseen']['far']:.4f} FRR={r['unseen']['frr']:.4f}"
        )

    def summarize(key: str) -> None:
        accs = np.array([r[key]["accuracy"] for r in results])
        aucs = np.array([r[key]["auc"] for r in results])
        fars = np.array([r[key]["far"] for r in results])
        frrs = np.array([r[key]["frr"] for r in results])
        print(
            f"  [{key}] mean over {n_owners} owners: "
            f"accuracy={accs.mean():.4f}+/-{accs.std():.4f}, AUC={aucs.mean():.4f}+/-{aucs.std():.4f}, "
            f"FAR={fars.mean():.4f}+/-{fars.std():.4f}, FRR={frrs.mean():.4f}+/-{frrs.std():.4f}"
        )

    print(f"\n  --- summary over {n_owners} owners ---")
    summarize("seen")
    summarize("unseen")


def main() -> None:
    for name, loader in DATASETS.items():
        rng = np.random.default_rng(SEED)
        print(f"\n############ {name} ############")
        X, y = loader()
        print(f"windows: {X.shape} | subjects: {len(np.unique(y))}")

        print("\n=== Closed-set identification ===")
        run_multiclass_identification(X, y, rng)

        print("\n=== Owner-vs-stranger, averaged over several owners ===")
        run_owner_vs_stranger_averaged(X, y, rng)


if __name__ == "__main__":
    main()
