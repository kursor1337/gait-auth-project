"""Retrain one recorded WISDM trial and generate a temporal Grad-CAM figure."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from scripts.evaluate_wisdm import DATA, FS, dataset, fit_and_calibrate, load_splits
from src.explain import temporal_gradcam


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, default=Path("results/wisdm_control.json"))
    parser.add_argument("--owner", default="32")
    parser.add_argument("--output", type=Path, default=Path("results/wisdm_gradcam.png"))
    args = parser.parse_args()

    trial = json.loads(args.trial.read_text())
    run = next((run for run in trial["runs"] if run["owner"] == args.owner), None)
    if run is None:
        parser.error(f"Owner {args.owner} is missing from the trial file.")
    tf.config.experimental.enable_op_determinism()
    parts = load_splits(DATA)
    train, validation, test = [
        dataset(parts, args.owner, ids, split) for split, ids in enumerate(run["stranger_ids"])
    ]
    model, threshold = fit_and_calibrate("cnn_lstm", 2, train, validation, run["seed"], trial["epochs"])
    scores = model.predict(test[0], verbose=0).ravel()
    decisions = scores >= threshold
    # Take the first test window in each observed outcome category.
    examples = []
    for label, decision in ((1, True), (0, False), (1, False), (0, True)):
        indices = np.flatnonzero((test[1] == label) & (decisions == decision))
        if len(indices):
            examples.append(int(indices[0]))
    windows = test[0][examples]
    maps = temporal_gradcam(model, windows, decisions[examples]).numpy()
    if not np.isfinite(maps).all() or not np.all((0 <= maps) & (maps <= 1)):
        raise ValueError("Grad-CAM produced invalid values.")

    time = np.arange(windows.shape[1]) / FS
    step = windows.shape[1] / maps.shape[1] / FS
    fig, axes = plt.subplots(len(examples), 1, figsize=(10, 2.55 * len(examples)),
                             sharex=True, layout="constrained", squeeze=False)
    for ax, window, heat, index in zip(axes[:, 0], windows, maps, examples):
        true_class = "owner" if test[1][index] else "stranger"
        predicted_class = "owner" if decisions[index] else "stranger"
        for position, value in enumerate(heat):
            ax.axvspan(position * step, (position + 1) * step, color="#E67700", alpha=0.55 * value)
        lines = ax.plot(time, window, linewidth=0.9)
        if ax is axes[0, 0]:
            ax.legend(lines, ["ax", "ay", "az"], loc="upper right")
        ax.set_title(f"Test window {index} | True: {true_class} | Predicted: {predicted_class} "
                     f"| Owner score: {scores[index]:.6f}", fontsize=10, loc="left")
        ax.set_ylabel("Scaled IMU")
        print(f"window={index} true={true_class} decision={predicted_class} "
              f"score={scores[index]:.8f} active_bins={np.count_nonzero(heat)}/{len(heat)}")
    axes[-1, 0].set(xlabel="Time (s)", xlim=(0, len(time) / FS))
    fig.suptitle(f"Temporal Grad-CAM | WISDM owner {args.owner} | Threshold {threshold:.6f}\n"
                 "Orange shading indicates positive evidence for the predicted class")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
