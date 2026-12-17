"""Export the trained WISDM 1D CNN and verify TensorFlow Lite parity."""

import argparse
import json
from pathlib import Path


import numpy as np
import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

from scripts.evaluate_wisdm import DATA, FS, WINDOW, dataset, fit_and_calibrate, load_splits

SCORE_TOLERANCE = 1e-5


def convert(model):
    @tf.function(input_signature=[tf.TensorSpec((1, WINDOW, 3), tf.float32, name="imu_window")])
    def inference(imu_window):
        return {"owner_score": model(imu_window, training=False)}

    # Freeze trained variables before lowering the graph to Lite operators.
    frozen = convert_variables_to_constants_v2(inference.get_concrete_function())
    converter = tf.lite.TFLiteConverter.from_concrete_functions([frozen])
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    return converter.convert()


def verify(model, model_content, test, threshold):
    windows, labels = test
    interpreter = tf.lite.Interpreter(model_content=model_content, num_threads=1)
    interpreter.allocate_tensors()
    input_index = interpreter.get_input_details()[0]["index"]
    output_index = interpreter.get_output_details()[0]["index"]
    lite_scores = []
    for window in windows:
        interpreter.set_tensor(input_index, window[None])
        interpreter.invoke()
        lite_scores.append(interpreter.get_tensor(output_index).item())
    lite_scores = np.asarray(lite_scores)
    keras_scores = model.predict(windows, verbose=0).ravel()
    errors = np.abs(lite_scores - keras_scores)
    keras_accept = keras_scores >= threshold
    lite_accept = lite_scores >= threshold
    disagreements = np.flatnonzero(keras_accept != lite_accept)
    owners = labels == 1
    return {
        "test_windows": len(windows),
        "owner_test_windows": int(owners.sum()),
        "max_abs_score_error": float(errors.max()),
        "mean_abs_score_error": float(errors.mean()),
        "score_tolerance": SCORE_TOLERANCE,
        "decision_disagreement_indices": disagreements.tolist(),
        "tflite_far": float(lite_accept[~owners].mean()),
        "tflite_frr": float((~lite_accept[owners]).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, default=Path("results/wisdm_control.json"))
    parser.add_argument("--owner", default="32")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path(f"results/wisdm_cnn_owner{args.owner}.tflite")
    trial = json.loads(args.trial.read_text())
    run = next((item for item in trial["runs"] if item["owner"] == args.owner), None)
    if run is None:
        parser.error(f"Owner {args.owner} is missing from the trial file.")

    tf.config.experimental.enable_op_determinism()
    parts = load_splits(args.data)
    train, validation, test = [
        dataset(parts, args.owner, ids, split) for split, ids in enumerate(run["stranger_ids"])
    ]
    model, threshold = fit_and_calibrate("cnn", 2, train, validation, run["seed"], trial["epochs"])
    if not np.isfinite(threshold):
        raise RuntimeError("Validation selected a reject-all threshold.")
    content = convert(model)
    parity = verify(model, content, test, threshold)
    metadata = {
        "owner": args.owner,
        "trial": args.trial.name,
        "training_seed": run["seed"],
        "tensorflow": tf.__version__,
        "input": {"shape": [1, WINDOW, 3], "dtype": "float32", "channels": ["ax", "ay", "az"],
                  "sample_rate_hz": FS, "window_seconds": WINDOW / FS},
        "output": {"shape": [1, 1], "dtype": "float32", "threshold": threshold},
        "bytes": len(content),
        "parity": parity,
    }
    print(json.dumps(metadata, indent=2))
    if not parity["max_abs_score_error"] <= SCORE_TOLERANCE or parity["decision_disagreement_indices"]:
        raise RuntimeError("TensorFlow Lite failed score or decision parity on the test set.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(content)
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
