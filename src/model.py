"""
model.py
========
CNN-LSTM architecture for gait-based continuous authentication.

Semester 2 milestone: "CNN-LSTM architecture design". Training happens in
Semester 3 ("Model training and software implementation") — this module
only defines and compiles the architecture, it does not train it.

Design rationale (see README.md / Interim Report for the full writeup):
  - Two 1D-convolutional blocks extract local, translation-invariant
    stride-shape features directly from the raw filtered/normalized
    accelerometer + gyroscope axes (no hand-crafted features).
  - A single LSTM layer models the temporal ordering of those features
    across the window, capturing the cyclic structure of the gait signal.
  - The head supports two authentication framings via `task`:
      'binary'      - owner vs. impostor for one specific enrolled user
                       (sigmoid, 1 output) — the framing used for on-device
                       continuous authentication.
      'multiclass'  - closed-set subject identification across all
                       enrolled subjects (softmax, num_classes outputs) —
                       useful during development/evaluation on WISDM/UCI
                       HAR where multiple labeled subjects are available.

Requires TensorFlow (see requirements.txt). Not executed/trained in this
environment — verify locally or in Colab where TensorFlow + the datasets
are available.
"""

from __future__ import annotations

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
except ImportError as exc:  # pragma: no cover - environment without TF
    raise ImportError(
        "TensorFlow is required for model.py. Install it with "
        "`pip install tensorflow` (see requirements.txt)."
    ) from exc


def build_cnn_lstm(
    input_shape: tuple[int, int],
    task: str = "binary",
    num_classes: int = 1,
    conv_filters: tuple[int, int] = (64, 128),
    kernel_size: int = 5,
    lstm_units: int = 128,
    dropout: float = 0.3,
) -> "tf.keras.Model":
    """
    Build (and compile) the CNN-LSTM model.

    Parameters
    ----------
    input_shape : (window_size, n_axes) e.g. (250, 6) for a 5s window at
        50 Hz with 6 IMU axes (ax, ay, az, gx, gy, gz).
    task : 'binary' or 'multiclass' — see module docstring.
    num_classes : only used when task == 'multiclass'.
    """
    if task not in ("binary", "multiclass"):
        raise ValueError("task must be 'binary' or 'multiclass'")

    inputs = layers.Input(shape=input_shape, name="imu_window")

    x = layers.Conv1D(conv_filters[0], kernel_size, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    x = layers.Conv1D(conv_filters[1], kernel_size, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    x = layers.LSTM(lstm_units, return_sequences=False)(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(dropout)(x)

    if task == "binary":
        outputs = layers.Dense(1, activation="sigmoid", name="owner_probability")(x)
        loss = "binary_crossentropy"
        metrics = ["accuracy", tf.keras.metrics.AUC(name="auc")]
    else:
        outputs = layers.Dense(num_classes, activation="softmax", name="subject_probabilities")(x)
        loss = "sparse_categorical_crossentropy"
        metrics = ["accuracy"]

    model = models.Model(inputs=inputs, outputs=outputs, name="gait_cnn_lstm")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss=loss, metrics=metrics)
    return model


if __name__ == "__main__":
    # quick manual smoke test (requires TensorFlow): python -m src.model
    model = build_cnn_lstm(input_shape=(250, 6), task="binary")
    model.summary()
