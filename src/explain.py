"""Temporal Grad-CAM for the binary IMU classifier."""

import tensorflow as tf


def temporal_gradcam(model, windows, target_owner):
    """Return per-window maps on the last Conv1D grid with values in [0, 1].

    A target of True explains evidence for the owner. False uses the
    negative owner logit to explain evidence for the stranger.
    """
    conv = next(layer for layer in reversed(model.layers) if isinstance(layer, tf.keras.layers.Conv1D))
    head = model.layers[-1]
    probe = tf.keras.Model(model.inputs, [conv.output, head.input])
    windows = tf.convert_to_tensor(windows, dtype=tf.float32)
    signs = tf.where(tf.reshape(target_owner, [-1]), 1.0, -1.0)
    with tf.GradientTape() as tape:
        tape.watch(windows)
        activations, features = probe(windows, training=False)
        logits = tf.squeeze(tf.matmul(features, head.kernel) + head.bias, axis=-1)
        target = tf.reduce_sum(signs * logits)
    gradients = tape.gradient(target, activations)
    weights = tf.reduce_mean(gradients, axis=1, keepdims=True)
    maps = tf.nn.relu(tf.reduce_sum(activations * weights, axis=-1))
    return tf.math.divide_no_nan(maps, tf.reduce_max(maps, axis=1, keepdims=True))
