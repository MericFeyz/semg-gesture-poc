"""Small 1D CNN + fully-connected network for sEMG gesture classification."""

from __future__ import annotations

import tensorflow as tf


def build_semg_cnn(*, input_shape: tuple[int, int] = (400, 12), num_classes: int = 18) -> tf.keras.Model:
    """Small CNN + FCN (~63k params), sized to fit on a Cortex-M33 with TFLM.

    Input is a single per-channel z-score normalized window of raw EMG shaped
    [400, 12]. Three Conv1D+MaxPool stages with a GlobalAveragePooling head
    followed by a two-layer fully-connected network.
    """
    inputs = tf.keras.Input(shape=input_shape, name="emg")

    x = tf.keras.layers.Conv1D(32, kernel_size=5, strides=1, padding="same", activation="relu", name="conv1")(inputs)
    x = tf.keras.layers.MaxPool1D(pool_size=4, name="pool1")(x)  # 100 x 32
    x = tf.keras.layers.Dropout(0.3)(x)

    x = tf.keras.layers.Conv1D(64, kernel_size=5, strides=1, padding="same", activation="relu", name="conv2")(x)
    x = tf.keras.layers.MaxPool1D(pool_size=4, name="pool2")(x)  # 25 x 64
    x = tf.keras.layers.Dropout(0.3)(x)

    x = tf.keras.layers.Conv1D(128, kernel_size=3, strides=1, padding="same", activation="relu", name="conv3")(x)

    x = tf.keras.layers.GlobalAveragePooling1D(name="gap")(x)  # 128

    x = tf.keras.layers.Dense(64, activation="relu", name="dense_64")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    logits = tf.keras.layers.Dense(num_classes, name="logits")(x)

    return tf.keras.Model(inputs=inputs, outputs=logits, name="semg_cnn")
