"""Small 1D CNN models for sEMG gesture classification (sEMG-only and fusion)."""

from __future__ import annotations

import tensorflow as tf


def _global_avg_pool(x: tf.Tensor, name: str) -> tf.Tensor:
    """Mean over time as a full-length average pool.

    The same function as GlobalAveragePooling1D, but TFLite lowers it to
    AVERAGE_POOL_2D (CMSIS-NN) instead of MEAN, which is ~30x cheaper on the
    nRF5340.  The static-shape reshape avoids runtime shape ops.
    """
    x = tf.keras.layers.AveragePooling1D(pool_size=x.shape[1], name=name)(x)
    return tf.keras.layers.Reshape((x.shape[-1],), name=f"{name}_flat")(x)


def _emg_branch(inputs: tf.Tensor) -> tf.Tensor:
    """Existing 3-stage Conv1D branch, returning 128 GAP features."""
    x = tf.keras.layers.Conv1D(32, kernel_size=5, strides=1, padding="same", activation="relu", name="conv1")(inputs)
    x = tf.keras.layers.MaxPool1D(pool_size=4, name="pool1")(x)  # 100 x 32
    x = tf.keras.layers.Dropout(0.3, name="drop1")(x)

    x = tf.keras.layers.Conv1D(64, kernel_size=5, strides=1, padding="same", activation="relu", name="conv2")(x)
    x = tf.keras.layers.MaxPool1D(pool_size=4, name="pool2")(x)  # 25 x 64
    x = tf.keras.layers.Dropout(0.3, name="drop2")(x)

    x = tf.keras.layers.Conv1D(128, kernel_size=3, strides=1, padding="same", activation="relu", name="conv3")(x)
    x = _global_avg_pool(x, "gap")  # 128
    return x


def _imu_branch(inputs: tf.Tensor) -> tf.Tensor:
    """Shallow low-rate IMU branch, returning 16 features.

    The IMU is deliberately narrow: it is a complementary modality, not an
    equal partner to the 12-channel sEMG stream.
    """
    x = tf.keras.layers.Conv1D(16, kernel_size=3, strides=1, padding="same", activation="relu", name="imu_conv1")(inputs)
    x = tf.keras.layers.MaxPool1D(pool_size=2, name="imu_pool1")(x)
    x = tf.keras.layers.Conv1D(32, kernel_size=3, strides=1, padding="same", activation="relu", name="imu_conv2")(x)
    x = _global_avg_pool(x, "imu_gap")  # 32
    x = tf.keras.layers.Dense(16, activation="relu", name="imu_dense16")(x)
    return x


def build_semg_cnn(*, input_shape: tuple[int, int] = (400, 12), num_classes: int = 18) -> tf.keras.Model:
    """Small CNN + FCN (~63k params), sized to fit on a Cortex-M33 with TFLM.

    Input is a single per-channel z-score normalized window of raw EMG shaped
    [400, 12]. Three Conv1D+MaxPool stages with a global average-pooling head
    followed by a two-layer fully-connected network.
    """
    inputs = tf.keras.Input(shape=input_shape, name="emg")
    x = _emg_branch(inputs)

    x = tf.keras.layers.Dense(64, activation="relu", name="dense_64")(x)
    x = tf.keras.layers.Dropout(0.3, name="drop_head")(x)
    logits = tf.keras.layers.Dense(num_classes, name="logits")(x)

    return tf.keras.Model(inputs=inputs, outputs=logits, name="semg_cnn")


def build_fusion_model(
    *,
    emg_shape: tuple[int, int] = (400, 12),
    imu_shape: tuple[int, int] = (40, 3),
    num_classes: int = 18,
) -> tf.keras.Model:
    """Two-input sEMG + low-rate IMU model with late fusion.

    The sEMG branch is identical to :func:`build_semg_cnn`; the IMU branch is a
    shallow Conv1D stack that produces only 16 features before concatenation.
    """
    emg_in = tf.keras.Input(shape=emg_shape, name="emg")
    imu_in = tf.keras.Input(shape=imu_shape, name="imu")

    emg_feat = _emg_branch(emg_in)
    imu_feat = _imu_branch(imu_in)

    x = tf.keras.layers.Concatenate(name="fusion")([emg_feat, imu_feat])
    x = tf.keras.layers.Dense(64, activation="relu", name="dense_64")(x)
    x = tf.keras.layers.Dropout(0.3, name="drop_head")(x)
    logits = tf.keras.layers.Dense(num_classes, name="logits")(x)

    return tf.keras.Model(inputs=[emg_in, imu_in], outputs=logits, name="semg_imu_fusion")


# ---------------------------------------------------------------------------
# TCN alternative for the sEMG branch (model-agnostic study).
#
# Only the sEMG branch changes; the IMU branch (_imu_branch) and the head are
# identical to the CNN fusion model, so the IMU contribution and its cost stay
# fixed across model families.
# ---------------------------------------------------------------------------

TCN_FILTERS = 16
TCN_KERNEL = 5
TCN_DILATIONS = (1, 2, 4, 8)  # receptive field 1 + 4*15 = 61 samples (CNN: 68)
TCN_EMBED = 128  # matches the CNN branch's 128 GAP features


def _tcn_emg_branch(inputs: tf.Tensor) -> tf.Tensor:
    """Causal dilated residual TCN, no temporal pooling, returning 128 features."""
    x = inputs
    for i, d in enumerate(TCN_DILATIONS, start=1):
        y = tf.keras.layers.Conv1D(
            TCN_FILTERS, kernel_size=TCN_KERNEL, dilation_rate=d, padding="causal",
            activation="relu", name=f"tcn{i}_conv",
        )(x)
        y = tf.keras.layers.Dropout(0.2, name=f"tcn{i}_drop")(y)
        skip = x
        if x.shape[-1] != TCN_FILTERS:
            skip = tf.keras.layers.Conv1D(TCN_FILTERS, kernel_size=1, name=f"tcn{i}_skip")(x)
        x = tf.keras.layers.Add(name=f"tcn{i}_add")([y, skip])
    x = _global_avg_pool(x, "tcn_gap")  # 16
    x = tf.keras.layers.Dense(TCN_EMBED, activation="relu", name="tcn_embed")(x)
    return x


def build_semg_tcn(*, input_shape: tuple[int, int] = (400, 12), num_classes: int = 18) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=input_shape, name="emg")
    x = _tcn_emg_branch(inputs)
    x = tf.keras.layers.Dense(64, activation="relu", name="dense_64")(x)
    x = tf.keras.layers.Dropout(0.3, name="drop_head")(x)
    logits = tf.keras.layers.Dense(num_classes, name="logits")(x)
    return tf.keras.Model(inputs=inputs, outputs=logits, name="semg_tcn")


def build_tcn_fusion_model(
    *,
    emg_shape: tuple[int, int] = (400, 12),
    imu_shape: tuple[int, int] = (40, 3),
    num_classes: int = 18,
) -> tf.keras.Model:
    emg_in = tf.keras.Input(shape=emg_shape, name="emg")
    imu_in = tf.keras.Input(shape=imu_shape, name="imu")
    x = tf.keras.layers.Concatenate(name="fusion")([_tcn_emg_branch(emg_in), _imu_branch(imu_in)])
    x = tf.keras.layers.Dense(64, activation="relu", name="dense_64")(x)
    x = tf.keras.layers.Dropout(0.3, name="drop_head")(x)
    logits = tf.keras.layers.Dense(num_classes, name="logits")(x)
    return tf.keras.Model(inputs=[emg_in, imu_in], outputs=logits, name="semg_imu_tcn_fusion")
