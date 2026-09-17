"""NinaPro DB2 -> windowed sEMG dataset for a single subject / single exercise."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .loader import load_subjects
from .utils import pkg_root
from .windowing import channel_statistics, standardize, window_signal

# NinaPro DB2 is sampled at 2 kHz.
FS = 2000
NUM_EMG_CHANNELS = 12

# 400 samples @ 2 kHz == 200 ms; stride 200 == 50% overlap.
WINDOW_SIZE = 400
STRIDE = 200

# restimulus == 0 is the rest state. We keep it as a class (18 total for exercise 1).
REST_LABEL = 0


@dataclass(frozen=True)
class NinaProData:
    x_train: np.ndarray  # float32 [N, 400, 12]
    y_train: np.ndarray  # int32   [N]
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    class_names: list[str]
    label_to_idx: dict[int, int]
    idx_to_label: np.ndarray
    input_shape: tuple[int, int]
    channel_mean: np.ndarray  # float32 [12]
    channel_std: np.ndarray  # float32 [12]


def _dominant(values: np.ndarray) -> int:
    vals, counts = np.unique(values, return_counts=True)
    return int(vals[np.argmax(counts)])


def window_split(
    restimulus: np.ndarray,
    rerepetition: np.ndarray,
    n_windows: int,
    window_size: int = WINDOW_SIZE,
    stride: int = STRIDE,
    train_reps: tuple[int, ...] = (1, 2, 3, 4),
    val_reps: tuple[int, ...] = (5,),
    test_reps: tuple[int, ...] = (6,),
) -> np.ndarray:
    """Per-window split labels ("train"/"val"/"test") for `n_windows` windows.

    Same rules as :func:`build_dataset`: dominant `rerepetition` per window
    maps to train/val/test, and rest windows (repetition 0) are split
    temporally 70/15/15 so every split sees rest.
    """
    split = []
    for i in range(n_windows):
        rep = _dominant(rerepetition[i * stride : i * stride + window_size])
        if rep in train_reps:
            split.append("train")
        elif rep in val_reps:
            split.append("val")
        elif rep in test_reps:
            split.append("test")
        else:
            split.append("rest")

    rest_idx = np.where(np.array(split) == "rest")[0]
    for j, idx in enumerate(rest_idx):
        pos = j / max(1, len(rest_idx))
        if pos < 0.70:
            split[idx] = "train"
        elif pos < 0.85:
            split[idx] = "val"
        else:
            split[idx] = "test"

    return np.array(split)


def build_dataset(
    *,
    data_root: Path | None = None,
    subject: int = 1,
    exercises: tuple[int, ...] = (1,),
    window_size: int = WINDOW_SIZE,
    stride: int = STRIDE,
    train_reps: tuple[int, ...] = (1, 2, 3, 4),
    val_reps: tuple[int, ...] = (5,),
    test_reps: tuple[int, ...] = (6,),
) -> NinaProData:
    """Load a subject, window the EMG, and split by repetition.

    Windows are per-channel z-score standardized using statistics fitted on the
    training set only (``channel_mean`` / ``channel_std``, shape [12]). These
    constants are portable to the MCU, where the same ``(x - mean) / std`` is
    applied per channel.
    Split is repetition-aware: each movement is repeated several times in the
    recording, so holding out whole repetitions prevents train/test leakage.
    Rest windows (``rerepetition == 0``) are split temporally 70/15/15.
    """
    if data_root is None:
        data_root = pkg_root() / "data"

    raw = load_subjects([subject], exercises=exercises, parent_dir=str(data_root))
    if not raw:
        raise SystemExit("No data loaded. Check data_root and subject id.")

    # There should be exactly one file for a single subject + single exercise.
    file_key = next(iter(raw))
    file_data = raw[file_key]

    emg = np.asarray(file_data["emg"], dtype=np.float32)
    restimulus = np.asarray(file_data["restimulus"], dtype=np.int64).ravel()
    rerepetition = np.asarray(file_data["rerepetition"], dtype=np.int64).ravel()

    if emg.ndim != 2 or emg.shape[1] != NUM_EMG_CHANNELS:
        raise ValueError(f"Unexpected emg shape: {emg.shape}")
    n = emg.shape[0]
    if restimulus.shape[0] != n or rerepetition.shape[0] != n:
        raise ValueError("emg / restimulus / rerepetition length mismatch")

    windows = window_signal(emg, window_size=window_size, stride=stride)

    ys = []
    for i in range(windows.shape[0]):
        ys.append(_dominant(restimulus[i * stride : i * stride + window_size]))

    y = np.array(ys, dtype=np.int64)
    split = window_split(
        restimulus,
        rerepetition,
        windows.shape[0],
        window_size=window_size,
        stride=stride,
        train_reps=train_reps,
        val_reps=val_reps,
        test_reps=test_reps,
    )
    tr = split == "train"
    va = split == "val"
    te = split == "test"

    # Per-channel z-score using statistics fitted on the TRAIN split only.
    channel_mean, channel_std = channel_statistics(windows[tr])
    x = standardize(windows, channel_mean, channel_std).astype(np.float32)

    # Build label mapping from the full label set (rest included).
    unique_labels = np.sort(np.unique(y))
    label_to_idx = {int(l): i for i, l in enumerate(unique_labels)}
    idx_to_label = unique_labels.astype(np.int64)
    y_idx = np.array([label_to_idx[int(v)] for v in y], dtype=np.int64)

    class_names = ["Rest"] + [f"Movement_{int(l)}" for l in unique_labels if int(l) != REST_LABEL]

    if len(class_names) != len(unique_labels):
        raise ValueError(f"Label mapping mismatch: {unique_labels} vs {class_names}")

    print(f"\nWindows: {x.shape[0]} total")
    print(f"  train: {int(tr.sum())}, val: {int(va.sum())}, test: {int(te.sum())}")
    print(f"  classes: {len(unique_labels)} (labels {unique_labels.tolist()})")
    print(f"  class distribution (train/test):")
    for lab in unique_labels:
        c = label_to_idx[int(lab)]
        print(f"    {class_names[c]:>12}  train={int((y_idx[tr] == c).sum()):5d}  val={int((y_idx[va] == c).sum()):5d}  test={int((y_idx[te] == c).sum()):5d}")

    return NinaProData(
        x_train=x[tr],
        y_train=y_idx[tr],
        x_val=x[va],
        y_val=y_idx[va],
        x_test=x[te],
        y_test=y_idx[te],
        class_names=class_names,
        label_to_idx=label_to_idx,
        idx_to_label=idx_to_label,
        input_shape=(window_size, NUM_EMG_CHANNELS),
        channel_mean=channel_mean.astype(np.float32),
        channel_std=channel_std.astype(np.float32),
    )
