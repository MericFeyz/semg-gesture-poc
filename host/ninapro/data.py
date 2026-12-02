"""NinaPro DB2 -> windowed sEMG (+ optional IMU) dataset for one subject/exercise.

The IMU is kept at its own rate instead of being interpolated up to the sEMG
rate.  A 400-sample (200 ms) sEMG window is paired with a shorter IMU window:
``400 // imu_decimation`` samples.  With the default decimation of 10 (2 kHz ->
200 Hz) that is a [40, 3] IMU tensor per sEMG window.  This preserves the
actual information content of the IMU and keeps the MCU's IMU branch cheap.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import signal

from .loader import load_subjects
from .utils import pkg_root
from .windowing import channel_statistics, standardize, window_signal

# NinaPro DB2 is sampled at 2 kHz.
FS = 2000
NUM_EMG_CHANNELS = 12
NUM_IMU_AXES = 3
NUM_IMU_ELECTRODES = 12

# 400 samples @ 2 kHz == 200 ms; stride 200 == 50% overlap.
WINDOW_SIZE = 400
STRIDE = 200

# One electrode (x, y, z) by default.  Toggle this tuple to use more electrodes;
# the model and firmware shapes follow the exported model.
IMU_ELECTRODE_IDS: tuple[int, ...] = (0,)
IMU_DECIMATION = 10  # 2 kHz -> 200 Hz; must divide WINDOW_SIZE and STRIDE

# sEMG decimation: 1 keeps 2 kHz; 2 -> 1 kHz, 4 -> 500 Hz.  Windows stay 200 ms
# long, so the sEMG input becomes [WINDOW_SIZE // k, 12].  Decimation is preceded
# by a causal anti-aliasing low-pass (what a streaming device could run).
EMG_DECIMATION = 1
EMG_AA_ORDER = 8
EMG_AA_FRACTION = 0.8  # cutoff as a fraction of the decimated Nyquist frequency

# The DB2 `acc` signal is a linear interpolation of the native 148 Hz sensor
# stream.  Native sample j sits at this 2 kHz index:
#     round(NATIVE_IMU_PHASE + j * NATIVE_IMU_PERIOD)
NATIVE_IMU_FS = 148
NATIVE_IMU_PHASE = 11.27
NATIVE_IMU_PERIOD = 13.5135
NATIVE_IMU_WINDOW = 30  # 30 samples ~= 202.7 ms; 29 samples ~= 195.9 ms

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
    window_starts: np.ndarray  # int64 [N]
    window_split: np.ndarray  # str array [N]
    imu_decimation: int
    imu_electrode_ids: tuple[int, ...]
    imu_native: bool = False
    imu_native_window: int | None = None
    imu_fs: float = 0.0
    imu_shape: tuple[int, int] | None = None
    x_imu_train: np.ndarray | None = None  # float32 [N, T_imu, C_imu]
    x_imu_val: np.ndarray | None = None
    x_imu_test: np.ndarray | None = None
    imu_mean: np.ndarray | None = None
    imu_std: np.ndarray | None = None
    emg_decimation: int = 1
    emg_fs: float = float(FS)


def _antialias_emg(emg: np.ndarray, decimation: int) -> np.ndarray:
    """Causal Butterworth low-pass below the decimated Nyquist frequency."""
    cutoff = EMG_AA_FRACTION * (FS / decimation) / 2.0
    sos = signal.butter(EMG_AA_ORDER, cutoff, btype="low", fs=FS, output="sos")
    return signal.sosfilt(sos, emg.astype(np.float64), axis=0).astype(np.float32)


def _dominant(values: np.ndarray) -> int:
    vals, counts = np.unique(values, return_counts=True)
    return int(vals[np.argmax(counts)])


def imu_columns(electrode_ids: tuple[int, ...]) -> list[int]:
    """Triplet-major column indices for the selected IMU electrodes."""
    cols: list[int] = []
    for e in electrode_ids:
        if not 0 <= e < NUM_IMU_ELECTRODES:
            raise ValueError(f"IMU electrode id out of range: {e}")
        base = NUM_IMU_AXES * e
        cols.extend([base, base + 1, base + 2])
    return cols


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


def _imu_windows(
    acc: np.ndarray,
    window_starts: np.ndarray,
    *,
    imu_decimation: int,
    imu_window_size: int,
    electrode_ids: tuple[int, ...],
) -> np.ndarray:
    cols = imu_columns(electrode_ids)
    acc_dec = np.asarray(acc[:, cols], dtype=np.float32)[::imu_decimation]
    out = np.empty(
        (window_starts.shape[0], imu_window_size, len(cols)), dtype=np.float32
    )
    for i, s in enumerate(window_starts):
        i0 = int(s) // imu_decimation
        i1 = i0 + imu_window_size
        if i1 > acc_dec.shape[0]:
            raise ValueError(
                f"IMU window out of range at sEMG window {i}: "
                f"need [{i0}, {i1}) but decimated acc has {acc_dec.shape[0]} samples"
            )
        out[i] = acc_dec[i0:i1]
    return out


def _native_imu_positions(n_samples: int) -> np.ndarray:
    """2 kHz indices of the native 148 Hz IMU samples."""
    j_max = int(np.ceil((n_samples - 1 - NATIVE_IMU_PHASE) / NATIVE_IMU_PERIOD))
    j = np.arange(max(0, j_max + 1), dtype=np.float64)
    pos = np.rint(NATIVE_IMU_PHASE + j * NATIVE_IMU_PERIOD).astype(np.int64)
    return pos[(pos >= 0) & (pos < n_samples)]


def _imu_windows_native(
    acc: np.ndarray,
    window_starts: np.ndarray,
    *,
    window_size: int,
    imu_window_size: int,
    electrode_ids: tuple[int, ...],
) -> np.ndarray:
    """Pair each sEMG window with fixed-length samples from the native 148 Hz grid.

    The native samples are centered on the 200 ms sEMG window.  A 29-sample
    window fits inside 200 ms; a 30-sample window is 202.7 ms and is clipped to
    the signal bounds at the very first/last windows.
    """
    cols = imu_columns(electrode_ids)
    positions = _native_imu_positions(acc.shape[0])
    if positions.size < imu_window_size:
        raise ValueError(
            f"not enough native IMU samples for window={imu_window_size}: "
            f"found {positions.size}"
        )
    out = np.empty(
        (window_starts.shape[0], imu_window_size, len(cols)), dtype=np.float32
    )
    for i, s in enumerate(window_starts):
        j0 = int(
            round(
                (float(s) + window_size / 2.0 - NATIVE_IMU_PHASE) / NATIVE_IMU_PERIOD
                - (imu_window_size - 1) / 2.0
            )
        )
        j0 = min(max(j0, 0), positions.size - imu_window_size)
        idx = positions[j0 : j0 + imu_window_size]
        out[i] = acc[idx][:, cols]
    return out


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
    include_imu: bool = False,
    imu_decimation: int = IMU_DECIMATION,
    imu_native: bool = False,
    imu_native_window: int = NATIVE_IMU_WINDOW,
    imu_electrode_ids: tuple[int, ...] = IMU_ELECTRODE_IDS,
    emg_decimation: int = EMG_DECIMATION,
) -> NinaProData:
    """Load a subject, window the EMG (+ optional IMU), and split by repetition.

    sEMG windows are per-channel z-score standardized using statistics fitted on
    the training set only (``channel_mean`` / ``channel_std``, shape [12]).
    When ``include_imu`` is true, paired IMU windows are built either by integer
    decimation (``acc[::imu_decimation]``) or, with ``imu_native``, from the
    native 148 Hz grid.  Separate per-channel statistics are fitted on the
    training split only.

    Split is repetition-aware: each movement is repeated several times in the
    recording, so holding out whole repetitions prevents train/test leakage.
    Rest windows (``rerepetition == 0``) are split temporally 70/15/15.
    """
    if data_root is None:
        data_root = pkg_root() / "data"

    if emg_decimation < 1 or window_size % emg_decimation != 0 or stride % emg_decimation != 0:
        raise ValueError(
            "window_size and stride must be divisible by emg_decimation "
            f"(got window={window_size}, stride={stride}, k={emg_decimation})"
        )

    if include_imu:
        if imu_native:
            if imu_native_window <= 0:
                raise ValueError(f"imu_native_window must be positive, got {imu_native_window}")
        elif window_size % imu_decimation != 0 or stride % imu_decimation != 0:
            raise ValueError(
                "window_size and stride must be divisible by imu_decimation "
                f"(got window={window_size}, stride={stride}, k={imu_decimation})"
            )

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

    # Windows (and labels/splits below) stay on the 2 kHz grid; decimated sEMG
    # keeps every k-th sample of the anti-aliased signal inside each window.
    emg_for_windows = _antialias_emg(emg, emg_decimation) if emg_decimation > 1 else emg
    windows = window_signal(emg_for_windows, window_size=window_size, stride=stride)
    if emg_decimation > 1:
        windows = np.ascontiguousarray(windows[:, ::emg_decimation])
    window_starts = np.arange(0, n - window_size + 1, stride, dtype=np.int64)
    if windows.shape[0] != window_starts.shape[0]:
        raise ValueError("window count mismatch")

    ys = []
    for s in window_starts:
        ys.append(_dominant(restimulus[s : s + window_size]))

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

    x_imu = None
    imu_mean = None
    imu_std = None
    imu_shape = None
    imu_fs = 0.0
    if include_imu:
        acc = np.asarray(file_data["acc"], dtype=np.float32)
        if acc.ndim != 2 or acc.shape[1] != NUM_IMU_ELECTRODES * NUM_IMU_AXES:
            raise ValueError(f"Unexpected acc shape: {acc.shape}")
        if acc.shape[0] != n:
            raise ValueError("acc / emg length mismatch")
        imu_window_size = imu_native_window if imu_native else window_size // imu_decimation
        imu_fs = float(NATIVE_IMU_FS) if imu_native else float(FS // imu_decimation)
        if imu_native:
            imu_windows = _imu_windows_native(
                acc,
                window_starts,
                window_size=window_size,
                imu_window_size=imu_window_size,
                electrode_ids=imu_electrode_ids,
            )
        else:
            imu_windows = _imu_windows(
                acc,
                window_starts,
                imu_decimation=imu_decimation,
                imu_window_size=imu_window_size,
                electrode_ids=imu_electrode_ids,
            )
        imu_mean, imu_std = channel_statistics(imu_windows[tr])
        x_imu = standardize(imu_windows, imu_mean, imu_std).astype(np.float32)
        imu_shape = (imu_window_size, imu_windows.shape[2])

    print(f"\nWindows: {x.shape[0]} total")
    print(f"  train: {int(tr.sum())}, val: {int(va.sum())}, test: {int(te.sum())}")
    print(f"  classes: {len(unique_labels)} (labels {unique_labels.tolist()})")
    if include_imu:
        source = (
            f"native=148 Hz, window_samples={imu_native_window}"
            if imu_native
            else f"decimation={imu_decimation} ({FS // imu_decimation} Hz)"
        )
        print(
            f"  IMU: electrodes={imu_electrode_ids}, {source}, "
            f"window={imu_shape}, channels/electrode=3"
        )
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
        input_shape=(window_size // emg_decimation, NUM_EMG_CHANNELS),
        channel_mean=channel_mean.astype(np.float32),
        channel_std=channel_std.astype(np.float32),
        window_starts=window_starts,
        window_split=split,
        imu_decimation=0 if imu_native else imu_decimation,
        imu_electrode_ids=tuple(imu_electrode_ids),
        imu_native=bool(imu_native) if include_imu else False,
        imu_native_window=imu_native_window if (include_imu and imu_native) else None,
        imu_fs=imu_fs,
        emg_decimation=int(emg_decimation),
        emg_fs=float(FS) / emg_decimation,
        imu_shape=imu_shape,
        x_imu_train=None if x_imu is None else x_imu[tr],
        x_imu_val=None if x_imu is None else x_imu[va],
        x_imu_test=None if x_imu is None else x_imu[te],
        imu_mean=None if imu_mean is None else imu_mean.astype(np.float32),
        imu_std=None if imu_std is None else imu_std.astype(np.float32),
    )
