"""Stream raw NinaPro DB2 sEMG windows to the nRF board over UART.

The board runs the exported TFLite model (LiteRT Micro). This script sends raw
12-channel windows (little-endian float32) framed by a 4-byte magic and reads
back the predicted class, comparing against the ground-truth label.

Protocol (host -> board):
    magic: b"SEMG"
    data:  window_size * 12 float32, time-major

Protocol (board -> host):
    "<index> <name>\n"
"""

from __future__ import annotations

import argparse
import struct
import time
from pathlib import Path

import numpy as np

from .data import window_split
from .loader import load_subjects
from .utils import pkg_root
from .windowing import window_signal

MAGIC = b"SEMG"
NUM_CHANNELS = 12

# Baked into the firmware (see artifacts/train_metrics.json); used here only to
# report class names for readability.
CLASS_NAMES = [
    "Rest", "Movement_1", "Movement_2", "Movement_3", "Movement_4",
    "Movement_5", "Movement_6", "Movement_7", "Movement_8", "Movement_9",
    "Movement_10", "Movement_11", "Movement_12", "Movement_13", "Movement_14",
    "Movement_15", "Movement_16", "Movement_17",
]


def build_frame(window: np.ndarray) -> bytes:
    """Serialize one raw [window_size, 12] float32 window into a frame."""
    if window.dtype != np.float32:
        window = window.astype(np.float32)
    return MAGIC + window.tobytes(order="C")


def parse_response(line: str) -> int | None:
    """Parse a board response line like '3 Movement_3' into the class index."""
    line = line.strip()
    if not line:
        return None
    parts = line.split()
    if not parts:
        return None
    try:
        return int(parts[0])
    except ValueError:
        return None


def _dominant(values: np.ndarray) -> int:
    vals, counts = np.unique(values, return_counts=True)
    return int(vals[np.argmax(counts)])


def load_raw_windows(data_root: Path, subject: int, window_size: int, stride: int):
    raw = load_subjects([subject], exercises=(1,), parent_dir=str(data_root))
    file_data = raw[next(iter(raw))]
    emg = np.asarray(file_data["emg"], dtype=np.float32)
    restimulus = np.asarray(file_data["restimulus"], dtype=np.int64).ravel()
    rerepetition = np.asarray(file_data["rerepetition"], dtype=np.int64).ravel()

    windows = window_signal(emg, window_size=window_size, stride=stride)
    labels = np.array(
        [_dominant(restimulus[i * stride : i * stride + window_size]) for i in range(windows.shape[0])],
        dtype=np.int64,
    )
    split = window_split(
        restimulus,
        rerepetition,
        windows.shape[0],
        window_size=window_size,
        stride=stride,
    )
    return windows, labels, split


def main() -> None:
    ap = argparse.ArgumentParser(description="Stream sEMG windows to nRF board and verify predictions")
    ap.add_argument("--port", type=str, default="/dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--data-root", type=Path, default=pkg_root() / "data")
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--window-size", type=int, default=400)
    ap.add_argument("--stride", type=int, default=200)
    ap.add_argument("--num-windows", type=int, default=0, help="0 = all windows")
    ap.add_argument("--start", type=int, default=0, help="first window index")
    ap.add_argument("--skip-rest", action="store_true", help="only stream non-rest windows")
    ap.add_argument("--split", choices=["all", "train", "val", "test"], default="all",
                    help="restrict to one dataset split (default: all windows). "
                         "'test' matches the held-out set used by eval_tflite "
                         "(repetition 6 + temporal rest-test slice).")
    args = ap.parse_args()

    try:
        import serial  # noqa: PLC0415
    except ImportError:
        raise SystemExit("pyserial is required: pip install pyserial")

    windows, labels, split = load_raw_windows(args.data_root, args.subject, args.window_size, args.stride)
    print(f"Loaded {windows.shape[0]} windows of shape {windows.shape[1:]}")

    idxs = np.arange(len(windows))
    if args.split != "all":
        idxs = idxs[split == args.split]
    if args.skip_rest:
        idxs = idxs[labels[idxs] != 0]
    idxs = idxs[args.start :]
    if args.num_windows > 0:
        idxs = idxs[: args.num_windows]

    ser = serial.Serial(args.port, args.baud, timeout=5)
    # Drain any stale bytes and wait for READY.
    ser.reset_input_buffer()
    ready = ser.readline().decode("utf-8", "replace").strip()
    print(f"Board: {ready}")

    correct = 0
    total = 0
    t0 = time.time()
    for n, idx in enumerate(idxs):
        frame = build_frame(windows[idx])
        ser.write(frame)
        # SEMG_DEBUG builds append D:/DBG: diagnostic lines after the protocol
        # line (and ERR: lines on failure); skip them so each window is matched
        # with its own "<class> <name>" reply.
        resp = ""
        for _ in range(10):
            resp = ser.readline().decode("utf-8", "replace").strip()
            if resp and not resp.startswith(("D:", "DBG:", "ERR:")):
                break
        pred = parse_response(resp)
        true = int(labels[idx])
        total += 1
        if pred is not None and pred == true:
            correct += 1
        if n % 100 == 0 or pred is None or pred != true:
            name = CLASS_NAMES[true] if 0 <= true < len(CLASS_NAMES) else str(true)
            pname = CLASS_NAMES[pred] if pred is not None and 0 <= pred < len(CLASS_NAMES) else str(pred)
            print(f"window {idx}: true={name} pred={pname} {'OK' if pred == true else 'MISMATCH'}")

    dt = time.time() - t0
    acc = correct / max(1, total)
    print(f"\nDone: {correct}/{total} correct ({acc:.4f}), {total/max(dt,1e-9):.1f} windows/sec")
    ser.close()


if __name__ == "__main__":
    main()
