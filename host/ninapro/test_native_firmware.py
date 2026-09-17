"""Verify the built firmware end-to-end on the host via Zephyr native_sim.

The firmware is built for the ``native_sim/native/64`` board (see the blinky
README). Its ``uart0`` connects to stdin/stdout, so this harness feeds raw sEMG
windows to the native executable's stdin and reads predicted classes from its
stdout, comparing against ground truth. This exercises the real LiteRT Micro
inference path (arena, op resolver, normalization, input layout) without any
hardware.
"""

from __future__ import annotations

import argparse
import os
import select
import subprocess
import sys
from pathlib import Path

import numpy as np

from .loader import load_subjects
from .utils import pkg_root
from .windowing import window_signal

MAGIC = b"SEMG"
NUM_CHANNELS = 12


def _dominant(values: np.ndarray) -> int:
    vals, counts = np.unique(values, return_counts=True)
    return int(vals[np.argmax(counts)])


class LineReader:
    def __init__(self, proc: subprocess.Popen):
        self.fd = proc.stdout.fileno()
        os.set_blocking(self.fd, False)
        self.buf = b""

    def readline(self, timeout: float = 10.0) -> bytes | None:
        while b"\n" not in self.buf:
            r, _, _ = select.select([self.fd], [], [], timeout)
            if not r:
                return None
            try:
                chunk = os.read(self.fd, 65536)
            except BlockingIOError:
                return None
            if chunk == b"":
                return None
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return line


def build_frame(window: np.ndarray) -> bytes:
    if window.dtype != np.float32:
        window = window.astype(np.float32)
    return MAGIC + window.tobytes(order="C")


def main() -> None:
    ap = argparse.ArgumentParser(description="Test firmware on native_sim")
    ap.add_argument("--exe", type=Path, required=True, help="path to zephyr.exe (native_sim build)")
    ap.add_argument("--data-root", type=Path, default=pkg_root() / "data")
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--window-size", type=int, default=400)
    ap.add_argument("--stride", type=int, default=200)
    ap.add_argument("--num-windows", type=int, default=100)
    args = ap.parse_args()

    raw = load_subjects([args.subject], exercises=(1,), parent_dir=str(args.data_root))
    fd = raw[next(iter(raw))]
    emg = np.asarray(fd["emg"], dtype=np.float32)
    restimulus = np.asarray(fd["restimulus"], dtype=np.int64).ravel()

    windows = window_signal(emg, window_size=args.window_size, stride=args.stride)
    labels = np.array(
        [_dominant(restimulus[i * args.stride : i * args.stride + args.window_size])
         for i in range(windows.shape[0])],
        dtype=np.int64,
    )

    proc = subprocess.Popen([str(args.exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    reader = LineReader(proc)

    try:
        while True:
            line = reader.readline(10.0)
            if line is None:
                break
            if b"READY" in line:
                break

        idxs = np.arange(0, len(windows), max(1, len(windows) // args.num_windows))[: args.num_windows]
        correct = 0
        total = 0
        for idx in idxs:
            proc.stdin.write(build_frame(windows[idx]))
            proc.stdin.flush()
            resp = None
            while True:
                line = reader.readline(10.0)
                if line is None:
                    break
                # SEMG_DEBUG builds append D:/DBG: diagnostic lines; skip them
                # so each window is matched with its own protocol line.
                if line.startswith(b"D:") or line.startswith(b"DBG:") or line.startswith(b"ERR:"):
                    continue
                resp = line
                break
            if resp is None:
                print(f"window {idx}: TIMEOUT (true {labels[idx]})", flush=True)
                continue
            parts = resp.decode("utf-8", "replace").strip().split()
            pred = int(parts[0]) if parts and parts[0].lstrip("-").isdigit() else None
            true = int(labels[idx])
            total += 1
            if pred == true:
                correct += 1
            if pred != true:
                print(f"window {idx}: true={true} pred={pred} MISMATCH", flush=True)

        print(f"\nACCURACY: {correct}/{total} = {correct / max(1, total):.4f}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
