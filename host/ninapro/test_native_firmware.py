"""Verify the built firmware end-to-end via Zephyr native_sim.

The firmware owns windowing now, so this harness streams int8 samples rather
than pre-cut windows. It streams the contiguous range covering the selected
windows and compares each MCU prediction with ground truth.
"""

from __future__ import annotations

import argparse
import os
import select
import subprocess
import time
from pathlib import Path

import numpy as np

from .stream import (
    StreamProfile,
    load_stream_data,
    run_stream,
    select_window_indices,
    stream_range_for_windows,
)
from .utils import pkg_root


class ProcessTransport:
    def __init__(self, exe: Path):
        self.proc = subprocess.Popen(
            [str(exe)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.fd = self.proc.stdout.fileno()
        os.set_blocking(self.fd, False)
        self.buf = b""

    def write(self, data: bytes) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(data)
        self.proc.stdin.flush()

    def readline(self, timeout: float = 10.0) -> str | None:
        deadline = time.monotonic() + timeout
        while b"\n" not in self.buf:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            ready, _, _ = select.select([self.fd], [], [], remaining)
            if not ready:
                return None
            try:
                chunk = os.read(self.fd, 65536)
            except BlockingIOError:
                return None
            if chunk == b"":
                return None
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return line.decode("utf-8", "replace")

    def close(self) -> None:
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def main() -> None:
    ap = argparse.ArgumentParser(description="Test firmware on native_sim with int8 sample streaming")
    ap.add_argument("--exe", type=Path, required=True, help="path to zephyr.exe (native_sim build)")
    ap.add_argument("--model-io", type=Path, required=True, help="model_io_*.json written by quantize_int8")
    ap.add_argument("--metrics", type=Path, required=True, help="train_metrics_*.json")
    ap.add_argument("--data-root", type=Path, default=pkg_root() / "data")
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--split", choices=["all", "train", "val", "test"], default="test")
    ap.add_argument("--start", type=int, default=0, help="first window index within the split")
    ap.add_argument("--num-windows", type=int, default=0, help="0 = all selected windows")
    ap.add_argument("--timeout", type=float, default=30.0)
    args = ap.parse_args()

    profile = StreamProfile.from_model_io(args.model_io)
    data = load_stream_data(
        data_root=args.data_root,
        subject=args.subject,
        profile=profile,
        metrics_path=args.metrics,
    )
    idxs = select_window_indices(data, args.split, args.start, args.num_windows)
    start_sample, end_sample = stream_range_for_windows(profile, data, idxs)
    selected = set(int(v) for v in idxs)

    transport = ProcessTransport(args.exe)
    t0 = time.monotonic()
    try:
        run = run_stream(
            transport,
            profile,
            data,
            start_sample=start_sample,
            end_sample=end_sample,
            timeout=args.timeout,
        )
    finally:
        transport.close()
    dt = time.monotonic() - t0

    correct = 0
    total = 0
    evaluated = 0
    for pred in run.predictions:
        idx = int(pred.global_start // profile.hop)
        if idx not in selected:
            continue
        if idx >= data.labels.shape[0] or data.window_starts[idx] != pred.global_start:
            print(f"window start {pred.global_start}: no matching window grid entry")
            continue
        true = int(data.labels[idx])
        total += 1
        evaluated += 1
        if pred.cls == true:
            correct += 1
        else:
            print(
                f"window {idx} (start {pred.global_start}): "
                f"true={true} pred={pred.cls} MISMATCH",
                flush=True,
            )

    acc = correct / max(1, total)
    print(f"\nACCURACY: {correct}/{total} = {acc:.4f}", flush=True)
    print(
        f"predictions={len(run.predictions)} evaluated={evaluated} acks={run.acks} "
        f"wall={dt:.1f}s ({evaluated / max(dt, 1e-9):.1f} windows/s)",
        flush=True,
    )
    if run.inf_ms:
        print(
            f"firmware inf_ms: n={len(run.inf_ms)} mean={np.mean(run.inf_ms):.1f} "
            f"min={min(run.inf_ms)} max={max(run.inf_ms)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
