"""Stream int8 sEMG (+ optional IMU) samples to the nRF board over UART.

The board owns windowing: it buffers individual samples and emits one
prediction per flushed window. This script sends model-ready int8 samples
quantized with the model's own input scales and compares predictions with the
ground-truth NinaPro labels.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from .stream import (
    SerialTransport,
    StreamProfile,
    load_stream_data,
    run_stream,
    select_window_indices,
    stream_range_for_windows,
)
from .utils import pkg_root


def main() -> None:
    ap = argparse.ArgumentParser(description="Stream int8 samples to nRF board and verify predictions")
    ap.add_argument("--port", type=str, default="/dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--model-io", type=Path, required=True, help="model_io_*.json written by quantize_int8")
    ap.add_argument("--metrics", type=Path, required=True, help="train_metrics_*.json")
    ap.add_argument("--data-root", type=Path, default=pkg_root() / "data")
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--split", choices=["all", "train", "val", "test"], default="all")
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

    transport = SerialTransport(args.port, args.baud)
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
    for pred in run.predictions:
        idx = int(pred.global_start // profile.hop)
        if idx not in selected:
            continue
        if idx >= data.labels.shape[0] or data.window_starts[idx] != pred.global_start:
            continue
        true = int(data.labels[idx])
        total += 1
        if pred.cls == true:
            correct += 1
        else:
            print(
                f"window {idx} (start {pred.global_start}): "
                f"true={true} pred={pred.cls} MISMATCH",
                flush=True,
            )

    acc = correct / max(1, total)
    print(f"\nDone: {correct}/{total} correct ({acc:.4f}), {total / max(dt, 1e-9):.1f} windows/sec", flush=True)
    print(f"predictions={len(run.predictions)} acks={run.acks}", flush=True)
    if run.inf_ms:
        print(
            f"firmware inf_ms: n={len(run.inf_ms)} mean={np.mean(run.inf_ms):.1f} "
            f"min={min(run.inf_ms)} max={max(run.inf_ms)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
