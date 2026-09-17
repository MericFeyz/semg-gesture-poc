"""Convert the trained float32 sEMG model to a full-int8 TFLite model.

Uses a subset of the z-scored *training* windows as the representative dataset
so the input quantization range matches the firmware's normalization output.
Output is int8 as well, so on-device inference is integer-only and eligible
for CMSIS-NN optimized kernels.

Outputs ``artifacts/model_int8.tflite``. Evaluate with:

    .venv/bin/python -m ninapro.eval_tflite --model artifacts/model_int8.tflite
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .data import build_dataset
from .tflite import (
    convert_saved_model_to_int8_tflite,
    write_bytes,
)
from .utils import pkg_root


def main() -> None:
    ap = argparse.ArgumentParser(description="Quantize saved_model to full-int8 TFLite")
    ap.add_argument("--saved-model", type=Path, default=pkg_root() / "artifacts" / "saved_model")
    ap.add_argument("--data-root", type=Path, default=pkg_root() / "data")
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--num-representative", type=int, default=500,
                    help="windows used to calibrate activation ranges")
    ap.add_argument("--out", type=Path, default=pkg_root() / "artifacts" / "model_int8.tflite")
    args = ap.parse_args()

    ds = build_dataset(data_root=args.data_root, subject=args.subject)
    n = min(args.num_representative, len(ds.x_train))
    idx = np.linspace(0, len(ds.x_train) - 1, n).astype(int)
    # The SavedModel has a fixed batch dim of 1, so calibration samples must
    # carry it: [400, 12] -> [1, 400, 12].
    representative = [ds.x_train[i][None, ...] for i in idx]
    print(f"Calibrating int8 ranges with {n} normalized training windows "
          f"from {len(ds.x_train)} available")

    model_bytes = convert_saved_model_to_int8_tflite(
        args.saved_model, representative_samples=representative)
    write_bytes(args.out, model_bytes)
    print(f"Wrote {args.out} ({len(model_bytes)} bytes; "
          f"float model is {(pkg_root() / 'artifacts' / 'model_float.tflite').stat().st_size})")


if __name__ == "__main__":
    main()
