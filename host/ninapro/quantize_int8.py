"""Convert a trained float model to full-int8 TFLite and write model IO metadata.

Supports the sEMG-only model (one input) and the sEMG+IMU fusion model (two
inputs).  The representative dataset is drawn from the z-scored *training*
windows, so the input quantization ranges match the host streamer's
``z-score -> int8`` transform.

Outputs ``artifacts/model_<stem>_int8.tflite`` and
``artifacts/model_io_<stem>.json``.  The latter is the single source of truth
for the streamer's input scales/zero-points.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from .data import FS, NATIVE_IMU_FS, NATIVE_IMU_WINDOW, STRIDE, build_dataset
from .tflite import convert_saved_model_to_int8_tflite, get_tflite_inputs, write_bytes
from .utils import pkg_root, write_json


def _stem(
    fusion: bool,
    imu_decimation: int,
    imu_native: bool = False,
    imu_native_window: int = NATIVE_IMU_WINDOW,
    emg_decimation: int = 1,
) -> str:
    suffix = f"_s{emg_decimation}" if emg_decimation > 1 else ""
    if not fusion:
        return f"semg{suffix}"
    if imu_native:
        return f"fusion_native148w{imu_native_window}{suffix}"
    return f"fusion_k{imu_decimation}{suffix}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Quantize a saved model to full-int8 TFLite")
    ap.add_argument("--saved-model", type=Path, default=None)
    ap.add_argument("--float-model", type=Path, default=None,
                    help="float TFLite artifact; used to recover the converter's input order")
    ap.add_argument("--artifacts-dir", type=Path, default=None)
    ap.add_argument("--data-root", type=Path, default=pkg_root() / "data")
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--exercise", type=int, default=1, help="NinaPro DB2 exercise (1/2/3)")
    ap.add_argument("--num-representative", type=int, default=500,
                    help="samples used to calibrate activation ranges")
    ap.add_argument("--fusion", action="store_true", help="two-input sEMG+IMU model")
    ap.add_argument("--imu-decimation", type=int, default=10)
    ap.add_argument("--imu-native", action="store_true",
                    help="model uses the exact 148 Hz native IMU grid")
    ap.add_argument("--native-window", type=int, default=NATIVE_IMU_WINDOW,
                    help="native IMU samples per window (29 or 30)")
    ap.add_argument("--imu-electrodes", type=str, default="0")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--emg-decimation", type=int, default=1)
    args = ap.parse_args()

    artifacts_dir = Path(args.artifacts_dir) if args.artifacts_dir else pkg_root() / "artifacts"
    stem = _stem(args.fusion, args.imu_decimation, args.imu_native, args.native_window,
                 args.emg_decimation)
    saved_model = args.saved_model or (artifacts_dir / f"saved_model_{stem}")
    out = args.out or (artifacts_dir / f"model_{stem}_int8.tflite")
    float_model = args.float_model or (artifacts_dir / f"model_{stem}_float.tflite")

    electrode_ids = tuple(int(v.strip()) for v in args.imu_electrodes.split(",") if v.strip())
    ds = build_dataset(
        data_root=args.data_root,
        subject=args.subject,
        exercises=(args.exercise,),
        include_imu=args.fusion,
        imu_decimation=args.imu_decimation,
        imu_native=args.imu_native,
        imu_native_window=args.native_window,
        imu_electrode_ids=electrode_ids,
        emg_decimation=args.emg_decimation,
    )

    def key_for_shape(shape: tuple[int, ...], name: str = "") -> str:
        tail = tuple(int(v) for v in shape[1:])
        if tail == tuple(ds.input_shape):
            return "emg"
        if ds.imu_shape is not None and tail == tuple(ds.imu_shape):
            return "imu"
        low = name.lower()
        if "imu" in low:
            return "imu"
        if "emg" in low:
            return "emg"
        raise RuntimeError(f"cannot identify input {name} shape={shape}")

    # The TFLite converter may order a multi-input model's inputs differently
    # from the Keras call order. Recover the float model's order and feed the
    # representative dataset in that order.
    if args.fusion and ds.x_imu_train is None:
        raise RuntimeError("fusion requested but IMU training windows were not built")

    float_interp = tf.lite.Interpreter(model_path=str(float_model))
    float_interp.allocate_tensors()
    float_order = [
        key_for_shape(tuple(d["shape"]), str(d.get("name", "")))
        for d in float_interp.get_input_details()
    ]
    if args.fusion:
        if sorted(float_order) != ["emg", "imu"]:
            raise RuntimeError(f"unexpected float model inputs: {float_order}")
    elif float_order != ["emg"]:
        raise RuntimeError(f"unexpected float model inputs: {float_order}")

    candidate_orders = [float_order]
    if args.fusion:
        candidate_orders.append(list(reversed(float_order)))

    n = min(args.num_representative, len(ds.x_train))
    idx = np.linspace(0, len(ds.x_train) - 1, n).astype(int)

    def make_representative(order: list[str]):
        out_samples = []
        for i in idx:
            sample = []
            for key in order:
                if key == "emg":
                    sample.append(ds.x_train[i][None, ...])
                else:
                    sample.append(ds.x_imu_train[i][None, ...])
            out_samples.append(sample)
        return out_samples

    print(f"Calibrating int8 ranges with {n} training windows from {len(ds.x_train)} available")
    model_bytes = None
    last_error: Exception | None = None
    for order in candidate_orders:
        try:
            model_bytes = convert_saved_model_to_int8_tflite(
                saved_model, representative_samples=make_representative(order)
            )
            print(f"  representative input order: {order}")
            break
        except RuntimeError as exc:
            last_error = exc
            print(f"  representative input order {order} failed: {exc}")
    if model_bytes is None:
        raise RuntimeError("int8 conversion failed for every input ordering") from last_error
    write_bytes(out, model_bytes)

    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    interpreter.allocate_tensors()
    inputs = get_tflite_inputs(interpreter)
    input_meta = []
    for t in inputs:
        if t.quant is None:
            raise RuntimeError(f"input {t.name} has no quantization parameters")
        input_meta.append(
            {
                "key": key_for_shape(t.shape, t.name),
                "name": t.name,
                "shape": list(t.shape),
                "dtype": str(t.dtype),
                "scale": float(t.quant.scale),
                "zero_point": int(t.quant.zero_point),
            }
        )

    semg_io = next((t for t in input_meta if t["key"] == "emg"), None)
    imu_io = next((t for t in input_meta if t["key"] == "imu"), None)
    if semg_io is None or (args.fusion and imu_io is None):
        raise RuntimeError(f"could not classify model inputs: {input_meta}")
    imu_fs = NATIVE_IMU_FS if args.imu_native else (FS // args.imu_decimation if args.fusion else 0)
    imu_decimation = 0 if args.imu_native else (args.imu_decimation if args.fusion else 0)
    model_io = {
        "variant": "fusion" if args.fusion else "semg_only",
        "model": str(out),
        "inputs": input_meta,
        "semg": semg_io,
        "imu": imu_io,
        "semg_fs": FS // args.emg_decimation,
        "imu_fs": imu_fs,
        "imu_decimation": imu_decimation,
        "imu_native": bool(args.imu_native),
        "imu_native_window": int(args.native_window) if args.imu_native else None,
        "imu_electrode_ids": list(electrode_ids) if args.fusion else [],
        "hop": STRIDE // args.emg_decimation,
        "window_size": int(semg_io["shape"][1]),
        "semg_channels": int(semg_io["shape"][2]),
        "imu_window_size": int(imu_io["shape"][1]) if imu_io else 0,
        "imu_channels": int(imu_io["shape"][2]) if imu_io else 0,
    }
    io_path = artifacts_dir / f"model_io_{stem}.json"
    write_json(io_path, model_io)

    print(f"Wrote {out} ({len(model_bytes)} bytes)")
    print(f"Wrote {io_path}")
    for t in input_meta:
        print(
            f"  input {t['name']}: shape={t['shape']} "
            f"scale={t['scale']:.8f} zp={t['zero_point']}"
        )


if __name__ == "__main__":
    main()
