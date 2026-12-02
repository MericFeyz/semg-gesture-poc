"""Evaluate a TFLite model on the held-out test split (repetition 6)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from .data import FS, NATIVE_IMU_FS, NATIVE_IMU_WINDOW, build_dataset
from .tflite import (
    dequantize_output,
    get_tflite_inputs,
    get_tflite_output,
    quantize_input,
)
from .utils import pkg_root, write_json


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits)
    e = np.exp(z)
    return e / np.sum(e)


def _electrodes(value: str) -> tuple[int, ...]:
    return tuple(int(v.strip()) for v in value.split(",") if v.strip())


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a TFLite sEMG/fusion model on the val or test split")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=pkg_root() / "data")
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--exercise", type=int, default=1, help="NinaPro DB2 exercise (1/2/3)")
    ap.add_argument("--fusion", action="store_true", help="model expects [emg, imu] inputs")
    ap.add_argument("--imu-decimation", type=int, default=10)
    ap.add_argument("--imu-native", action="store_true",
                    help="model uses the exact 148 Hz native IMU grid")
    ap.add_argument("--native-window", type=int, default=NATIVE_IMU_WINDOW,
                    help="native IMU samples per window (29 or 30)")
    ap.add_argument("--imu-electrodes", type=str, default="0")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--emg-decimation", type=int, default=1)
    ap.add_argument("--split", choices=["val", "test"], default="test",
                    help="select configurations on val; report test only for final choices")
    args = ap.parse_args()

    ds = build_dataset(
        data_root=args.data_root,
        subject=args.subject,
        exercises=(args.exercise,),
        include_imu=args.fusion,
        imu_decimation=args.imu_decimation,
        imu_native=args.imu_native,
        imu_native_window=args.native_window,
        imu_electrode_ids=_electrodes(args.imu_electrodes),
        emg_decimation=args.emg_decimation,
    )
    x = ds.x_test if args.split == "test" else ds.x_val
    y = ds.y_test if args.split == "test" else ds.y_val
    if args.fusion:
        x_imu = ds.x_imu_test if args.split == "test" else ds.x_imu_val
        if x_imu is None:
            raise RuntimeError(f"fusion requested but IMU {args.split} windows were not built")
    else:
        x_imu = None

    if args.limit and args.limit > 0:
        x = x[: args.limit]
        y = y[: args.limit]
        if x_imu is not None:
            x_imu = x_imu[: args.limit]

    model_bytes = Path(args.model).read_bytes()
    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    interpreter.allocate_tensors()
    inputs = get_tflite_inputs(interpreter)
    output = get_tflite_output(interpreter)
    input_details = interpreter.get_input_details()
    output_detail = interpreter.get_output_details()[0]

    if args.fusion and len(inputs) != 2:
        raise RuntimeError(f"fusion model expected 2 inputs, got {len(inputs)}")
    if not args.fusion and len(inputs) != 1:
        raise RuntimeError(f"sEMG-only model expected 1 input, got {len(inputs)}")

    def find_input(shape: tuple[int, ...]) -> int:
        for i, t in enumerate(inputs):
            if tuple(t.shape[1:]) == tuple(shape):
                return i
        raise RuntimeError(
            f"no model input matches shape {shape}; inputs={[t.shape for t in inputs]}"
        )

    emg_idx = find_input(x.shape[1:])
    imu_idx = find_input(x_imu.shape[1:]) if args.fusion else None

    num_classes = len(ds.class_names)
    cm = np.zeros((num_classes, num_classes), dtype=np.int32)
    correct = 0
    total = int(x.shape[0])

    for i in range(total):
        sample = x[i : i + 1]
        emg_io = inputs[emg_idx]
        in_tensor = (
            quantize_input(sample, emg_io.quant)
            if emg_io.dtype == np.int8
            else sample.astype(np.float32, copy=False)
        )
        interpreter.set_tensor(input_details[emg_idx]["index"], in_tensor)

        if args.fusion:
            imu_sample = x_imu[i : i + 1]
            imu_io = inputs[imu_idx]
            imu_tensor = (
                quantize_input(imu_sample, imu_io.quant)
                if imu_io.dtype == np.int8
                else imu_sample.astype(np.float32, copy=False)
            )
            interpreter.set_tensor(input_details[imu_idx]["index"], imu_tensor)

        interpreter.invoke()
        out = interpreter.get_tensor(output_detail["index"])

        if output.dtype == np.int8:
            if output.quant is None:
                raise RuntimeError("int8 output but missing quantization params")
            logits = dequantize_output(out[0], output.quant)
        elif output.dtype == np.float32:
            logits = out[0].astype(np.float32, copy=False)
        else:
            raise RuntimeError(f"Unsupported output dtype: {output.dtype}")

        pred = int(np.argmax(logits))
        true = int(y[i])
        cm[true, pred] += 1
        if pred == true:
            correct += 1

    acc = float(correct / max(1, total))
    imu_fs = NATIVE_IMU_FS if args.imu_native else (FS // args.imu_decimation if args.fusion else 0)
    imu_decimation = 0 if args.imu_native else (args.imu_decimation if args.fusion else 0)

    out_path = args.out
    if out_path is None:
        suffix = "" if args.split == "test" else f"_{args.split}"
        out_path = args.model.with_name(f"metrics_{args.model.stem}{suffix}.json")

    write_json(
        out_path,
        {
            "model": str(args.model),
            "variant": "fusion" if args.fusion else "semg_only",
            "imu_decimation": imu_decimation,
            "imu_native": bool(args.imu_native),
            "imu_native_window": int(args.native_window) if args.imu_native else None,
            "imu_fs": imu_fs,
            "subject": args.subject,
            "exercise": args.exercise,
            "split": args.split,
            "emg_decimation": int(args.emg_decimation),
            "limit": int(args.limit),
            "num_samples": int(total),
            "accuracy": acc,
            "inputs": [
                {
                    "dtype": str(t.dtype),
                    "shape": list(t.shape),
                    "quant": None
                    if t.quant is None
                    else {"scale": float(t.quant.scale), "zero_point": int(t.quant.zero_point)},
                }
                for t in inputs
            ],
            "output": {
                "dtype": str(output.dtype),
                "quant": None
                if output.quant is None
                else {"scale": float(output.quant.scale), "zero_point": int(output.quant.zero_point)},
            },
            "class_names": ds.class_names,
            "confusion_matrix": cm.tolist(),
        },
    )

    print(f"Accuracy: {acc:.4f} ({correct}/{total})")
    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()
