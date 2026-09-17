"""Evaluate a TFLite model on the held-out test set (repetition 6)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from .data import build_dataset
from .tflite import dequantize_output, get_tflite_io, quantize_input
from .utils import pkg_root, write_json


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits)
    e = np.exp(z)
    return e / np.sum(e)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a TFLite sEMG model on the test set")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=pkg_root() / "data")
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    ds = build_dataset(data_root=args.data_root, subject=args.subject)
    x = ds.x_test
    y = ds.y_test
    if args.limit and args.limit > 0:
        x = x[: args.limit]
        y = y[: args.limit]

    model_bytes = Path(args.model).read_bytes()
    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    interpreter.allocate_tensors()
    io = get_tflite_io(interpreter)

    in_detail = interpreter.get_input_details()[0]
    out_detail = interpreter.get_output_details()[0]

    num_classes = len(ds.class_names)
    cm = np.zeros((num_classes, num_classes), dtype=np.int32)
    correct = 0
    total = int(x.shape[0])

    for i in range(total):
        sample = x[i : i + 1]

        if io.input_dtype == np.int8:
            if io.input_quant is None:
                raise RuntimeError("int8 input but missing quantization params")
            in_tensor = quantize_input(sample, io.input_quant)
        elif io.input_dtype == np.float32:
            in_tensor = sample.astype(np.float32, copy=False)
        else:
            raise RuntimeError(f"Unsupported input dtype: {io.input_dtype}")

        interpreter.set_tensor(in_detail["index"], in_tensor)
        interpreter.invoke()
        out = interpreter.get_tensor(out_detail["index"])

        if io.output_dtype == np.int8:
            if io.output_quant is None:
                raise RuntimeError("int8 output but missing quantization params")
            logits = dequantize_output(out[0], io.output_quant)
        elif io.output_dtype == np.float32:
            logits = out[0].astype(np.float32, copy=False)
        else:
            raise RuntimeError(f"Unsupported output dtype: {io.output_dtype}")

        pred = int(np.argmax(logits))
        true = int(y[i])
        cm[true, pred] += 1
        if pred == true:
            correct += 1

    acc = float(correct / max(1, total))

    out_path = args.out
    if out_path is None:
        out_path = args.model.with_name(f"metrics_{args.model.stem}.json")

    write_json(
        out_path,
        {
            "model": str(args.model),
            "subject": args.subject,
            "limit": int(args.limit),
            "num_samples": int(total),
            "accuracy": acc,
            "input": {
                "dtype": str(io.input_dtype),
                "quant": None
                if io.input_quant is None
                else {"scale": float(io.input_quant.scale), "zero_point": int(io.input_quant.zero_point)},
            },
            "output": {
                "dtype": str(io.output_dtype),
                "quant": None
                if io.output_quant is None
                else {"scale": float(io.output_quant.scale), "zero_point": int(io.output_quant.zero_point)},
            },
            "class_names": ds.class_names,
            "confusion_matrix": cm.tolist(),
        },
    )

    print(f"Accuracy: {acc:.4f} ({correct}/{total})")
    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()
