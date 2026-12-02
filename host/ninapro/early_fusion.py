"""Early-fusion experiment: concatenate 2 kHz IMU with sEMG into one CNN input.

This is deliberately self-contained so the production intermediate-fusion
pipeline is untouched.  The sEMG classifier is reused with an expanded input:
``[400, 12]`` sEMG + ``[400, 3]`` IMU -> ``[400, 15]``.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import re
from pathlib import Path

import numpy as np
import tensorflow as tf

from .data import FS, IMU_ELECTRODE_IDS, STRIDE, build_dataset
from .model import build_semg_cnn
from .tflite import (
    export_saved_model,
    convert_saved_model_to_int8_tflite,
    convert_saved_model_to_tflite,
    dequantize_output,
    get_tflite_inputs,
    get_tflite_output,
    quantize_input,
    write_bytes,
)
from .utils import ensure_dir, pkg_root, set_seed, write_json

_TENSOR_RE = re.compile(r"T#(\d+)\(.*?\) shape_signature:\[(.*?)\], type:(\w+)")
_DTYPE_BYTES = {
    "INT8": 1,
    "UINT8": 1,
    "INT16": 2,
    "INT32": 4,
    "INT64": 8,
    "FLOAT32": 4,
    "FLOAT64": 8,
    "BOOL": 1,
}


def _electrodes(value: str) -> tuple[int, ...]:
    return tuple(int(v.strip()) for v in value.split(",") if v.strip())


def _stem(num_electrodes: int) -> str:
    return f"early_fusion_e{num_electrodes}_2k"


def _concat(x: np.ndarray, x_imu: np.ndarray) -> np.ndarray:
    if x.shape[:2] != x_imu.shape[:2]:
        raise ValueError(f"sEMG/IMU window mismatch: {x.shape} vs {x_imu.shape}")
    return np.concatenate([x, x_imu], axis=2)


def _activation_bytes(model_path: Path) -> tuple[int, int]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        tf.lite.experimental.Analyzer.analyze(model_path=str(model_path))
    total = 0
    for line in buf.getvalue().splitlines():
        match = _TENSOR_RE.search(line)
        if match is None or " RO " in line:
            continue
        shape = [int(v) for v in match.group(2).split(",") if v.strip()]
        shape = [1 if v == -1 else v for v in shape]
        count = int(np.prod(shape, dtype=np.int64)) if shape else 1
        total += count * _DTYPE_BYTES.get(match.group(3), 1)

    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    io_bytes = sum(
        int(np.prod(d["shape"])) * np.dtype(d["dtype"]).itemsize
        for d in interpreter.get_input_details()
    )
    out_bytes = sum(
        int(np.prod(d["shape"])) * np.dtype(d["dtype"]).itemsize
        for d in interpreter.get_output_details()
    )
    return total, total - io_bytes - out_bytes


def _evaluate(
    model_bytes: bytes, x: np.ndarray, y: np.ndarray, class_names: list[str]
) -> tuple[float, np.ndarray, list[dict], dict]:
    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    interpreter.allocate_tensors()
    inputs = get_tflite_inputs(interpreter)
    output = get_tflite_output(interpreter)
    if len(inputs) != 1:
        raise RuntimeError(f"early-fusion model expected 1 input, got {len(inputs)}")
    input_detail = interpreter.get_input_details()[0]

    num_classes = len(class_names)
    cm = np.zeros((num_classes, num_classes), dtype=np.int32)
    correct = 0
    for i in range(x.shape[0]):
        sample = x[i : i + 1]
        qt = inputs[0]
        in_tensor = (
            quantize_input(sample, qt.quant)
            if qt.dtype == np.int8
            else sample.astype(np.float32, copy=False)
        )
        interpreter.set_tensor(input_detail["index"], in_tensor)
        interpreter.invoke()
        out = interpreter.get_tensor(interpreter.get_output_details()[0]["index"])
        logits = (
            dequantize_output(out[0], output.quant)
            if output.dtype == np.int8
            else out[0].astype(np.float32, copy=False)
        )
        pred = int(np.argmax(logits))
        true = int(y[i])
        cm[true, pred] += 1
        if pred == true:
            correct += 1

    tp = np.diag(cm)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    recall = np.divide(tp, support, out=np.zeros_like(tp, dtype=float), where=support > 0)
    precision = np.divide(
        tp, predicted, out=np.zeros_like(tp, dtype=float), where=predicted > 0
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp, dtype=float),
        where=(precision + recall) > 0,
    )
    summary = {
        "accuracy": float(correct / max(1, x.shape[0])),
        "movement_only_accuracy": float(cm[1:, 1:].sum() / cm[1:].sum()),
        "macro_f1": float(f1.mean()),
    }
    inputs_meta = [
        {
            "dtype": str(t.dtype),
            "shape": list(t.shape),
            "quant": None
            if t.quant is None
            else {"scale": float(t.quant.scale), "zero_point": int(t.quant.zero_point)},
        }
        for t in inputs
    ]
    return summary["accuracy"], cm, inputs_meta, summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Train/evaluate early sEMG+IMU fusion at 2 kHz")
    ap.add_argument("--data-root", type=Path, default=pkg_root() / "data")
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--learning-rate", type=float, default=1e-3)
    ap.add_argument("--imu-electrodes", type=str, default=",".join(map(str, IMU_ELECTRODE_IDS)))
    ap.add_argument("--num-representative", type=int, default=500)
    ap.add_argument("--artifacts-dir", type=Path, default=None)
    args = ap.parse_args()

    electrodes = _electrodes(args.imu_electrodes)
    out_dir = (
        Path(args.artifacts_dir)
        if args.artifacts_dir
        else pkg_root() / "artifacts" / "early_fusion" / f"seed{args.seed}"
    )
    ensure_dir(out_dir)
    stem = _stem(len(electrodes))

    set_seed(args.seed)
    ds = build_dataset(
        data_root=args.data_root,
        subject=args.subject,
        include_imu=True,
        imu_decimation=1,
        imu_electrode_ids=electrodes,
    )
    if ds.x_imu_train is None or ds.x_imu_val is None or ds.x_imu_test is None:
        raise RuntimeError("early fusion requires IMU data")

    x_train = _concat(ds.x_train, ds.x_imu_train)
    x_val = _concat(ds.x_val, ds.x_imu_val)
    x_test = _concat(ds.x_test, ds.x_imu_test)
    print(f"Early-fusion input: {x_train.shape[1:]} ({x_train.shape[2]} channels)")

    class_counts = np.bincount(ds.y_train, minlength=len(ds.class_names))
    mean_count = class_counts.sum() / len(ds.class_names)
    denom = np.maximum(class_counts, 1)
    class_weights = {i: float(np.sqrt(mean_count / c)) for i, c in enumerate(denom)}

    model = build_semg_cnn(
        input_shape=x_train.shape[1:],
        num_classes=len(ds.class_names),
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="acc")],
    )
    model.summary()

    history = model.fit(
        x_train,
        ds.y_train,
        validation_data=(x_val, ds.y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weights,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_acc", patience=20, restore_best_weights=True
            )
        ],
        verbose=2,
    )

    saved_model_dir = out_dir / f"saved_model_{stem}"
    export_saved_model(model, saved_model_dir)
    float_bytes = convert_saved_model_to_tflite(saved_model_dir)
    float_path = out_dir / f"model_{stem}_float.tflite"
    write_bytes(float_path, float_bytes)

    n = min(args.num_representative, len(x_train))
    idx = np.linspace(0, len(x_train) - 1, n).astype(int)

    def representative_dataset():
        for i in idx:
            yield [x_train[i][None, ...]]

    int8_bytes = convert_saved_model_to_int8_tflite(
        saved_model_dir, representative_samples=representative_dataset()
    )
    int8_path = out_dir / f"model_{stem}_int8.tflite"
    write_bytes(int8_path, int8_bytes)

    acc, cm, input_meta, eval_summary = _evaluate(
        int8_bytes, x_test, ds.y_test, ds.class_names
    )
    activation_total, activation_no_io = _activation_bytes(int8_path)
    input_bytes = int(np.prod(x_test.shape[1:], dtype=np.int64))
    output_bytes = len(ds.class_names)

    metrics = {
        "variant": "early_fusion",
        "model": str(int8_path),
        "seed": args.seed,
        "subject": args.subject,
        "imu_decimation": 1,
        "imu_fs": FS,
        "imu_electrode_ids": list(electrodes),
        "input_shape": list(x_test.shape[1:]),
        "semg_input_bytes": int(ds.x_test.shape[1] * ds.x_test.shape[2]),
        "imu_input_bytes": int(ds.x_imu_test.shape[1] * ds.x_imu_test.shape[2]),
        "input_bytes": input_bytes,
        "output_bytes": output_bytes,
        "num_samples": int(x_test.shape[0]),
        **eval_summary,
        "class_names": ds.class_names,
        "confusion_matrix": cm.tolist(),
        "activation_bytes_total": activation_total,
        "activation_bytes_no_io": activation_no_io,
        "flatbuffer_bytes_int8": len(int8_bytes),
        "flatbuffer_bytes_float": len(float_bytes),
        "inputs": input_meta,
    }
    metrics_path = out_dir / f"metrics_{stem}_int8.json"
    write_json(metrics_path, metrics)

    train_metrics = {
        "variant": "early_fusion",
        "subject": args.subject,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "train_samples": int(x_train.shape[0]),
        "val_samples": int(x_val.shape[0]),
        "test_samples": int(x_test.shape[0]),
        "input_shape": list(x_train.shape[1:]),
        "num_classes": len(ds.class_names),
        "class_names": ds.class_names,
        "imu_decimation": 1,
        "imu_fs": FS,
        "imu_electrode_ids": list(electrodes),
        "imu_shape": None if ds.imu_shape is None else list(ds.imu_shape),
        "window_size": int(ds.input_shape[0]),
        "stride": int(STRIDE),
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
        "outputs": {
            "saved_model": str(saved_model_dir),
            "model_float_tflite": str(float_path),
            "model_int8_tflite": str(int8_path),
            "metrics": str(metrics_path),
        },
    }
    train_metrics_path = out_dir / f"train_metrics_{stem}.json"
    write_json(train_metrics_path, train_metrics)

    print(f"Accuracy: {acc:.4f} ({int(round(acc * len(ds.y_test)))}/{len(ds.y_test)})")
    print(
        f"Activation: total={activation_total} B, no_io={activation_no_io} B; "
        f"int8={len(int8_bytes)} B"
    )
    print(f"Wrote: {metrics_path}")
    print(f"Wrote: {train_metrics_path}")


if __name__ == "__main__":
    main()
