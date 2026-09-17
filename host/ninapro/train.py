"""Train the sEMG CNN and export a float32 TFLite model."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from .data import STRIDE, build_dataset
from .model import build_semg_cnn
from .tflite import convert_saved_model_to_tflite, write_bytes
from .utils import ensure_dir, pkg_root, set_seed, write_json


def main() -> None:
    ap = argparse.ArgumentParser(description="Train sEMG gesture CNN and export float TFLite")
    ap.add_argument("--data-root", type=Path, default=pkg_root() / "data")
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--artifacts-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--learning-rate", type=float, default=1e-3)
    args = ap.parse_args()

    set_seed(args.seed)

    if args.artifacts_dir is None:
        artifacts_dir = pkg_root() / "artifacts"
    else:
        artifacts_dir = Path(args.artifacts_dir)

    ds = build_dataset(data_root=args.data_root, subject=args.subject)

    # Rest is heavily overrepresented; use sqrt inverse-frequency class weights
    # (normalized so the mean weight is ~1) so the model does not collapse to
    # "rest" while keeping training stable.
    class_counts = np.bincount(ds.y_train, minlength=len(ds.class_names))
    mean_count = class_counts.sum() / len(ds.class_names)
    denom = np.maximum(class_counts, 1)
    class_weights = {i: float(np.sqrt(mean_count / c)) for i, c in enumerate(denom)}

    model = build_semg_cnn(input_shape=ds.input_shape, num_classes=len(ds.class_names))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="acc")],
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_acc", patience=20, restore_best_weights=True),
    ]

    history = model.fit(
        ds.x_train,
        ds.y_train,
        validation_data=(ds.x_val, ds.y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2,
    )

    ensure_dir(artifacts_dir)

    saved_model_dir = artifacts_dir / "saved_model"
    model.export(str(saved_model_dir))

    float_tflite = convert_saved_model_to_tflite(saved_model_dir)
    float_tflite_path = artifacts_dir / "model_float.tflite"
    write_bytes(float_tflite_path, float_tflite)

    metrics = {
        "subject": args.subject,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "train_samples": int(ds.x_train.shape[0]),
        "val_samples": int(ds.x_val.shape[0]),
        "test_samples": int(ds.x_test.shape[0]),
        "input_shape": list(ds.input_shape),
        "num_classes": len(ds.class_names),
        "class_names": ds.class_names,
        "label_to_idx": {str(k): int(v) for k, v in ds.label_to_idx.items()},
        "normalization": "zscore_per_channel_train_fitted",
        "channel_mean": [float(v) for v in ds.channel_mean],
        "channel_std": [float(v) for v in ds.channel_std],
        "window_size": int(ds.input_shape[0]),
        "stride": int(STRIDE),
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
        "outputs": {
            "saved_model": str(saved_model_dir),
            "model_float_tflite": str(float_tflite_path),
        },
    }
    write_json(artifacts_dir / "train_metrics.json", metrics)

    print(f"Wrote: {float_tflite_path}")


if __name__ == "__main__":
    main()
