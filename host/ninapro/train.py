"""Train the sEMG CNN (optionally with a low-rate IMU branch) and export float TFLite."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from .data import (
    IMU_DECIMATION,
    IMU_ELECTRODE_IDS,
    NATIVE_IMU_WINDOW,
    STRIDE,
    build_dataset,
)
from .model import build_fusion_model, build_semg_cnn, build_semg_tcn, build_tcn_fusion_model
from .tflite import convert_saved_model_to_tflite, export_saved_model, write_bytes
from .utils import ensure_dir, pkg_root, set_seed, write_json


def parse_electrodes(value: str) -> tuple[int, ...]:
    return tuple(int(v.strip()) for v in value.split(",") if v.strip())


def artifact_stem(
    *,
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
    ap = argparse.ArgumentParser(description="Train sEMG (or sEMG+IMU) CNN and export float TFLite")
    ap.add_argument("--data-root", type=Path, default=pkg_root() / "data")
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--exercise", type=int, default=1, help="NinaPro DB2 exercise (1/2/3)")
    ap.add_argument("--artifacts-dir", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--learning-rate", type=float, default=1e-3)
    ap.add_argument("--fusion", action="store_true", help="add the IMU input branch")
    ap.add_argument("--arch", choices=["cnn", "tcn"], default="cnn",
                    help="sEMG branch family (IMU branch and head are shared)")
    ap.add_argument("--imu-decimation", type=int, default=IMU_DECIMATION,
                    help="decimate 2 kHz acc by this factor (5/10/20 -> 400/200/100 Hz)")
    ap.add_argument("--imu-native", action="store_true",
                    help="use the exact 148 Hz native IMU grid instead of integer decimation")
    ap.add_argument("--native-window", type=int, default=NATIVE_IMU_WINDOW,
                    help="native IMU samples per 200 ms window (29 or 30)")
    ap.add_argument("--imu-electrodes", type=str, default=",".join(map(str, IMU_ELECTRODE_IDS)),
                    help="comma-separated IMU electrode ids (each contributes x,y,z)")
    ap.add_argument("--emg-decimation", type=int, default=1,
                    help="decimate the 2 kHz sEMG by this factor (2/4 -> 1000/500 Hz)")
    args = ap.parse_args()

    set_seed(args.seed)

    artifacts_dir = Path(args.artifacts_dir) if args.artifacts_dir else pkg_root() / "artifacts"
    stem = artifact_stem(
        fusion=args.fusion,
        imu_decimation=args.imu_decimation,
        imu_native=args.imu_native,
        imu_native_window=args.native_window,
        emg_decimation=args.emg_decimation,
    )

    ds = build_dataset(
        data_root=args.data_root,
        subject=args.subject,
        exercises=(args.exercise,),
        include_imu=args.fusion,
        imu_decimation=args.imu_decimation,
        imu_native=args.imu_native,
        imu_native_window=args.native_window,
        imu_electrode_ids=parse_electrodes(args.imu_electrodes),
        emg_decimation=args.emg_decimation,
    )

    # Rest is heavily overrepresented; use sqrt inverse-frequency class weights
    # (normalized so the mean weight is ~1) so the model does not collapse to
    # "rest" while keeping training stable.
    class_counts = np.bincount(ds.y_train, minlength=len(ds.class_names))
    mean_count = class_counts.sum() / len(ds.class_names)
    denom = np.maximum(class_counts, 1)
    class_weights = {i: float(np.sqrt(mean_count / c)) for i, c in enumerate(denom)}

    if args.fusion:
        if ds.imu_shape is None or ds.x_imu_train is None:
            raise RuntimeError("fusion requested but IMU dataset was not built")
        model = (build_tcn_fusion_model if args.arch == "tcn" else build_fusion_model)(
            emg_shape=ds.input_shape,
            imu_shape=ds.imu_shape,
            num_classes=len(ds.class_names),
        )
        train_x = [ds.x_train, ds.x_imu_train]
        val_x = [ds.x_val, ds.x_imu_val]
    else:
        model = (build_semg_tcn if args.arch == "tcn" else build_semg_cnn)(input_shape=ds.input_shape, num_classes=len(ds.class_names))
        train_x = ds.x_train
        val_x = ds.x_val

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
        train_x,
        ds.y_train,
        validation_data=(val_x, ds.y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=2,
    )

    ensure_dir(artifacts_dir)

    saved_model_dir = artifacts_dir / f"saved_model_{stem}"
    export_saved_model(model, saved_model_dir)

    float_tflite = convert_saved_model_to_tflite(saved_model_dir)
    float_tflite_path = artifacts_dir / f"model_{stem}_float.tflite"
    write_bytes(float_tflite_path, float_tflite)

    metrics = {
        "variant": "fusion" if args.fusion else "semg_only",
        "arch": args.arch,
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
        "emg_decimation": int(args.emg_decimation),
        "emg_fs": float(ds.emg_fs),
        "stride": int(STRIDE),
        "imu_decimation": 0 if args.imu_native else int(args.imu_decimation),
        "imu_native": bool(args.imu_native),
        "imu_native_window": int(args.native_window) if args.imu_native else None,
        "imu_fs": float(ds.imu_fs),
        "imu_electrode_ids": list(parse_electrodes(args.imu_electrodes)),
        "imu_shape": None if ds.imu_shape is None else list(ds.imu_shape),
        "imu_mean": None if ds.imu_mean is None else [float(v) for v in ds.imu_mean],
        "imu_std": None if ds.imu_std is None else [float(v) for v in ds.imu_std],
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
        "outputs": {
            "saved_model": str(saved_model_dir),
            "model_float_tflite": str(float_tflite_path),
        },
    }
    metrics_path = artifacts_dir / f"train_metrics_{stem}.json"
    write_json(metrics_path, metrics)

    print(f"Wrote: {float_tflite_path}")
    print(f"Wrote: {metrics_path}")


if __name__ == "__main__":
    main()
