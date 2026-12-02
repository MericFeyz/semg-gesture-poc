"""Compare pure Hudgins TD features (int8 MLP) vs. Hybrid (CNN fusion + TD concat).

Matches the exact data splits, class weights, training schedule, int8 quantization,
and metrics (accuracy + macro F1) of ``ninapro.train`` / ``ninapro.classical`` so
results are directly comparable to ``artifacts/model_agnostic/summary.md``.

Usage:
    python -m ninapro.td_hybrid_exp --data-root /path/to/data --workers 4
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .classical import confusion, macro_f1, td_features
from .cost_model import op_features, predict as predict_cycles
from .data import build_dataset
from .measure_arena import run_probe
from .utils import ensure_dir, pkg_root, set_seed, write_json


def _extract_and_norm_td(ds) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    def _both(emg, imu):
        return np.concatenate([td_features(emg), td_features(imu)], axis=1).astype(np.float32)

    f_tr = _both(ds.x_train, ds.x_imu_train)
    f_va = _both(ds.x_val, ds.x_imu_val)
    f_te = _both(ds.x_test, ds.x_imu_test)

    mean = f_tr.mean(axis=0, keepdims=True)
    std = f_tr.std(axis=0, keepdims=True) + 1e-6
    return (
        ((f_tr - mean) / std).astype(np.float32),
        ((f_va - mean) / std).astype(np.float32),
        ((f_te - mean) / std).astype(np.float32),
        mean.ravel().astype(np.float32),
        std.ravel().astype(np.float32),
    )


def _eval_int8_tflite(blob: bytes, arrays_by_key: dict[str, np.ndarray], y: np.ndarray, n_cls: int):
    import tensorflow as tf

    interp = tf.lite.Interpreter(
        model_content=blob,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    interp.allocate_tensors()
    ins = interp.get_input_details()
    out_d = interp.get_output_details()[0]

    # Match each TFLite input unambiguously by shape.
    matched = []
    for d in ins:
        shp = tuple(int(v) for v in d["shape"][1:])
        key = None
        for k, arr in arrays_by_key.items():
            if tuple(arr.shape[1:]) == shp:
                key = k
                break
        if key is None:
            raise RuntimeError(f"Cannot match TFLite input {d['name']} shape={d['shape']}")
        scale, zp = d["quantization"]
        matched.append((d["index"], key, float(scale), int(zp)))

    n = len(y)
    preds = np.empty(n, dtype=np.int64)
    for i in range(n):
        for idx, key, scale, zp in matched:
            x = arrays_by_key[key][i : i + 1]
            q = np.clip(np.round(x / scale) + zp, -128, 127).astype(np.int8)
            interp.set_tensor(idx, q)
        interp.invoke()
        logits_q = interp.get_tensor(out_d["index"])[0]
        preds[i] = int(np.argmax(logits_q))

    cm = confusion(y, preds, n_cls)
    return float(np.trace(cm) / cm.sum()), macro_f1(cm), cm


def _convert_int8(model, rep_by_key: dict[str, np.ndarray], n_rep: int = 500) -> bytes:
    import tensorflow as tf
    from .tflite import export_saved_model

    n_total = len(next(iter(rep_by_key.values())))
    idx = np.linspace(0, n_total - 1, min(n_rep, n_total)).astype(int)

    with tempfile.TemporaryDirectory() as td:
        saved = Path(td) / "saved"
        export_saved_model(model, saved)
        converter = tf.lite.TFLiteConverter.from_saved_model(str(saved))
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

        # Inspect serving_default input keys so dict keys match exactly.
        loaded = tf.saved_model.load(str(saved))
        sig_inputs = loaded.signatures["serving_default"].structured_input_signature[1]
        # Map signature arg name -> our semantic key by shape.
        sig_map = {}
        for arg_name, spec in sig_inputs.items():
            shp = tuple(int(v) for v in spec.shape[1:])
            for k, arr in rep_by_key.items():
                if tuple(arr.shape[1:]) == shp:
                    sig_map[arg_name] = k
                    break

        def rep_dataset():
            for i in idx:
                yield {arg: rep_by_key[k][i : i + 1].astype(np.float32) for arg, k in sig_map.items()}

        converter.representative_dataset = rep_dataset
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
        converter.experimental_new_quantizer = True
        return converter.convert()


def _run_one(job: dict) -> dict:
    # Limit TF threads per worker to avoid oversubscription.
    threads = str(job["threads"])
    os.environ["OMP_NUM_THREADS"] = threads
    os.environ["TF_NUM_INTRAOP_THREADS"] = threads
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

    import tensorflow as tf
    from .model import _emg_branch, _imu_branch

    tf.config.threading.set_intra_op_parallelism_threads(job["threads"])
    tf.config.threading.set_inter_op_parallelism_threads(1)

    variant = job["variant"]
    subject = job["subject"]
    emg_dec = job["emg_decimation"]
    seed = job["seed"]
    data_root = Path(job["data_root"])
    out_dir = Path(job["out_dir"])

    run_dir = out_dir / variant / f"subj{subject}" / f"s{emg_dec}" / f"seed{seed}"
    metrics_path = run_dir / "metrics_int8.json"
    if metrics_path.is_file():
        res = json.loads(metrics_path.read_text())
        print(f"[CACHED {variant:13s} S{subject} s{emg_dec} seed={seed}] test_acc={res['test_acc']:5.2f}% F1={res['test_macro_f1']:5.2f}%", flush=True)
        return res

    set_seed(seed)
    ds = build_dataset(
        data_root=data_root,
        subject=subject,
        exercises=(1,),
        include_imu=True,
        imu_decimation=10,
        imu_electrode_ids=(0,),
        emg_decimation=emg_dec,
    )
    td_tr, td_va, td_te, _, _ = _extract_and_norm_td(ds)

    n_cls = len(ds.class_names)
    counts = np.maximum(np.bincount(ds.y_train, minlength=n_cls), 1)
    mean_c = counts.sum() / n_cls
    class_weights = {i: float(np.sqrt(mean_c / c)) for i, c in enumerate(counts)}

    if variant == "td_mlp":
        td_in = tf.keras.Input(shape=(td_tr.shape[1],), name="td")
        x = tf.keras.layers.Dense(64, activation="relu", name="td_dense1")(td_in)
        x = tf.keras.layers.Dropout(0.3, name="td_drop1")(x)
        x = tf.keras.layers.Dense(64, activation="relu", name="td_dense2")(x)
        x = tf.keras.layers.Dropout(0.3, name="td_drop2")(x)
        logits = tf.keras.layers.Dense(n_cls, name="logits")(x)
        model = tf.keras.Model(inputs=td_in, outputs=logits, name="td_mlp")
        tr_x, va_x = td_tr, td_va
        rep = {"td": td_tr}
        va_map = {"td": td_va}
        te_map = {"td": td_te}
    elif variant == "hybrid_concat":
        emg_in = tf.keras.Input(shape=ds.input_shape, name="emg")
        imu_in = tf.keras.Input(shape=ds.imu_shape, name="imu")
        td_in = tf.keras.Input(shape=(td_tr.shape[1],), name="td")
        emg_feat = _emg_branch(emg_in)
        imu_feat = _imu_branch(imu_in)
        x = tf.keras.layers.Concatenate(name="fusion")([emg_feat, imu_feat, td_in])
        x = tf.keras.layers.Dense(64, activation="relu", name="dense_64")(x)
        x = tf.keras.layers.Dropout(0.3, name="drop_head")(x)
        logits = tf.keras.layers.Dense(n_cls, name="logits")(x)
        model = tf.keras.Model(inputs=[emg_in, imu_in, td_in], outputs=logits, name="hybrid_concat")
        tr_x = [ds.x_train, ds.x_imu_train, td_tr]
        va_x = [ds.x_val, ds.x_imu_val, td_va]
        rep = {"emg": ds.x_train, "imu": ds.x_imu_train, "td": td_tr}
        va_map = {"emg": ds.x_val, "imu": ds.x_imu_val, "td": td_va}
        te_map = {"emg": ds.x_test, "imu": ds.x_imu_test, "td": td_te}
    else:
        raise ValueError(variant)

    run_dir = out_dir / variant / f"subj{subject}" / f"s{emg_dec}" / f"seed{seed}"
    tflite_path = run_dir / "model_int8.tflite"
    if tflite_path.is_file():
        int8_blob = tflite_path.read_bytes()
        params = -1
    else:
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="acc")],
        )
        model.fit(
            tr_x,
            ds.y_train,
            validation_data=(va_x, ds.y_val),
            epochs=100,
            batch_size=64,
            class_weight=class_weights,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(
                    monitor="val_acc", patience=20, restore_best_weights=True
                )
            ],
            verbose=0,
        )

        int8_blob = _convert_int8(model, rep)
        ensure_dir(run_dir)
        tflite_path.write_bytes(int8_blob)
        params = int(model.count_params())

    val_acc, val_f1, _ = _eval_int8_tflite(int8_blob, va_map, ds.y_val, n_cls)
    test_acc, test_f1, cm = _eval_int8_tflite(int8_blob, te_map, ds.y_test, n_cls)

    # Cost estimate via fitted Cortex-M33 cost model.
    cost_json = json.loads((pkg_root() / "artifacts" / "cost_model" / "cost_model.json").read_text())
    coef = {k: np.array(v, dtype=np.float64) for k, v in cost_json["coefficients"].items()}
    nn_cycles, _ = predict_cycles(coef, op_features(tflite_path))

    # Peak TFLM arena if arena_probe binary exists in main checkout.
    arena_used = None
    probe = Path("/home/mfeyz/Work/semg-workspace/semg-gesture-poc/host/artifacts/arena_probe/arena_probe")
    if probe.is_file():
        try:
            arena_used = int(run_probe(probe, [tflite_path])[0]["arena_used"])
        except (Exception, SystemExit):
            arena_used = None

    res = {
        "variant": variant,
        "subject": subject,
        "emg_decimation": emg_dec,
        "emg_fs": int(2000 // emg_dec),
        "seed": seed,
        "val_acc": val_acc * 100.0,
        "val_macro_f1": val_f1 * 100.0,
        "test_acc": test_acc * 100.0,
        "test_macro_f1": test_f1 * 100.0,
        "flatbuffer_bytes": len(int8_blob),
        "nn_pred_cycles": float(nn_cycles),
        "arena_used": arena_used,
        "params": params if params >= 0 else int(model.count_params()),
    }
    write_json(run_dir / "metrics_int8.json", res)
    print(
        f"[{variant:13s} S{subject} s{emg_dec} seed={seed}] "
        f"test_acc={res['test_acc']:5.2f}% F1={res['test_macro_f1']:5.2f}% "
        f"(val={res['val_acc']:5.2f}%) size={len(int8_blob)//1024}KB "
        f"nn_cyc={nn_cycles/1e6:.2f}M arena={arena_used}",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=pkg_root() / "data")
    ap.add_argument("--out-dir", type=Path, default=pkg_root() / "artifacts" / "td_hybrid")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=str, default="1337,1338,1339")
    ap.add_argument("--subjects", type=str, default="1,2")
    ap.add_argument("--decimations", type=str, default="1,2,4")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    subjects = [int(s) for s in args.subjects.split(",") if s.strip()]
    decs = [int(d) for d in args.decimations.split(",") if d.strip()]
    threads = max(1, (os.cpu_count() or 4) // args.workers)

    jobs = [
        {
            "variant": variant,
            "subject": subj,
            "emg_decimation": dec,
            "seed": seed,
            "data_root": str(args.data_root),
            "out_dir": str(args.out_dir),
            "threads": threads,
        }
        for variant in ("td_mlp", "hybrid_concat")
        for subj in subjects
        for dec in decs
        for seed in seeds
    ]

    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_run_one, jobs):
            results.append(res)

    ensure_dir(args.out_dir)
    write_json(args.out_dir / "all_runs.json", results)

    # Measured TD f32 cycles on nRF5340-DK from td_features_bench.json (emg + imu_200).
    td_cyc_map = {1: 286799 + 7950, 2: 148009 + 7950, 4: 76388 + 7950}

    print("\n=== SUMMARY (int8 test, mean ± sd over 3 seeds) ===")
    print(f"{'Variant':<14} {'Subj':<4} {'Rate':<6} {'Acc %':>13} {'Macro F1 %':>13} {'KB':>5} {'Arena':>7} {'NN+TD cyc':>10} {'ms@64M':>7}")
    summary = []
    for variant in ("td_mlp", "hybrid_concat"):
        for subj in subjects:
            for dec in decs:
                rs = [r for r in results if r["variant"] == variant and r["subject"] == subj and r["emg_decimation"] == dec]
                accs = [r["test_acc"] for r in rs]
                f1s = [r["test_macro_f1"] for r in rs]
                nn_c = rs[0]["nn_pred_cycles"]
                tot_c = nn_c + td_cyc_map[dec]
                row = {
                    "variant": variant,
                    "subject": subj,
                    "emg_fs": int(2000 // dec),
                    "acc_mean": float(np.mean(accs)),
                    "acc_sd": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
                    "f1_mean": float(np.mean(f1s)),
                    "f1_sd": float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
                    "flatbuffer_bytes": rs[0]["flatbuffer_bytes"],
                    "arena_used": rs[0]["arena_used"],
                    "nn_cycles": nn_c,
                    "td_cycles": td_cyc_map[dec],
                    "total_cycles": tot_c,
                    "total_ms_64mhz": tot_c / 64130.0,
                }
                summary.append(row)
                ar_s = f"{row['arena_used']/1024:.1f}K" if row["arena_used"] else "n/a"
                print(
                    f"{variant:<14} S{subj:<3} {row['emg_fs']:<6} "
                    f"{row['acc_mean']:5.2f} ± {row['acc_sd']:4.2f}  "
                    f"{row['f1_mean']:5.2f} ± {row['f1_sd']:4.2f}  "
                    f"{row['flatbuffer_bytes']/1024:4.1f}K {ar_s:>7} "
                    f"{tot_c/1e6:8.2f}M  {row['total_ms_64mhz']:6.1f}ms"
                )
    write_json(args.out_dir / "summary.json", summary)


if __name__ == "__main__":
    main()
