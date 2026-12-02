"""Evaluate sEMG-only, sEMG+IMU fusion, and IMU-only on the merged 6-gesture + Rest
ARAT dataset (S{s}_ARAT6_A1.mat) across subjects 1..5 using the exact current
architectural pipeline components (int8 TFLite, 3 seeds).

Runs BOTH:
  - standard global train-fitted z-score IMU (`fusion_raw`, `imu_only_raw`)
  - per-session rest-centered IMU (`fusion_rc`, `imu_only_rc`) to isolate true
    within-gesture kinematics from E1-vs-E2 resting posture offset.

Usage:
    python -m ninapro.arat6_imu_eval \
        --data-root /home/mfeyz/Work/semg-workspace/semg-gesture-poc/host/data \
        --workers 4
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import scipy.io as sio

from .classical import confusion, macro_f1
from .data import STRIDE, WINDOW_SIZE, imu_columns
from .merge_arat6 import E1_TARGETS, E2_TARGETS, GESTURE_NAMES
from .utils import ensure_dir, pkg_root, set_seed, write_json

ORDERED_LABELS = (0, *E1_TARGETS, *E2_TARGETS)
CLASS_NAMES = [GESTURE_NAMES[l] for l in ORDERED_LABELS]
LABEL_TO_IDX = {l: i for i, l in enumerate(ORDERED_LABELS)}


def _dominant(values: np.ndarray) -> int:
    vals, counts = np.unique(values, return_counts=True)
    return int(vals[np.argmax(counts)])


def build_arat6_dataset(
    data_root: Path,
    subject: int,
    *,
    imu_decimation: int = 10,
    imu_electrode_ids: tuple[int, ...] = (0,),
    rest_center_per_session: bool = False,
) -> dict:
    path = data_root / f"DB2_s{subject}" / f"S{subject}_ARAT6_A1.mat"
    d = sio.loadmat(str(path))
    emg = np.asarray(d["emg"], dtype=np.float32)
    acc_all = np.asarray(d["acc"], dtype=np.float32)
    cols = imu_columns(imu_electrode_ids)
    acc = acc_all[:, cols]
    rs = np.asarray(d["restimulus"], dtype=np.int64).ravel()
    rr = np.asarray(d["rerepetition"], dtype=np.int64).ravel()
    sess = np.asarray(d["session_id"], dtype=np.int64).ravel()
    blk = np.asarray(d["block_id"], dtype=np.int64).ravel()
    seg = np.asarray(d["segment_id"], dtype=np.int64).ravel()

    imu_win = WINDOW_SIZE // imu_decimation
    x_emg_list, x_imu_list, y_list, rep_list, sess_list, blk_list = [], [], [], [], [], []

    # Window strictly within each contiguous segment_id (zero splice crossings).
    for seg_val in np.unique(seg):
        idx = np.flatnonzero(seg == seg_val)
        n_seg = len(idx)
        if n_seg < WINDOW_SIZE:
            continue
        seg_emg = emg[idx]
        seg_acc = acc[idx]
        seg_rs = rs[idx]
        seg_rr = rr[idx]
        seg_sess = int(sess[idx[0]])
        seg_blk = int(blk[idx[0]])

        for s in range(0, n_seg - WINDOW_SIZE + 1, STRIDE):
            e = s + WINDOW_SIZE
            lab = _dominant(seg_rs[s:e])
            if lab not in LABEL_TO_IDX:
                continue
            rep = _dominant(seg_rr[s:e])
            x_emg_list.append(seg_emg[s:e])
            # Decimate within the window at stride imu_decimation -> [imu_win, C_imu]
            x_imu_list.append(seg_acc[s:e:imu_decimation])
            y_list.append(LABEL_TO_IDX[lab])
            rep_list.append(rep)
            sess_list.append(seg_sess)
            blk_list.append(seg_blk)

    x_emg = np.stack(x_emg_list, axis=0).astype(np.float32)
    x_imu = np.stack(x_imu_list, axis=0).astype(np.float32)
    y = np.array(y_list, dtype=np.int64)
    rep_arr = np.array(rep_list, dtype=np.int64)
    sess_arr = np.array(sess_list, dtype=np.int64)
    blk_arr = np.array(blk_list, dtype=np.int64)

    # Repetition-aware split; Rest split temporally 70/15/15 WITHIN EACH block_id
    # so train/val/test all contain balanced Rest from BOTH E1 and E2.
    split = np.full(len(y), "", dtype="<U5")
    split[np.isin(rep_arr, (1, 2, 3, 4))] = "train"
    split[rep_arr == 5] = "val"
    split[rep_arr == 6] = "test"

    for b in np.unique(blk_arr):
        rest_idx = np.flatnonzero((rep_arr == 0) & (blk_arr == b))
        n_r = len(rest_idx)
        for j, ri in enumerate(rest_idx):
            pos = j / max(1, n_r)
            if pos < 0.70:
                split[ri] = "train"
            elif pos < 0.85:
                split[ri] = "val"
            else:
                split[ri] = "test"

    tr = split == "train"
    va = split == "val"
    te = split == "test"

    # Standardize sEMG using train split only.
    emg_mean = x_emg[tr].mean(axis=(0, 1), keepdims=True)
    emg_std = x_emg[tr].std(axis=(0, 1), keepdims=True) + 1e-6
    x_emg = ((x_emg - emg_mean) / emg_std).astype(np.float32)

    # Optional per-session Rest centering on IMU (fitted on TRAIN Rest only per session).
    if rest_center_per_session:
        x_imu = x_imu.copy()
        for sv in (1, 2):
            tr_rest_s = tr & (y == 0) & (sess_arr == sv)
            rest_mean_s = x_imu[tr_rest_s].mean(axis=(0, 1), keepdims=True)
            x_imu[sess_arr == sv] -= rest_mean_s

    imu_mean = x_imu[tr].mean(axis=(0, 1), keepdims=True)
    imu_std = x_imu[tr].std(axis=(0, 1), keepdims=True) + 1e-6
    x_imu = ((x_imu - imu_mean) / imu_std).astype(np.float32)

    return {
        "x_emg_train": x_emg[tr], "x_emg_val": x_emg[va], "x_emg_test": x_emg[te],
        "x_imu_train": x_imu[tr], "x_imu_val": x_imu[va], "x_imu_test": x_imu[te],
        "y_train": y[tr], "y_val": y[va], "y_test": y[te],
        "emg_shape": (WINDOW_SIZE, x_emg.shape[2]),
        "imu_shape": (imu_win, x_imu.shape[2]),
    }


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

        loaded = tf.saved_model.load(str(saved))
        sig_inputs = loaded.signatures["serving_default"].structured_input_signature[1]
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


def _eval_int8(blob: bytes, arrays_by_key: dict[str, np.ndarray], y: np.ndarray, n_cls: int):
    import tensorflow as tf

    interp = tf.lite.Interpreter(
        model_content=blob,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    interp.allocate_tensors()
    ins = interp.get_input_details()
    out_d = interp.get_output_details()[0]
    out_scale, out_zp = out_d["quantization"]

    matched = []
    for d in ins:
        shp = tuple(int(v) for v in d["shape"][1:])
        key = next(k for k, arr in arrays_by_key.items() if tuple(arr.shape[1:]) == shp)
        sc, zp = d["quantization"]
        matched.append((d["index"], key, float(sc), int(zp)))

    n = len(y)
    preds = np.empty(n, dtype=np.int64)
    probs = np.empty((n, n_cls), dtype=np.float32)
    for i in range(n):
        for idx, key, sc, zp in matched:
            x = arrays_by_key[key][i : i + 1]
            q = np.clip(np.round(x / sc) + zp, -128, 127).astype(np.int8)
            interp.set_tensor(idx, q)
        interp.invoke()
        lq = interp.get_tensor(out_d["index"])[0]
        logits = (lq.astype(np.float32) - float(out_zp)) * float(out_scale)
        logits -= logits.max()
        ex = np.exp(logits)
        p = ex / ex.sum()
        probs[i] = p
        preds[i] = int(np.argmax(lq))

    cm = confusion(y, preds, n_cls)
    tp = np.diag(cm).astype(float)
    rec = tp / np.maximum(cm.sum(axis=1), 1)
    prec = tp / np.maximum(cm.sum(axis=0), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    # Mean predicted probability assigned to the true class (confidence calibration view).
    mean_true_conf = [
        float(probs[y == c, c].mean()) if np.any(y == c) else 0.0 for c in range(n_cls)
    ]
    # Movement-only accuracy (diag[1:].sum() / cm[1:].sum()) and movement-only macro F1.
    mov_acc = float(tp[1:].sum() / max(1, cm[1:].sum()))
    mov_f1 = float(f1[1:].mean())
    return {
        "accuracy": float(tp.sum() / max(1, cm.sum())) * 100.0,
        "macro_f1": float(f1.mean()) * 100.0,
        "movement_acc": mov_acc * 100.0,
        "movement_f1": mov_f1 * 100.0,
        "per_class_recall": (rec * 100.0).tolist(),
        "per_class_precision": (prec * 100.0).tolist(),
        "per_class_f1": (f1 * 100.0).tolist(),
        "per_class_true_conf": (np.array(mean_true_conf) * 100.0).tolist(),
        "confusion_matrix": cm.tolist(),
    }


def _run_one(job: dict) -> dict:
    threads = str(job["threads"])
    os.environ["OMP_NUM_THREADS"] = threads
    os.environ["TF_NUM_INTRAOP_THREADS"] = threads
    os.environ["TF_NUM_INTEROP_THREADS"] = "1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

    import tensorflow as tf
    from .model import _imu_branch, build_fusion_model, build_semg_cnn

    tf.config.threading.set_intra_op_parallelism_threads(job["threads"])
    tf.config.threading.set_inter_op_parallelism_threads(1)

    variant = job["variant"]
    subject = job["subject"]
    seed = job["seed"]
    out_dir = Path(job["out_dir"])
    run_dir = out_dir / variant / f"subj{subject}" / f"seed{seed}"
    metrics_path = run_dir / "metrics_int8.json"
    if metrics_path.is_file():
        return json.loads(metrics_path.read_text())

    rc = variant.endswith("_rc")
    ds = build_arat6_dataset(Path(job["data_root"]), subject, rest_center_per_session=rc)
    n_cls = len(CLASS_NAMES)
    set_seed(seed)

    counts = np.maximum(np.bincount(ds["y_train"], minlength=n_cls), 1)
    mean_c = counts.sum() / n_cls
    class_weights = {i: float(np.sqrt(mean_c / c)) for i, c in enumerate(counts)}

    if variant == "semg_only":
        model = build_semg_cnn(input_shape=ds["emg_shape"], num_classes=n_cls)
        tr_x, va_x = ds["x_emg_train"], ds["x_emg_val"]
        rep = {"emg": ds["x_emg_train"]}
        va_map, te_map = {"emg": ds["x_emg_val"]}, {"emg": ds["x_emg_test"]}
    elif variant in ("fusion_raw", "fusion_rc"):
        model = build_fusion_model(emg_shape=ds["emg_shape"], imu_shape=ds["imu_shape"], num_classes=n_cls)
        tr_x = [ds["x_emg_train"], ds["x_imu_train"]]
        va_x = [ds["x_emg_val"], ds["x_imu_val"]]
        rep = {"emg": ds["x_emg_train"], "imu": ds["x_imu_train"]}
        va_map = {"emg": ds["x_emg_val"], "imu": ds["x_imu_val"]}
        te_map = {"emg": ds["x_emg_test"], "imu": ds["x_imu_test"]}
    elif variant in ("imu_only_raw", "imu_only_rc"):
        imu_in = tf.keras.Input(shape=ds["imu_shape"], name="imu")
        x = _imu_branch(imu_in)
        x = tf.keras.layers.Dense(64, activation="relu", name="dense_64")(x)
        x = tf.keras.layers.Dropout(0.3, name="drop_head")(x)
        logits = tf.keras.layers.Dense(n_cls, name="logits")(x)
        model = tf.keras.Model(inputs=imu_in, outputs=logits, name="imu_only")
        tr_x, va_x = ds["x_imu_train"], ds["x_imu_val"]
        rep = {"imu": ds["x_imu_train"]}
        va_map, te_map = {"imu": ds["x_imu_val"]}, {"imu": ds["x_imu_test"]}
    else:
        raise ValueError(variant)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="acc")],
    )
    model.fit(
        tr_x, ds["y_train"],
        validation_data=(va_x, ds["y_val"]),
        epochs=100, batch_size=64, class_weight=class_weights,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_acc", patience=20, restore_best_weights=True)],
        verbose=0,
    )

    blob = _convert_int8(model, rep)
    ensure_dir(run_dir)
    (run_dir / "model_int8.tflite").write_bytes(blob)

    val_m = _eval_int8(blob, va_map, ds["y_val"], n_cls)
    test_m = _eval_int8(blob, te_map, ds["y_test"], n_cls)

    res = {
        "variant": variant,
        "subject": subject,
        "seed": seed,
        "rest_centered_imu": rc,
        "class_names": CLASS_NAMES,
        "flatbuffer_bytes": len(blob),
        "n_train": int(len(ds["y_train"])),
        "n_val": int(len(ds["y_val"])),
        "n_test": int(len(ds["y_test"])),
        "val": val_m,
        "test": test_m,
    }
    write_json(metrics_path, res)
    print(
        f"[{variant:12s} S{subject} seed={seed}] "
        f"acc={test_m['accuracy']:5.2f}% F1={test_m['macro_f1']:5.2f}% "
        f"mov_acc={test_m['movement_acc']:5.2f}% mov_F1={test_m['movement_f1']:5.2f}%",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=pkg_root() / "artifacts" / "arat6_imu_eval")
    ap.add_argument("--subjects", type=str, default="1,2,3,4,5")
    ap.add_argument("--seeds", type=str, default="1337,1338,1339")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    subjects = [int(x) for x in args.subjects.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    variants = ("semg_only", "fusion_raw", "imu_only_raw", "fusion_rc", "imu_only_rc")
    threads = max(1, (os.cpu_count() or 4) // args.workers)

    jobs = [
        {
            "variant": v, "subject": s, "seed": seed,
            "data_root": str(args.data_root), "out_dir": str(args.out_dir),
            "threads": threads,
        }
        for s in subjects for v in variants for seed in seeds
    ]

    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_run_one, jobs):
            results.append(res)

    ensure_dir(args.out_dir)
    write_json(args.out_dir / "all_runs.json", results)

    # Aggregate per-subject & overall summaries + pooled confusion matrices.
    agg = {}
    for v in variants:
        v_runs = [r for r in results if r["variant"] == v]
        subj_means = {}
        cm_sum = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
        for s in subjects:
            sr = [r for r in v_runs if r["subject"] == s]
            cm_s = sum(np.array(r["test"]["confusion_matrix"], dtype=np.int64) for r in sr)
            cm_sum += cm_s
            subj_means[f"S{s}"] = {
                "acc": float(np.mean([r["test"]["accuracy"] for r in sr])),
                "macro_f1": float(np.mean([r["test"]["macro_f1"] for r in sr])),
                "mov_acc": float(np.mean([r["test"]["movement_acc"] for r in sr])),
                "mov_f1": float(np.mean([r["test"]["movement_f1"] for r in sr])),
                "per_class_f1": np.mean([r["test"]["per_class_f1"] for r in sr], axis=0).tolist(),
                "per_class_recall": np.mean([r["test"]["per_class_recall"] for r in sr], axis=0).tolist(),
                "per_class_true_conf": np.mean([r["test"]["per_class_true_conf"] for r in sr], axis=0).tolist(),
                "cm_sum": cm_s.tolist(),
            }
        # Grand mean across subjects (subject as unit of replication).
        agg[v] = {
            "overall_acc_mean": float(np.mean([subj_means[f"S{s}"]["acc"] for s in subjects])),
            "overall_acc_sd": float(np.std([subj_means[f"S{s}"]["acc"] for s in subjects], ddof=1)),
            "macro_f1_mean": float(np.mean([subj_means[f"S{s}"]["macro_f1"] for s in subjects])),
            "macro_f1_sd": float(np.std([subj_means[f"S{s}"]["macro_f1"] for s in subjects], ddof=1)),
            "mov_acc_mean": float(np.mean([subj_means[f"S{s}"]["mov_acc"] for s in subjects])),
            "mov_f1_mean": float(np.mean([subj_means[f"S{s}"]["mov_f1"] for s in subjects])),
            "per_class_f1_mean": np.mean([subj_means[f"S{s}"]["per_class_f1"] for s in subjects], axis=0).tolist(),
            "per_class_recall_mean": np.mean([subj_means[f"S{s}"]["per_class_recall"] for s in subjects], axis=0).tolist(),
            "per_class_true_conf_mean": np.mean([subj_means[f"S{s}"]["per_class_true_conf"] for s in subjects], axis=0).tolist(),
            "pooled_cm": cm_sum.tolist(),
            "by_subject": subj_means,
        }
    write_json(args.out_dir / "summary.json", agg)

    print("\n=== 5-SUBJECT GRAND SUMMARY (mean ± sd across S1..S5, 3 seeds each) ===")
    print(f"{'Variant':<14} {'Acc %':>13} {'Macro F1 %':>13} {'Mov Acc %':>10} {'Mov F1 %':>10}")
    for v in variants:
        a = agg[v]
        print(
            f"{v:<14} {a['overall_acc_mean']:5.2f} ± {a['overall_acc_sd']:4.2f}  "
            f"{a['macro_f1_mean']:5.2f} ± {a['macro_f1_sd']:4.2f}  "
            f"{a['mov_acc_mean']:9.2f}  {a['mov_f1_mean']:9.2f}"
        )

    print("\n=== PER-GESTURE F1 % (5-subject mean) ===")
    hdr = f"{'Gesture':<16}" + "".join(f"{v:>14}" for v in variants)
    print(hdr)
    for i, cname in enumerate(CLASS_NAMES):
        row = f"{cname:<16}" + "".join(f"{agg[v]['per_class_f1_mean'][i]:14.2f}" for v in variants)
        print(row)

    print("\n=== POOLED ROW-NORMALIZED CONFUSION MATRICES (% of true class, summed S1..S5 x 3 seeds) ===")
    short = [c.split("_")[0] for c in CLASS_NAMES]
    for v in ("semg_only", "fusion_raw", "imu_only_raw", "fusion_rc", "imu_only_rc"):
        cm = np.array(agg[v]["pooled_cm"], dtype=float)
        cm_pct = 100.0 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        print(f"\n--- {v} ---")
        print(f"{'True\\Pred':<10}" + "".join(f"{s:>8}" for s in short))
        for i, s in enumerate(short):
            print(f"{s:<10}" + "".join(f"{cm_pct[i, j]:8.1f}" for j in range(len(short))))


if __name__ == "__main__":
    main()
