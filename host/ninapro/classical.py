"""Classical baseline: 4 hand-crafted time-domain features per channel + random forest.

Features per channel and window (Hudgins' TD set with RMS in place of MAV):
RMS, waveform length (WL), zero crossings (ZC), slope-sign changes (SSC).
Computed on the same z-scored (and, for k_s > 1, anti-aliased + decimated)
windows the neural networks see. Fusion (option A) appends the same four
features of the three IMU axes; the IMU feature set is fixed for every
configuration, only the sEMG side changes.

Usage:
    python -m ninapro.classical --subject 1 --emg-decimation 2 [--fusion] --seed 1337 --out-dir <dir>
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .data import build_dataset
from .utils import ensure_dir, pkg_root, write_json

FEATURES = ("rms", "wl", "zc", "ssc")
THRESHOLD = 0.01  # z-score units, for ZC and SSC


def td_features(x: np.ndarray, thr: float = THRESHOLD) -> np.ndarray:
    """x: [N, T, C] -> [N, 4*C] laid out feature-major (rms_c0..rms_cC, wl_..., ...)."""
    x = x.astype(np.float32, copy=False)
    d = np.diff(x, axis=1)  # [N, T-1, C]
    rms = np.sqrt(np.mean(x * x, axis=1))
    wl = np.sum(np.abs(d), axis=1)
    zc = np.sum((x[:, :-1] * x[:, 1:] < 0) & (np.abs(d) >= thr), axis=1)
    ssc = np.sum((-d[:, :-1] * d[:, 1:]) >= thr, axis=1)  # (x_i - x_{i-1}) * (x_i - x_{i+1})
    return np.concatenate([rms, wl, zc.astype(np.float32), ssc.astype(np.float32)], axis=1)


def macro_f1(cm: np.ndarray) -> float:
    tp = np.diag(cm).astype(float)
    prec = tp / np.maximum(cm.sum(axis=0), 1)
    rec = tp / np.maximum(cm.sum(axis=1), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    return float(f1.mean())


def confusion(y: np.ndarray, p: np.ndarray, n: int) -> np.ndarray:
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (y, p), 1)
    return cm


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", type=Path, default=pkg_root() / "data")
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--exercise", type=int, default=1)
    ap.add_argument("--emg-decimation", type=int, default=1)
    ap.add_argument("--fusion", action="store_true")
    ap.add_argument("--imu-decimation", type=int, default=10)
    ap.add_argument("--imu-electrodes", type=str, default="0")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--n-estimators", type=int, default=100)
    ap.add_argument("--max-depth", type=int, default=20)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    ds = build_dataset(
        data_root=args.data_root,
        subject=args.subject,
        exercises=(args.exercise,),
        include_imu=args.fusion,
        imu_decimation=args.imu_decimation,
        imu_electrode_ids=tuple(int(v) for v in args.imu_electrodes.split(",") if v.strip()),
        emg_decimation=args.emg_decimation,
    )

    def feats(emg: np.ndarray, imu: np.ndarray | None) -> np.ndarray:
        f = td_features(emg)
        return f if imu is None else np.concatenate([f, td_features(imu)], axis=1)

    f_tr = feats(ds.x_train, ds.x_imu_train if args.fusion else None)
    f_va = feats(ds.x_val, ds.x_imu_val if args.fusion else None)
    f_te = feats(ds.x_test, ds.x_imu_test if args.fusion else None)

    n_cls = len(ds.class_names)
    counts = np.maximum(np.bincount(ds.y_train, minlength=n_cls), 1)
    w_cls = np.sqrt((counts.sum() / n_cls) / counts)  # same sqrt-inverse-frequency weights as the NNs

    rf = RandomForestClassifier(
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        random_state=args.seed, n_jobs=args.n_jobs,
    )
    t0 = time.time()
    rf.fit(f_tr, ds.y_train, sample_weight=w_cls[ds.y_train])
    fit_s = time.time() - t0

    # Cost-side descriptors (analytic; not measured on the board).
    t_emg, c_emg = ds.x_train.shape[1:]
    t_imu, c_imu = (ds.x_imu_train.shape[1:] if args.fusion else (0, 0))
    paths = rf.decision_path(f_te)[0]
    mean_nodes_visited = float(paths.sum() / len(f_te))  # summed over all trees
    total_nodes = int(sum(e.tree_.node_count for e in rf.estimators_))

    ensure_dir(args.out_dir)
    stem = ("fusion_k10" if args.fusion else "semg") + (f"_s{args.emg_decimation}" if args.emg_decimation > 1 else "")
    for split, f, y in (("test", f_te, ds.y_test), ("val", f_va, ds.y_val)):
        cm = confusion(y, rf.predict(f), n_cls)
        out = {
            "arch": "rf",
            "variant": "fusion" if args.fusion else "semg_only",
            "subject": args.subject,
            "seed": args.seed,
            "split": split,
            "emg_decimation": args.emg_decimation,
            "emg_fs": float(ds.emg_fs),
            "features": list(FEATURES),
            "threshold": THRESHOLD,
            "n_features": int(f.shape[1]),
            "n_estimators": args.n_estimators,
            "max_depth": args.max_depth,
            "total_nodes": total_nodes,
            "mean_nodes_visited": mean_nodes_visited,
            "feature_input_samples": int(t_emg * c_emg + t_imu * c_imu),
            "fit_seconds": fit_s,
            "num_samples": int(len(y)),
            "accuracy": float(np.trace(cm) / cm.sum()),
            "macro_f1": macro_f1(cm),
            "class_names": ds.class_names,
            "confusion_matrix": cm.tolist(),
        }
        suffix = "" if split == "test" else "_val"
        write_json(args.out_dir / f"metrics_rf_{stem}{suffix}.json", out)
        print(f"{split}: acc={out['accuracy']:.4f} macroF1={out['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
