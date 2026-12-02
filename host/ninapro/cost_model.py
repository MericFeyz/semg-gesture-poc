"""Per-operator cycle model for the nRF5340 (CMSIS-NN), fitted on board_bench data.

Each TFLite operator costs ``a * work + b`` cycles, with ``work`` derived from the
op's tensor shapes (MACs and outputs for CONV_2D / FULLY_CONNECTED, elements for
the rest) and ``b`` the fixed per-op overhead.  The model is fitted on measured
per-op cycles, validated leave-one-model-out, and then used to predict models
that have never run on the board (e.g. other sensor configurations).

    python -m ninapro.cost_model                     # fit + leave-one-model-out
    python -m ninapro.cost_model --predict a.tflite  # predict unseen models
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from scipy.optimize import nnls

from .utils import pkg_root, write_json

# Distinct-shape models with per-op board measurements (duplicates excluded),
# as paths under artifacts/ without the .json suffix.
FIT_LABELS = ("board_bench/semg_s1", "board_bench/semg_s2", "board_bench/semg_s4",
              "board_bench/early_2k", "board_bench/early_e12", "board_bench/fusion_k10",
              "board_bench/fusion_k10_e12", "board_bench/fusion_k10_s2", "board_bench/fusion_k10_s4",
              # Fixed-batch export and average-pool head (no EXPAND_DIMS / MEAN).
              "rewrite_ops/bench/rw_static_original", "rewrite_ops/bench/rw_static_avgpool",
              # Retrained with the new defaults (same shapes as rw_static_avgpool).
              "defaults_check/bench/defaults_fusion_k10_s2")


def op_features(model_path: Path) -> list[tuple[str, np.ndarray]]:
    """[(op_name, feature_vector)] in execution order; feature = (work terms..., 1)."""
    interp = tf.lite.Interpreter(
        model_path=str(model_path),
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    interp.allocate_tensors()
    shapes = {t["index"]: t["shape"] for t in interp.get_tensor_details()}
    feats = []
    for op in interp._get_ops_details():  # noqa: SLF001 - only shape metadata is read
        name = op["op_name"]
        out = int(np.prod(shapes[op["outputs"][0]]))
        inp = int(np.prod(shapes[op["inputs"][0]]))
        if name == "CONV_2D":
            w = shapes[op["inputs"][1]]  # [Cout, kh, kw, Cin]
            f = np.array([out * w[1] * w[2] * w[3], out, 1.0])
        elif name == "FULLY_CONNECTED":
            w = shapes[op["inputs"][1]]  # [out, in]
            f = np.array([w[0] * w[1], out, 1.0])
        elif name in ("MAX_POOL_2D", "AVERAGE_POOL_2D", "MEAN"):
            f = np.array([inp, 1.0])
        else:  # RESHAPE, EXPAND_DIMS, CONCATENATION: copies
            f = np.array([out, 1.0])
        feats.append((name, f.astype(np.float64)))
    return feats


def load_measured(artifacts: Path, label: str) -> tuple[list[tuple[str, np.ndarray]], list[int], int]:
    d = json.loads((artifacts / f"{label}.json").read_text())
    feats = op_features(pkg_root() / d["model"])
    ops = sorted(d["ops"], key=lambda o: o["index"])
    if [o["op"] for o in ops] != [n for n, _ in feats]:
        raise RuntimeError(f"{label}: board op order does not match the flatbuffer")
    return feats, [o["cycles"] for o in ops], d["invoke_cycles"]["mean"]


def fit(samples: list[tuple[str, np.ndarray, int]]) -> dict[str, np.ndarray]:
    """Non-negative least squares per op type."""
    coef = {}
    for name in sorted({n for n, _, _ in samples}):
        X = np.array([f for n, f, _ in samples if n == name])
        y = np.array([c for n, _, c in samples if n == name], dtype=np.float64)
        # Scale columns so NNLS is well conditioned, then undo the scaling.
        s = np.maximum(np.abs(X).max(0), 1.0)
        c, _ = nnls(X / s, y)
        coef[name] = c / s
    return coef


def predict(coef: dict[str, np.ndarray], feats: list[tuple[str, np.ndarray]]) -> tuple[float, dict[str, float]]:
    by_type: dict[str, float] = {}
    for name, f in feats:
        if name not in coef:
            raise KeyError(f"no cost coefficients for op {name}")
        by_type[name] = by_type.get(name, 0.0) + float(coef[name] @ f)
    return sum(by_type.values()), by_type


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--artifacts", type=Path, default=pkg_root() / "artifacts")
    ap.add_argument("--predict", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, default=pkg_root() / "artifacts" / "cost_model" / "cost_model.json")
    args = ap.parse_args()

    data = {l: load_measured(args.artifacts, l) for l in FIT_LABELS}

    def samples(labels):
        return [(n, f, c) for l in labels for (n, f), c in zip(data[l][0], data[l][1])]

    print(f"Leave-one-model-out (fit on the other {len(FIT_LABELS) - 1} models, predict the held-out total):")
    errs = []
    for held in FIT_LABELS:
        coef = fit(samples([l for l in FIT_LABELS if l != held]))
        try:
            pred, _ = predict(coef, data[held][0])
        except KeyError as e:  # the held-out model is the only one using this op
            print(f"  {held.split('/')[-1]:20s} skipped: {e.args[0]} appears in no other model")
            continue
        meas = data[held][2]
        errs.append((pred - meas) / meas * 100)
        print(f"  {held.split('/')[-1]:20s} measured {meas / 1e6:6.3f} M  predicted {pred / 1e6:6.3f} M  error {errs[-1]:+5.1f}%")
    print(f"  mean |error| = {np.mean(np.abs(errs)):.1f}%, max |error| = {np.max(np.abs(errs)):.1f}%")

    coef = fit(samples(FIT_LABELS))
    print(f"\nCoefficients (all {len(FIT_LABELS)} models):")
    for name, c in coef.items():
        terms = " + ".join(f"{v:.4g}*x{i}" for i, v in enumerate(c[:-1]))
        print(f"  {name:16s} cycles = {terms} + {c[-1]:.0f}")

    preds = {}
    for p in args.predict:
        total, by_type = predict(coef, op_features(p))
        preds[p.stem] = {"cycles": total, "by_type": by_type}
        print(f"\nPrediction {p.name}: {total / 1e6:.3f} M cycles")
        for name, v in sorted(by_type.items(), key=lambda kv: -kv[1]):
            print(f"    {name:16s} {v / 1e6:6.3f} M")

    write_json(args.out, {
        "fit_models": list(FIT_LABELS),
        "loo_error_pct": dict(zip(FIT_LABELS, errs)),
        "coefficients": {k: v.tolist() for k, v in coef.items()},
        "predictions": preds,
    })


if __name__ == "__main__":
    main()
