"""Rewrite a trained fusion model's graph for cheaper TFLM ops -- no retraining.

Two function-preserving rewrites, applied to the *trained* weights:

1. ``avgpool``: GlobalAveragePooling1D (-> slow TFLite MEAN) becomes a full-length
   AveragePooling (-> CMSIS-NN AVERAGE_POOL_2D).  Same function: mean over time.
2. ``avgpool_2d``: additionally Conv1D/MaxPool1D become Conv2D/MaxPool2D with a
   1 x k kernel on a height-1 tensor, so the converter no longer wraps every op in
   EXPAND_DIMS/RESHAPE copies.  A Conv1D kernel [k, Cin, Cout] is the Conv2D
   kernel [1, k, Cin, Cout] -- the same numbers.  One reshape per input remains.

Each variant is quantized with the same calibration windows as ``quantize_int8``
and compared against the original on float logits, int8 outputs and accuracy.

    python -m ninapro.rewrite_ops --saved-model .../saved_model_fusion_k10_s2 --emg-decimation 2
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf

from .data import build_dataset
from .tflite import convert_saved_model_to_int8_tflite
from .utils import pkg_root, write_json

L = tf.keras.layers


def load_weights(saved_model: Path) -> dict[str, np.ndarray]:
    obj = tf.saved_model.load(str(saved_model))
    return {v.name.split(":")[0]: v.numpy() for v in obj.variables if "seed_generator" not in v.name}


def build(variant: str, emg_shape, imu_shape, num_classes: int) -> tf.keras.Model:
    """The fusion architecture of ``model.build_fusion_model`` in one of three op layouts."""
    two_d = variant == "avgpool_2d"

    def conv(x, filters, k, name):
        if two_d:
            return L.Conv2D(filters, (1, k), padding="same", activation="relu", name=name)(x)
        return L.Conv1D(filters, k, padding="same", activation="relu", name=name)(x)

    def maxpool(x, p, name):
        return L.MaxPool2D((1, p), name=name)(x) if two_d else L.MaxPool1D(p, name=name)(x)

    def gap(x, name):
        if variant == "original":
            return L.GlobalAveragePooling1D(name=name)(x)
        steps = x.shape[2] if two_d else x.shape[1]
        x = L.AveragePooling2D((1, steps), name=name)(x) if two_d else L.AveragePooling1D(steps, name=name)(x)
        # Static-shape reshape: Flatten emits SHAPE/STRIDED_SLICE/PACK at runtime.
        return L.Reshape((x.shape[-1],), name=f"{name}_flat")(x)

    # Fixed batch of 1 (as deployed): keeps every reshape static so no SHAPE/PACK ops appear.
    emg_in = tf.keras.Input(shape=emg_shape, batch_size=1, name="emg")
    imu_in = tf.keras.Input(shape=imu_shape, batch_size=1, name="imu")
    e = L.Reshape((1,) + tuple(emg_shape), name="emg_2d")(emg_in) if two_d else emg_in
    i = L.Reshape((1,) + tuple(imu_shape), name="imu_2d")(imu_in) if two_d else imu_in

    e = conv(e, 32, 5, "conv1")
    e = maxpool(e, 4, "pool1")
    e = L.Dropout(0.3, name="drop1")(e)
    e = conv(e, 64, 5, "conv2")
    e = maxpool(e, 4, "pool2")
    e = L.Dropout(0.3, name="drop2")(e)
    e = conv(e, 128, 3, "conv3")
    e = gap(e, "gap")

    i = conv(i, 16, 3, "imu_conv1")
    i = maxpool(i, 2, "imu_pool1")
    i = conv(i, 32, 3, "imu_conv2")
    i = gap(i, "imu_gap")
    i = L.Dense(16, activation="relu", name="imu_dense16")(i)

    x = L.Concatenate(name="fusion")([e, i])
    x = L.Dense(64, activation="relu", name="dense_64")(x)
    x = L.Dropout(0.3, name="drop_head")(x)
    logits = L.Dense(num_classes, name="logits")(x)
    return tf.keras.Model(inputs=[emg_in, imu_in], outputs=logits, name=f"fusion_{variant}")


def set_weights(model: tf.keras.Model, w: dict[str, np.ndarray]) -> None:
    for layer in model.layers:
        if f"{layer.name}/kernel" not in w:
            continue
        kernel = w[f"{layer.name}/kernel"]
        if isinstance(layer, L.Conv2D):
            kernel = kernel[None, ...]  # Conv1D [k, Cin, Cout] -> Conv2D [1, k, Cin, Cout]
        layer.set_weights([kernel, w[f"{layer.name}/bias"]])


def to_int8(model: tf.keras.Model, ds, n_rep: int) -> bytes:
    """Same calibration windows as quantize_int8 (linspace over the train split)."""
    idx = np.linspace(0, len(ds.x_train) - 1, min(n_rep, len(ds.x_train))).astype(int)
    with tempfile.TemporaryDirectory() as d:
        # Export with the fixed [1, ...] input shapes; the default signature has an
        # unknown batch, which makes every reshape compute its shape at runtime.
        specs = [tf.TensorSpec(t.shape, tf.float32, name=n) for t, n in zip(model.inputs, ("emg", "imu"))]
        model.export(d, input_signature=[specs])
        for order in (("emg", "imu"), ("imu", "emg")):
            reps = [[(ds.x_train if k == "emg" else ds.x_imu_train)[i][None] for k in order] for i in idx]
            try:
                return convert_saved_model_to_int8_tflite(Path(d), representative_samples=reps)
            except Exception:  # noqa: BLE001 - wrong input order for this graph
                continue
    raise RuntimeError("int8 conversion failed for both input orders")


def run_int8(blob: bytes, x_emg, x_imu) -> np.ndarray:
    interp = tf.lite.Interpreter(
        model_content=blob,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    interp.allocate_tensors()
    ins = interp.get_input_details()
    out = interp.get_output_details()[0]
    res = np.empty((len(x_emg), out["shape"][-1]), dtype=np.int8)
    for n in range(len(x_emg)):
        for d in ins:
            x = x_emg[n] if tuple(d["shape"][1:]) == x_emg.shape[1:] else x_imu[n]
            scale, zp = d["quantization"]
            interp.set_tensor(d["index"], np.clip(np.round(x / scale) + zp, -128, 127).astype(np.int8)[None])
        interp.invoke()
        res[n] = interp.get_tensor(out["index"])[0]
    return res


def op_names(blob: bytes) -> list[str]:
    interp = tf.lite.Interpreter(
        model_content=blob,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    interp.allocate_tensors()
    return [op["op_name"] for op in interp._get_ops_details()]  # noqa: SLF001


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--saved-model", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=pkg_root() / "data")
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--emg-decimation", type=int, default=1)
    ap.add_argument("--imu-decimation", type=int, default=10)
    ap.add_argument("--num-representative", type=int, default=500)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    with contextlib.redirect_stdout(io.StringIO()):
        ds = build_dataset(data_root=args.data_root, subject=args.subject, include_imu=True,
                           imu_decimation=args.imu_decimation, emg_decimation=args.emg_decimation)
    w = load_weights(args.saved_model)
    # Reference: the trained SavedModel itself, called by input name.
    served = tf.saved_model.load(str(args.saved_model)).signatures["serving_default"]
    out = served(emg=tf.constant(ds.x_test), imu=tf.constant(ds.x_imu_test))
    ref_logits = next(iter(out.values())).numpy()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    base_int8 = None
    preds = {}
    for variant in ("original", "avgpool", "avgpool_2d"):
        model = build(variant, ds.input_shape, ds.imu_shape, len(ds.class_names))
        set_weights(model, w)
        logits = model.predict([ds.x_test, ds.x_imu_test], batch_size=1, verbose=0)
        if ref_logits is None:  # positional signature: compare against the rebuilt original
            ref_logits = logits
        blob = to_int8(model, ds, args.num_representative)
        q_test = run_int8(blob, ds.x_test, ds.x_imu_test)
        q_val = run_int8(blob, ds.x_val, ds.x_imu_val)
        if base_int8 is None:
            base_int8 = (q_test, q_val)
        preds[variant] = q_test
        ops = op_names(blob)
        name = f"fusion_k10_s{args.emg_decimation}_{variant}"
        (args.out_dir / f"{name}_int8.tflite").write_bytes(blob)
        (args.out_dir / f"{name}_metrics.json").write_text(json.dumps({
            "class_names": ds.class_names, "input_shape": list(ds.input_shape),
            "imu_shape": list(ds.imu_shape)}))
        report[variant] = {
            "float_max_abs_logit_diff_vs_trained": float(np.abs(logits - ref_logits).max()),
            "float_argmax_agree_vs_trained": float(np.mean(logits.argmax(1) == ref_logits.argmax(1))),
            "int8_test_acc": float(np.mean(q_test.argmax(1) == ds.y_test) * 100),
            "int8_val_acc": float(np.mean(q_val.argmax(1) == ds.y_val) * 100),
            "int8_pred_agree_vs_original_test": int(np.sum(q_test.argmax(1) == base_int8[0].argmax(1))),
            "int8_max_lsb_diff_vs_original_test": int(np.abs(q_test.astype(int) - base_int8[0].astype(int)).max()),
            "n_test": int(len(ds.y_test)),
            "ops": {o: ops.count(o) for o in sorted(set(ops))},
            "flatbuffer_bytes": len(blob),
        }
        r = report[variant]
        print(f"{variant:11s} float |dlogit|max={r['float_max_abs_logit_diff_vs_trained']:.2e} "
              f"int8 test={r['int8_test_acc']:.2f}% val={r['int8_val_acc']:.2f}% "
              f"same-pred-as-original={r['int8_pred_agree_vs_original_test']}/{r['n_test']} "
              f"max-LSB-diff={r['int8_max_lsb_diff_vs_original_test']} ops={r['ops']}")
    same = int(np.sum(preds["avgpool"].argmax(1) == preds["avgpool_2d"].argmax(1)))
    bit_exact = bool(np.array_equal(preds["avgpool"], preds["avgpool_2d"]))
    report["avgpool_vs_avgpool_2d"] = {"same_pred": same, "int8_outputs_bit_exact": bit_exact}
    print(f"avgpool vs avgpool_2d: same prediction {same}/{len(ds.y_test)}, int8 outputs bit-exact: {bit_exact}")
    write_json(args.out_dir / "rewrite_report.json", report)


if __name__ == "__main__":
    main()
