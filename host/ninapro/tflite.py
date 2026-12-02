"""TFLite conversion and IO helpers (float32 + full-int8, 1 or 2 inputs)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import tensorflow as tf


def export_saved_model(model: tf.keras.Model, saved_model_dir: Path) -> None:
    """Export a Keras model with a fixed batch of 1, as deployed.

    With an unknown batch the converter wraps Conv1D/MaxPool1D in EXPAND_DIMS/RESHAPE
    copies and emits runtime shape ops; on the nRF5340 that cost ~3% cycles and
    ~23% peak arena for the fusion model.
    """
    specs = [
        tf.TensorSpec((1,) + tuple(t.shape[1:]), tf.float32, name=t.name.split(":")[0])
        for t in model.inputs
    ]
    model.export(str(saved_model_dir), input_signature=[specs if len(specs) > 1 else specs[0]])


def convert_saved_model_to_tflite(saved_model_dir: Path) -> bytes:
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    return converter.convert()


def convert_saved_model_to_int8_tflite(
    saved_model_dir: Path,
    *,
    representative_samples: Iterable[Sequence[np.ndarray]],
) -> bytes:
    """Full-int8 conversion for a one- or two-input SavedModel.

    Each representative sample is a sequence of arrays, one per model input,
    already carrying the batch dimension (fixed at 1).
    """
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    def rep_dataset():
        for sample in representative_samples:
            yield [np.asarray(x, dtype=np.float32) for x in sample]

    converter.representative_dataset = rep_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    converter.experimental_new_quantizer = True
    return converter.convert()


@dataclass(frozen=True)
class QuantParams:
    scale: float
    zero_point: int


@dataclass(frozen=True)
class TensorIo:
    name: str
    shape: tuple[int, ...]
    dtype: np.dtype
    quant: QuantParams | None


@dataclass(frozen=True)
class TfliteIo:
    input_dtype: np.dtype
    input_quant: QuantParams | None
    output_dtype: np.dtype
    output_quant: QuantParams | None


def _quant_from_detail(detail: dict) -> QuantParams | None:
    q = tuple(detail.get("quantization", (0.0, 0)))
    if q == (0.0, 0):
        return None
    scale, zp = q
    return QuantParams(scale=float(scale), zero_point=int(zp))


def get_tflite_inputs(interpreter: tf.lite.Interpreter) -> list[TensorIo]:
    inputs = []
    for info in interpreter.get_input_details():
        inputs.append(
            TensorIo(
                name=str(info.get("name", "")),
                shape=tuple(int(v) for v in info["shape"]),
                dtype=np.dtype(info["dtype"]),
                quant=_quant_from_detail(info),
            )
        )
    return inputs


def get_tflite_output(interpreter: tf.lite.Interpreter) -> TensorIo:
    info = interpreter.get_output_details()[0]
    return TensorIo(
        name=str(info.get("name", "")),
        shape=tuple(int(v) for v in info["shape"]),
        dtype=np.dtype(info["dtype"]),
        quant=_quant_from_detail(info),
    )


def get_tflite_io(interpreter: tf.lite.Interpreter) -> TfliteIo:
    """Backward-compatible single-input/output view."""
    in_info = interpreter.get_input_details()[0]
    out_info = interpreter.get_output_details()[0]
    return TfliteIo(
        input_dtype=np.dtype(in_info["dtype"]),
        input_quant=_quant_from_detail(in_info),
        output_dtype=np.dtype(out_info["dtype"]),
        output_quant=_quant_from_detail(out_info),
    )


def quantize_input(x: np.ndarray, qp: QuantParams) -> np.ndarray:
    q = np.round(x / qp.scale + qp.zero_point)
    q = np.clip(q, -128, 127)
    return q.astype(np.int8)


def dequantize_output(y: np.ndarray, qp: QuantParams) -> np.ndarray:
    return (y.astype(np.float32) - qp.zero_point) * qp.scale


def write_bytes(path: Path, blob: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
