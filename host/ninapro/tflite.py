"""TFLite conversion and IO helpers (float32 + full-int8)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import tensorflow as tf


def convert_saved_model_to_tflite(saved_model_dir: Path) -> bytes:
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    return converter.convert()


def convert_saved_model_to_int8_tflite(
    saved_model_dir: Path,
    *,
    representative_samples: Iterable[np.ndarray],
) -> bytes:
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    def rep_dataset():
        for sample in representative_samples:
            yield [sample.astype(np.float32, copy=False)]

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
class TfliteIo:
    input_dtype: np.dtype
    input_quant: QuantParams | None
    output_dtype: np.dtype
    output_quant: QuantParams | None


def get_tflite_io(interpreter: tf.lite.Interpreter) -> TfliteIo:
    in_info = interpreter.get_input_details()[0]
    out_info = interpreter.get_output_details()[0]

    in_quant = None
    if tuple(in_info.get("quantization", (0.0, 0))) != (0.0, 0):
        scale, zp = in_info["quantization"]
        in_quant = QuantParams(scale=float(scale), zero_point=int(zp))

    out_quant = None
    if tuple(out_info.get("quantization", (0.0, 0))) != (0.0, 0):
        scale, zp = out_info["quantization"]
        out_quant = QuantParams(scale=float(scale), zero_point=int(zp))

    return TfliteIo(
        input_dtype=np.dtype(in_info["dtype"]),
        input_quant=in_quant,
        output_dtype=np.dtype(out_info["dtype"]),
        output_quant=out_quant,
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
