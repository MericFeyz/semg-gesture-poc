"""Shared int8 sample-streaming protocol and host session.

Wire format (little-endian)
---------------------------
Session header (32 bytes)::

    magic          4s   b"SEMG"
    version        B    2
    flags          B    bit0 = IMU present
    semg_channels  B
    imu_channels   B
    window_size    H    sEMG samples per window
    hop            H    sEMG samples between window flushes
    imu_window_size H   IMU samples per window
    semg_fs        I
    imu_fs         I
    semg_scale     f
    semg_zero_point b
    imu_scale      f
    imu_zero_point b

Data packet::

    type   B    1 = sEMG, 2 = IMU
    count  H
    data   int8[count * channels]  (time-major)

The host sends model-ready int8 samples, quantized with the model's own input
scale/zero-point. The MCU owns normalization's downstream half only: it copies
bytes into the input tensors and owns the sliding window.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from .data import FS, NUM_EMG_CHANNELS, STRIDE, _dominant, imu_columns, window_split
from .loader import load_subjects
from .utils import read_json

MAGIC = b"SEMG"
VERSION = 2
PKT_SEMG = 1
PKT_IMU = 2

HEADER_FMT = "<4sBBBBHHHIIfbfb"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
PACKET_FMT = "<BH"
PACKET_SIZE = struct.calcsize(PACKET_FMT)


class ProtocolError(RuntimeError):
    pass


class Transport(Protocol):
    def write(self, data: bytes) -> None: ...
    def readline(self, timeout: float = 10.0) -> str | None: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class InputQuant:
    scale: float
    zero_point: int


@dataclass(frozen=True)
class StreamProfile:
    window_size: int
    hop: int
    semg_channels: int
    semg_fs: int
    semg_quant: InputQuant
    imu_window_size: int = 0
    imu_channels: int = 0
    imu_fs: int = 0
    imu_quant: InputQuant | None = None

    @property
    def has_imu(self) -> bool:
        return self.imu_channels > 0

    @property
    def imu_decimation(self) -> int:
        if not self.has_imu:
            return 0
        return self.semg_fs // self.imu_fs

    @classmethod
    def from_model_io(cls, path: Path) -> "StreamProfile":
        io = read_json(Path(path))
        inputs = io["inputs"]
        if not inputs:
            raise ValueError(f"{path}: no inputs in model IO")
        semg = io.get("semg") or next(
            (t for t in inputs if t.get("key") == "emg"), None
        )
        if semg is None:
            semg = inputs[0]
        semg_shape = semg["shape"]
        if len(semg_shape) != 3:
            raise ValueError(f"{path}: unexpected sEMG input shape {semg_shape}")
        semg_quant = InputQuant(float(semg["scale"]), int(semg["zero_point"]))
        imu = io.get("imu") or next(
            (t for t in inputs if t.get("key") == "imu"), None
        )
        has_imu = imu is not None
        if has_imu:
            imu_shape = imu["shape"]
            if len(imu_shape) != 3:
                raise ValueError(f"{path}: unexpected IMU input shape {imu_shape}")
            return cls(
                window_size=int(semg_shape[1]),
                hop=int(io.get("hop", STRIDE)),
                semg_channels=int(semg_shape[2]),
                semg_fs=int(io.get("semg_fs", FS)),
                semg_quant=semg_quant,
                imu_window_size=int(imu_shape[1]),
                imu_channels=int(imu_shape[2]),
                imu_fs=int(io.get("imu_fs", 0)),
                imu_quant=InputQuant(float(imu["scale"]), int(imu["zero_point"])),
            )
        return cls(
            window_size=int(semg_shape[1]),
            hop=int(io.get("hop", STRIDE)),
            semg_channels=int(semg_shape[2]),
            semg_fs=int(io.get("semg_fs", FS)),
            semg_quant=semg_quant,
        )


def encode_header(profile: StreamProfile) -> bytes:
    flags = 1 if profile.has_imu else 0
    imu_q = profile.imu_quant or InputQuant(0.0, 0)
    blob = struct.pack(
        HEADER_FMT,
        MAGIC,
        VERSION,
        flags,
        profile.semg_channels,
        profile.imu_channels,
        profile.window_size,
        profile.hop,
        profile.imu_window_size,
        profile.semg_fs,
        profile.imu_fs,
        profile.semg_quant.scale,
        profile.semg_quant.zero_point,
        imu_q.scale,
        imu_q.zero_point,
    )
    if len(blob) != HEADER_SIZE:
        raise AssertionError(f"header size {len(blob)} != {HEADER_SIZE}")
    return blob


def encode_packet(ptype: int, samples: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(samples, dtype=np.int8)
    if arr.ndim != 2:
        raise ValueError(f"packet samples must be 2-D, got {arr.shape}")
    count = int(arr.shape[0])
    if count > 0xFFFF:
        raise ValueError("packet sample count does not fit u16")
    return struct.pack(PACKET_FMT, ptype, count) + arr.tobytes(order="C")


def quantize_signal(values: np.ndarray, mean: np.ndarray, std: np.ndarray,
                    quant: InputQuant) -> np.ndarray:
    z = (values.astype(np.float32) - mean) / (std + 1e-6)
    q = np.round(z / quant.scale + quant.zero_point)
    return np.clip(q, -128, 127).astype(np.int8)


@dataclass
class StreamData:
    semg_codes: np.ndarray
    window_starts: np.ndarray
    labels: np.ndarray
    split: np.ndarray
    imu_codes: np.ndarray | None = None


def load_stream_data(
    *,
    data_root: Path,
    subject: int,
    profile: StreamProfile,
    metrics_path: Path,
) -> StreamData:
    metrics = read_json(Path(metrics_path))
    emg_mean = np.asarray(metrics["channel_mean"], dtype=np.float32)
    emg_std = np.asarray(metrics["channel_std"], dtype=np.float32)

    raw = load_subjects([subject], exercises=(1,), parent_dir=str(data_root))
    if not raw:
        raise SystemExit("No data loaded. Check data_root and subject id.")
    file_data = raw[next(iter(raw))]
    emg = np.asarray(file_data["emg"], dtype=np.float32)
    restimulus = np.asarray(file_data["restimulus"], dtype=np.int64).ravel()
    rerepetition = np.asarray(file_data["rerepetition"], dtype=np.int64).ravel()

    if emg.shape[1] != profile.semg_channels:
        raise ValueError(
            f"data has {emg.shape[1]} sEMG channels, profile expects {profile.semg_channels}"
        )

    starts = np.arange(0, emg.shape[0] - profile.window_size + 1, profile.hop, dtype=np.int64)
    labels = np.array(
        [_dominant(restimulus[s : s + profile.window_size]) for s in starts],
        dtype=np.int64,
    )
    split = window_split(
        restimulus,
        rerepetition,
        starts.shape[0],
        window_size=profile.window_size,
        stride=profile.hop,
    )

    semg_codes = quantize_signal(emg, emg_mean, emg_std, profile.semg_quant)

    imu_codes = None
    if profile.has_imu:
        if profile.imu_fs <= 0 or profile.semg_fs % profile.imu_fs != 0:
            raise ValueError(f"invalid IMU rate: {profile.imu_fs}")
        if "imu_mean" not in metrics or metrics["imu_mean"] is None:
            raise ValueError(f"{metrics_path}: missing IMU normalization statistics")
        imu_mean = np.asarray(metrics["imu_mean"], dtype=np.float32)
        imu_std = np.asarray(metrics["imu_std"], dtype=np.float32)
        if imu_mean.shape[0] != profile.imu_channels:
            raise ValueError("IMU channel count does not match normalization statistics")
        acc = np.asarray(file_data["acc"], dtype=np.float32)
        electrode_ids = tuple(int(v) for v in metrics["imu_electrode_ids"])
        cols = imu_columns(electrode_ids)
        acc_dec = acc[:, cols][:: profile.imu_decimation]
        imu_codes = quantize_signal(acc_dec, imu_mean, imu_std, profile.imu_quant)

    return StreamData(
        semg_codes=semg_codes,
        window_starts=starts,
        labels=labels,
        split=split,
        imu_codes=imu_codes,
    )


def select_window_indices(data: StreamData, split: str, start: int, num_windows: int) -> np.ndarray:
    idxs = np.arange(data.window_starts.shape[0])
    if split != "all":
        idxs = idxs[data.split[idxs] == split]
    idxs = idxs[start:]
    if num_windows > 0:
        idxs = idxs[:num_windows]
    if idxs.size == 0:
        raise SystemExit(f"no windows selected (split={split}, start={start}, num={num_windows})")
    return idxs


@dataclass
class Prediction:
    local_start: int
    global_start: int
    cls: int
    name: str


@dataclass
class StreamRun:
    predictions: list[Prediction] = field(default_factory=list)
    acks: int = 0
    debug_lines: list[str] = field(default_factory=list)
    inf_ms: list[int] = field(default_factory=list)


def _parse_debug(line: str, run: StreamRun) -> None:
    run.debug_lines.append(line)
    for token in line.replace(",", " ").split():
        if token.startswith("inf_ms="):
            try:
                run.inf_ms.append(int(token.split("=", 1)[1]))
            except ValueError:
                pass


def read_protocol_line(transport: Transport, run: StreamRun, timeout: float = 30.0) -> str | None:
    while True:
        line = transport.readline(timeout)
        if line is None:
            return None
        text = line.strip()
        if not text:
            continue
        if text.startswith(("D:", "DBG:")):
            _parse_debug(text, run)
            continue
        if text.startswith("ERR:"):
            raise ProtocolError(text)
        return text


def wait_ready(transport: Transport, timeout: float = 30.0) -> None:
    while True:
        line = transport.readline(timeout)
        if line is None:
            raise TimeoutError("timed out waiting for READY")
        text = line.strip()
        if text == "READY":
            return
        if text.startswith("ERR:"):
            raise ProtocolError(text)


def run_stream(
    transport: Transport,
    profile: StreamProfile,
    data: StreamData,
    *,
    start_sample: int,
    end_sample: int,
    timeout: float = 30.0,
) -> StreamRun:
    """Stream a contiguous sample range and collect MCU predictions.

    ``start_sample`` must be a window start (a multiple of ``hop``). The first
    sEMG packet carries ``window_size`` samples, subsequent packets carry
    ``hop`` samples, so the MCU emits exactly one reply per packet.
    """
    if start_sample % profile.hop != 0:
        raise ValueError("start_sample must align to the window grid")
    if profile.has_imu and start_sample % profile.imu_decimation != 0:
        raise ValueError("start_sample must align to the IMU decimation grid")
    if end_sample <= start_sample:
        raise ValueError("empty stream range")
    if profile.has_imu and data.imu_codes is None:
        raise ValueError("profile expects IMU but no IMU codes were loaded")

    wait_ready(transport, timeout)
    transport.write(encode_header(profile))

    run = StreamRun()
    local = 0
    total = end_sample - start_sample
    imu_sent = start_sample // profile.imu_decimation if profile.has_imu else 0

    while local < total:
        chunk = profile.window_size if local == 0 else profile.hop
        chunk = min(chunk, total - local)
        c0 = start_sample + local
        c1 = c0 + chunk

        if profile.has_imu:
            imu_end = c1 // profile.imu_decimation
            if imu_end > imu_sent:
                imu_chunk = data.imu_codes[imu_sent:imu_end]
                transport.write(encode_packet(PKT_IMU, imu_chunk))
                imu_sent = imu_end

        transport.write(encode_packet(PKT_SEMG, data.semg_codes[c0:c1]))
        reply = read_protocol_line(transport, run, timeout)
        if reply is None:
            raise TimeoutError(
                f"MCU timeout after sEMG chunk ending at local {local + chunk}"
            )

        if reply.startswith("ACK"):
            run.acks += 1
        else:
            parts = reply.split()
            if len(parts) < 3 or not parts[0].lstrip("-").isdigit():
                raise ProtocolError(f"unparseable prediction line: {reply!r}")
            local_start = int(parts[2])
            run.predictions.append(
                Prediction(
                    local_start=local_start,
                    global_start=start_sample + local_start,
                    cls=int(parts[0]),
                    name=parts[1],
                )
            )

        local += chunk

    return run


def stream_range_for_windows(
    profile: StreamProfile,
    data: StreamData,
    idxs: np.ndarray,
) -> tuple[int, int]:
    """Smallest contiguous sample range covering the selected windows."""
    first = int(data.window_starts[idxs[0]])
    last = int(data.window_starts[idxs[-1]]) + profile.window_size
    return first, last


class SerialTransport:
    def __init__(self, port: str, baud: int):
        try:
            import serial  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover
            raise SystemExit("pyserial is required: pip install pyserial") from exc
        self.ser = serial.Serial(port, baud, timeout=10)
        self.ser.reset_input_buffer()

    def write(self, data: bytes) -> None:
        self.ser.write(data)
        self.ser.flush()

    def readline(self, timeout: float = 10.0) -> str | None:
        self.ser.timeout = timeout
        line = self.ser.readline()
        if not line:
            return None
        return line.decode("utf-8", "replace")

    def close(self) -> None:
        self.ser.close()
