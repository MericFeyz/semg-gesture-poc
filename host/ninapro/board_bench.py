"""Build, flash and benchmark models on the nRF5340 DK; write one JSON per model.

For every ``--model`` the script exports it into ``app/src``, builds the firmware
(``SEMG_BENCH`` in ``app/src/main.cpp`` runs a boot-time benchmark), flashes the
board, resets it and captures the ``B:``/``D:`` lines from the app UART.  The
board's output tensor for the deterministic LCG input is compared against host
TFLite on the same input.

    python -m ninapro.board_bench \\
        --workspace /home/mfeyz/Work/semg-workspace \\
        --model early_2k=artifacts/early_fusion/seed1337/model_early_fusion_e1_2k_int8.tflite:artifacts/early_fusion/seed1337/train_metrics_early_fusion_e1_2k.json \\
        --model fusion_k10=artifacts/model_fusion_k10_int8.tflite:artifacts/train_metrics_fusion_k10.json
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import serial
import tensorflow as tf

from .utils import pkg_root, write_json

NCS_VERSION = "v3.3.0"
BOARD = "nrf5340dk/nrf5340/cpuapp/ns"


def _toolchain(workspace: Path, *cmd: str, timeout: int) -> str:
    full = [
        "nrfutil", "sdk-manager", "toolchain", "launch",
        "--ncs-version", NCS_VERSION, "--chdir", str(workspace), "--", *cmd,
    ]
    proc = subprocess.run(full, capture_output=True, text=True, timeout=timeout)
    out = proc.stdout + proc.stderr
    if proc.returncode != 0:
        sys.stderr.write(out[-4000:])
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}")
    return out


def _lcg_inputs(details: list[dict]) -> list[np.ndarray]:
    """Mirror of the firmware fill: LCG bytes in input-tensor order."""
    state = 1234567
    arrays = []
    for d in details:
        n = int(np.prod(d["shape"]))
        buf = np.empty(n, dtype=np.int8)
        for j in range(n):
            state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
            buf[j] = np.uint8(state >> 24).astype(np.int8) >> 4
        arrays.append(buf.reshape(d["shape"]))
    return arrays


def _host_reference(model: Path) -> list[int]:
    # Reference kernels, not the default XNNPACK delegate.
    interp = tf.lite.Interpreter(
        model_path=str(model),
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    interp.allocate_tensors()
    details = interp.get_input_details()
    for d, arr in zip(details, _lcg_inputs(details)):
        interp.set_tensor(d["index"], arr)
    interp.invoke()
    out = interp.get_tensor(interp.get_output_details()[0]["index"])
    return [int(v) for v in out.reshape(-1)]


def _capture(port: str, serial_no: str, workspace: Path, timeout_s: float) -> list[str]:
    """Reset the board and collect UART lines until the benchmark finishes."""
    lines: list[str] = []
    with serial.Serial(port, 115200, timeout=0.2) as ser:
        ser.reset_input_buffer()
        # The nRF5340 occasionally fails to halt right after programming; retry.
        for attempt in range(4):
            try:
                _toolchain(workspace, "nrfutil", "device", "reset", "--serial-number",
                           serial_no, timeout=60)
                break
            except RuntimeError:
                if attempt == 3:
                    raise
                time.sleep(3)
        buf = b""
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            buf += ser.read(4096)
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                lines.append(line.decode("utf-8", "replace").strip())
            if any(l == "READY" or l == "B:dwt_unavailable" for l in lines):
                break
    return lines


def _parse(lines: list[str]) -> dict:
    res: dict = {"ops": []}
    for l in lines:
        if m := re.match(r"D:arena used=(\d+) total=(\d+)", l):
            res["arena_used"] = int(m.group(1))
        elif m := re.match(
            r"B:invoke cold=(\d+) min=(\d+) mean=(\d+) max=(\d+) runs=(\d+) wall_ms=(\d+)", l
        ):
            keys = ("cold", "min", "mean", "max", "runs", "wall_ms")
            res["invoke_cycles"] = dict(zip(keys, map(int, m.groups())))
        elif m := re.match(r"B:cpu_khz=(\d+)", l):
            res["cpu_khz"] = int(m.group(1))
        elif m := re.match(r"B:op (\d+) (\S+) (\d+)", l):
            res["ops"].append({"index": int(m.group(1)), "op": m.group(2),
                               "cycles": int(m.group(3))})
        elif l.startswith("B:out "):
            res["board_output"] = [int(v) for v in l.split()[1:]]
        elif l == "B:dwt_unavailable":
            res["error"] = "dwt_unavailable"
    return res


def _build_sizes(build_out: str) -> dict:
    # The sysbuild prints one region table per image (TF-M first, then the app);
    # the app image is the last one.
    sizes = {}
    for region in ("FLASH", "RAM"):
        matches = re.findall(rf"{region}:\s+(\d+) B\s+(\d+) KB", build_out)
        if matches:
            sizes[f"{region.lower()}_used"] = int(matches[-1][0])
    return sizes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--workspace", type=Path, required=True, help="west workspace root")
    ap.add_argument("--model", action="append", required=True,
                    help="LABEL=MODEL.tflite:TRAIN_METRICS.json (paths relative to host/)")
    ap.add_argument("--build-dir", type=Path, default=None,
                    help="default: <workspace>/build-bench")
    ap.add_argument("--port", default="/dev/ttyACM1")
    ap.add_argument("--serial-number", default="1050054598")
    ap.add_argument("--out-dir", type=Path, default=pkg_root() / "artifacts" / "board_bench")
    args = ap.parse_args()

    root = pkg_root()
    app_dir = root.parent / "app"
    build_dir = args.build_dir or args.workspace / "build-bench"

    for spec in args.model:
        label, paths = spec.split("=", 1)
        model_rel, metrics_rel = paths.split(":", 1)
        model, metrics = root / model_rel, root / metrics_rel
        print(f"== {label}: {model.name}", flush=True)

        subprocess.run(
            [sys.executable, "-m", "ninapro.export_model_data", "--model", str(model),
             "--metrics", str(metrics), "--out-dir", str(app_dir / "src")],
            check=True, cwd=root, capture_output=True,
        )
        build_out = _toolchain(
            args.workspace, "west", "build", "-b", BOARD, "-d", str(build_dir), str(app_dir),
            "--", f"-DEXTRA_CONF_FILE={app_dir / 'bench.conf'}",
            timeout=1800,
        )
        _toolchain(args.workspace, "west", "flash", "-d", str(build_dir), timeout=300)

        lines = _capture(args.port, args.serial_number, args.workspace, timeout_s=90)
        res = _parse(lines)
        res.update(_build_sizes(build_out))
        res["label"] = label
        res["model"] = str(model_rel)
        res["model_bytes"] = model.stat().st_size
        res["host_output"] = _host_reference(model)
        if "board_output" in res:
            diff = np.abs(np.array(res["board_output"]) - np.array(res["host_output"]))
            res["output_max_abs_diff"] = int(diff.max())
            res["output_argmax_match"] = bool(
                int(np.argmax(res["board_output"])) == int(np.argmax(res["host_output"]))
            )
        res["raw_lines"] = lines
        write_json(args.out_dir / f"{label}.json", res)
        print(f"   arena={res.get('arena_used')} cycles={res.get('invoke_cycles')} "
              f"flash={res.get('flash_used')} ram={res.get('ram_used')} "
              f"out_diff={res.get('output_max_abs_diff')}", flush=True)


if __name__ == "__main__":
    main()
