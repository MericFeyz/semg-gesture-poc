"""Build, flash, and profile Hudgins TD feature extraction (RMS, WL, ZC, SSC)
on the nRF5340-DK, and compare exact outputs against host ninapro.classical.

Usage:
    python -m ninapro.td_bench --workspace /home/mfeyz/Work/semg-workspace \
        --data-root /home/mfeyz/Work/semg-workspace/semg-gesture-poc/host/data
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import serial

from .board_bench import BOARD, NCS_VERSION, _capture, _toolchain
from .classical import FEATURES, THRESHOLD, td_features
from .data import build_dataset
from .utils import pkg_root, write_json


def _fmt_f32_array(name: str, arr: np.ndarray) -> str:
    flat = np.asarray(arr, dtype=np.float32).ravel()
    chunks = []
    for i in range(0, len(flat), 8):
        row = ", ".join(f"{float(v):.8e}f" for v in flat[i : i + 8])
        chunks.append(f"\t{row},")
    return f"static const float {name}[{len(flat)}] = {{\n" + "\n".join(chunks) + "\n};\n"


def _fmt_i8_array(name: str, arr: np.ndarray) -> str:
    flat = np.asarray(arr, dtype=np.int8).ravel()
    chunks = []
    for i in range(0, len(flat), 16):
        row = ", ".join(str(int(v)) for v in flat[i : i + 16])
        chunks.append(f"\t{row},")
    return f"static const int8_t {name}[{len(flat)}] = {{\n" + "\n".join(chunks) + "\n};\n"


def _quantize(x: np.ndarray, scale: float, zp: int) -> np.ndarray:
    return np.clip(np.round(x / scale) + zp, -128, 127).astype(np.int8)


def _dequantize(q: np.ndarray, scale: float, zp: int) -> np.ndarray:
    return (q.astype(np.float32) - float(zp)) * np.float32(scale)


def _elf_symbol_sizes(workspace: Path, elf: Path) -> dict[str, int]:
    out = _toolchain(workspace, "arm-zephyr-eabi-nm", "-S", "--size-sort", "-C",
                     str(elf), timeout=60)
    sizes: dict[str, int] = {}
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) < 4:
            continue
        _, size_hex, _, sym = parts
        for target in ("td_extract_f32", "td_extract_i8", "run_td_bench"):
            if sym.startswith(target + "("):
                sizes[target] = int(size_hex, 16)
    return sizes


def _elf_stack_frames(workspace: Path, elf: Path) -> dict[str, int]:
    """Read function prologue stack allocation (sub sp, #imm) from disassembly."""
    out = _toolchain(workspace, "arm-zephyr-eabi-objdump", "-d", "-C", str(elf), timeout=60)
    frames: dict[str, int] = {}
    cur: str | None = None
    lines_in_fn = 0
    for line in out.splitlines():
        if "<td_extract_f32(" in line:
            cur, lines_in_fn = "td_extract_f32", 0
            frames[cur] = 0
            continue
        if "<td_extract_i8(" in line:
            cur, lines_in_fn = "td_extract_i8", 0
            frames[cur] = 0
            continue
        if cur is not None:
            lines_in_fn += 1
            if lines_in_fn > 15 or (line and not line.startswith(" ") and line.endswith(":")):
                cur = None
                continue
            # push {r4..} / vpush {d8..} / sub sp, #N
            if m := re.search(r"\bsub(?:\.w)?\s+sp,\s*(?:sp,\s*)?#(\d+)", line):
                frames[cur] += int(m.group(1))
            elif m := re.search(r"\bpush(?:\.w)?\s+\{([^}]+)\}", line):
                regs = [r.strip() for r in m.group(1).split(",")]
                frames[cur] += 4 * len(regs)
            elif m := re.search(r"\bvpush\s+\{([^}]+)\}", line):
                # e.g. d8-d15 -> 8 * 8 bytes
                inner = m.group(1).strip()
                if "-" in inner:
                    a, b = inner.split("-")
                    cnt = int(re.sub(r"\D", "", b)) - int(re.sub(r"\D", "", a)) + 1
                    frames[cur] += (8 if a.startswith("d") else 4) * cnt
                else:
                    cnt = len(inner.split(","))
                    frames[cur] += (8 if inner.startswith("d") else 4) * cnt
    return frames


def _parse_td_lines(lines: list[str]) -> tuple[int, list[dict], dict[str, np.ndarray]]:
    cpu_khz = 0
    timings: list[dict] = []
    vals: dict[str, list[float]] = {}
    for l in lines:
        if m := re.match(r"B:cpu_khz=(\d+)", l):
            cpu_khz = int(m.group(1))
        elif m := re.match(
            r"B:td (\S+) (\S+) T=(\d+) C=(\d+) cold=(\d+) min=(\d+) mean=(\d+) max=(\d+) runs=(\d+)",
            l,
        ):
            name, dtype, T, C, cold, mn, mean, mx, runs = m.groups()
            timings.append({
                "name": name,
                "dtype": dtype,
                "T": int(T),
                "C": int(C),
                "cold": int(cold),
                "min": int(mn),
                "mean": int(mean),
                "max": int(mx),
                "runs": int(runs),
            })
        elif l.startswith("B:td_val "):
            parts = l.split()
            tag = parts[1]
            arr = vals.setdefault(tag, [])
            for h in parts[2:]:
                arr.append(struct.unpack(">f", bytes.fromhex(h))[0])
    return cpu_khz, timings, {k: np.array(v, dtype=np.float32) for k, v in vals.items()}


def _compare(name: str, mcu: np.ndarray, ref: np.ndarray, C: int) -> dict:
    diff = np.abs(mcu - ref)
    per_feat = {}
    for i, fname in enumerate(FEATURES):
        sl = slice(i * C, (i + 1) * C)
        d = diff[sl]
        r = np.abs(ref[sl])
        rel = d / np.maximum(r, 1e-6)
        per_feat[fname] = {
            "max_abs": float(d.max()),
            "mean_abs": float(d.mean()),
            "max_rel": float(rel.max()),
        }
    return {
        "max_abs_all": float(diff.max()),
        "mean_abs_all": float(diff.mean()),
        "per_feature": per_feat,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=pkg_root() / "data")
    ap.add_argument("--subject", type=int, default=1)
    ap.add_argument("--build-dir", type=Path, default=None)
    ap.add_argument("--port", default="/dev/ttyACM1")
    ap.add_argument("--serial-number", default="1050054598")
    ap.add_argument("--out", type=Path,
                    default=pkg_root() / "artifacts" / "board_bench" / "td_features_bench.json")
    args = ap.parse_args()

    root = pkg_root()
    app_dir = root.parent / "app"
    build_dir = args.build_dir or args.workspace / "build-bench"

    # Load real quantization params from the fusion k=10 model.
    io_meta = json.loads((root / "artifacts" / "model_io_fusion_k10.json").read_text())
    emg_scale = float(io_meta["semg"]["scale"])
    emg_zp = int(io_meta["semg"]["zero_point"])
    imu_scale = float(io_meta["imu"]["scale"])
    imu_zp = int(io_meta["imu"]["zero_point"])

    # Load real active-movement test window at 2 kHz, 1 kHz, 500 Hz (same test index!).
    ds2k = build_dataset(data_root=args.data_root, subject=args.subject, include_imu=True,
                         imu_decimation=10, emg_decimation=1)
    ds1k = build_dataset(data_root=args.data_root, subject=args.subject, include_imu=True,
                         imu_decimation=10, emg_decimation=2)
    ds500 = build_dataset(data_root=args.data_root, subject=args.subject, include_imu=True,
                          imu_decimation=10, emg_decimation=4)

    # Pick an active (non-rest) test window so RMS/WL/ZC/SSC are realistic.
    active_idx = int(np.where(ds2k.y_test != 0)[0][10])
    emg_2k = ds2k.x_test[active_idx]       # [400, 12]
    emg_1k = ds1k.x_test[active_idx]       # [200, 12]
    emg_500 = ds500.x_test[active_idx]     # [100, 12]
    imu_200 = ds2k.x_imu_test[active_idx]  # [40, 3]
    print(f"Selected test window idx={active_idx} class={ds2k.class_names[ds2k.y_test[active_idx]]}")

    q_emg_2k = _quantize(emg_2k, emg_scale, emg_zp)
    q_emg_1k = _quantize(emg_1k, emg_scale, emg_zp)
    q_emg_500 = _quantize(emg_500, emg_scale, emg_zp)
    q_imu_200 = _quantize(imu_200, imu_scale, imu_zp)

    # Generate app/src/td_bench_data.h
    header = [
        "#ifndef TD_BENCH_DATA_H_",
        "#define TD_BENCH_DATA_H_",
        "#include <stdint.h>",
        f"#define TD_THRESHOLD {THRESHOLD:.8e}f",
        f"#define TD_EMG_SCALE {emg_scale:.8e}f",
        f"#define TD_EMG_ZP {emg_zp}",
        f"#define TD_IMU_SCALE {imu_scale:.8e}f",
        f"#define TD_IMU_ZP {imu_zp}",
        _fmt_f32_array("td_emg_2k_f32", emg_2k),
        _fmt_i8_array("td_emg_2k_i8", q_emg_2k),
        _fmt_f32_array("td_emg_1k_f32", emg_1k),
        _fmt_i8_array("td_emg_1k_i8", q_emg_1k),
        _fmt_f32_array("td_emg_500_f32", emg_500),
        _fmt_i8_array("td_emg_500_i8", q_emg_500),
        _fmt_f32_array("td_imu_200_f32", imu_200),
        _fmt_i8_array("td_imu_200_i8", q_imu_200),
        "#endif /* TD_BENCH_DATA_H_ */",
    ]
    (app_dir / "src" / "td_bench_data.h").write_text("\n".join(header) + "\n")

    print("Building firmware with td_bench.conf...", flush=True)
    _toolchain(
        args.workspace, "west", "build", "-b", BOARD, "-d", str(build_dir), str(app_dir),
        "--", f"-DEXTRA_CONF_FILE={app_dir / 'td_bench.conf'}",
        timeout=1800,
    )
    elf = build_dir / "app" / "zephyr" / "zephyr.elf"
    sym_sizes = _elf_symbol_sizes(args.workspace, elf)
    stack_frames = _elf_stack_frames(args.workspace, elf)

    print("Flashing nRF5340-DK...", flush=True)
    _toolchain(args.workspace, "west", "flash", "-d", str(build_dir), timeout=300)

    print("Capturing UART benchmark output...", flush=True)
    lines = _capture(args.port, args.serial_number, args.workspace, timeout_s=60)
    cpu_khz, timings, mcu_vals = _parse_td_lines(lines)
    if not timings:
        raise RuntimeError(f"No B:td lines captured! Raw lines:\n" + "\n".join(lines))

    # Host references (exact float32 AND dequantized int8 via classical.td_features)
    host_cases = {
        "emg_2k": (emg_2k, q_emg_2k, emg_scale, emg_zp, 12),
        "emg_1k": (emg_1k, q_emg_1k, emg_scale, emg_zp, 12),
        "emg_500": (emg_500, q_emg_500, emg_scale, emg_zp, 12),
        "imu_200": (imu_200, q_imu_200, imu_scale, imu_zp, 3),
    }

    comparisons = {}
    for name, (xf, q, sc, zp, C) in host_cases.items():
        ref_f32 = td_features(xf[None, ...])[0]
        ref_deq = td_features(_dequantize(q, sc, zp)[None, ...])[0]
        comparisons[name] = {
            "mcu_f32_vs_host_f32": _compare(name, mcu_vals[f"{name}_f32"], ref_f32, C),
            "mcu_i8_vs_host_deq_i8": _compare(name, mcu_vals[f"{name}_i8"], ref_deq, C),
            "mcu_i8_vs_host_f32": _compare(name, mcu_vals[f"{name}_i8"], ref_f32, C),
        }

    # Add ms and cycles/sample to timings
    for t in timings:
        t["mean_ms"] = float(t["mean"] / (cpu_khz if cpu_khz else 64000))
        t["cycles_per_sample"] = float(t["mean"] / (t["T"] * t["C"]))

    # Print summary table
    print(f"\n=== nRF5340-DK Hudgins TD Feature Extraction (CPU = {cpu_khz/1000:.2f} MHz) ===")
    print(f"{'case':<12} {'dtype':<5} {'shape':<9} {'mean cyc':>10} {'mean ms':>9} {'cyc/samp':>9} {'cold cyc':>10}")
    for t in timings:
        shape = f"{t['T']}x{t['C']}"
        print(
            f"{t['name']:<12} {t['dtype']:<5} {shape:<9} "
            f"{t['mean']:>10d} {t['mean_ms']:>8.3f}ms {t['cycles_per_sample']:>9.1f} {t['cold']:>10d}"
        )

    print("\n=== Code Flash & Stack Frame (from zephyr.elf) ===")
    for k in ("td_extract_f32", "td_extract_i8"):
        print(f"  {k:<16} code={sym_sizes.get(k, -1)} B, stack_frame={stack_frames.get(k, -1)} B")

    print("\n=== Host vs MCU Parity (max abs error across channels) ===")
    for name, cmp in comparisons.items():
        pf_f = cmp["mcu_f32_vs_host_f32"]["per_feature"]
        pf_d = cmp["mcu_i8_vs_host_deq_i8"]["per_feature"]
        pf_q = cmp["mcu_i8_vs_host_f32"]["per_feature"]
        print(f"  {name}:")
        print(
            "    MCU f32 vs Host f32   : "
            + ", ".join(f"{f}={pf_f[f]['max_abs']:.2e}" for f in FEATURES)
        )
        print(
            "    MCU i8  vs Host deq-i8: "
            + ", ".join(f"{f}={pf_d[f]['max_abs']:.2e}" for f in FEATURES)
        )
        print(
            "    MCU i8  vs Host f32   : "
            + ", ".join(f"{f}={pf_q[f]['max_abs']:.3g} (rel {pf_q[f]['max_rel']*100:.1f}%)" for f in FEATURES)
        )

    report = {
        "cpu_khz": cpu_khz,
        "window_idx": active_idx,
        "window_class": ds2k.class_names[ds2k.y_test[active_idx]],
        "emg_quant": {"scale": emg_scale, "zp": emg_zp},
        "imu_quant": {"scale": imu_scale, "zp": imu_zp},
        "symbol_code_bytes": sym_sizes,
        "stack_frame_bytes": stack_frames,
        "timings": timings,
        "comparisons": comparisons,
        "raw_lines": lines,
    }
    write_json(args.out, report)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
