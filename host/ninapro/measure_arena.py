"""Measure TFLM peak tensor-arena usage for int8 TFLite models."""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
from pathlib import Path

from .utils import ensure_dir, pkg_root

TFLM_LIB_REL = Path(
    "gen/linux_x86_64_no_tf_lite_static_memory_gcc/lib/libtensorflow-microlite.a"
)


def workspace_root() -> Path:
    return pkg_root().parents[1]


def default_tflm_root() -> Path:
    return Path(os.environ.get("TFLM_ROOT", workspace_root() / "modules" / "lib" / "tflite-micro"))


def build_probe(
    *,
    probe: Path,
    source: Path,
    tflm_root: Path,
    tflm_lib: Path,
    rebuild: bool,
) -> None:
    if not tflm_lib.is_file():
        raise SystemExit(
            f"missing TFLM host library: {tflm_lib}\n"
            "build it with:\n"
            f"  cd {tflm_root}\n"
            "  PATH=<host>/.venv/bin:$PATH make -f "
            "tensorflow/lite/micro/tools/make/Makefile -j$(nproc) "
            "BUILD_TYPE=no_tf_lite_static_memory microlite"
        )

    if (
        not rebuild
        and probe.is_file()
        and probe.stat().st_mtime >= max(source.stat().st_mtime, tflm_lib.stat().st_mtime)
    ):
        return

    downloads = tflm_root / "tensorflow/lite/micro/tools/make/downloads"
    includes = [
        tflm_root,
        downloads,
        downloads / "gemmlowp",
        downloads / "flatbuffers/include",
        downloads / "kissfft",
        downloads / "ruy",
    ]
    ensure_dir(probe.parent)
    cmd = [
        "g++",
        "-std=c++17",
        "-fno-rtti",
        "-fno-exceptions",
        "-fno-threadsafe-statics",
        "-DTF_LITE_DISABLE_X86_NEON",
        "-DTF_LITE_USE_CTIME",
        "-DKERNELS_OPTIMIZED_FOR_SPEED",
        *[f"-I{path}" for path in includes],
        str(source),
        str(tflm_lib),
        "-lm",
        "-o",
        str(probe),
    ]
    subprocess.run(cmd, check=True)


def parse_model_arg(arg: str) -> tuple[str, Path]:
    if "=" in arg:
        label, path = arg.split("=", 1)
        return label, Path(path)
    path = Path(arg)
    return path.stem, path


def run_probe(probe: Path, models: list[Path]) -> list[dict[str, int | str]]:
    result = subprocess.run(
        [str(probe), *[str(path) for path in models]],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise SystemExit(result.stderr.strip() or f"probe failed with code {result.returncode}")

    rows: list[dict[str, int | str]] = []
    for line in result.stdout.splitlines():
        fields = line.split("\t")
        row: dict[str, int | str] = {}
        for key, value in zip(fields[0::2], fields[1::2]):
            row[key] = int(value) if value.isdigit() else value
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Measure TFLM peak tensor-arena usage")
    ap.add_argument("models", nargs="+", help="MODEL.tflite or LABEL=MODEL.tflite")
    ap.add_argument("--probe", type=Path, default=pkg_root() / "artifacts" / "arena_probe" / "arena_probe")
    ap.add_argument("--source", type=Path, default=pkg_root() / "arena_probe" / "main.cpp")
    ap.add_argument("--tflm-root", type=Path, default=default_tflm_root())
    ap.add_argument("--tflm-lib", type=Path, default=None)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="write comparison CSV")
    args = ap.parse_args()

    tflm_lib = args.tflm_lib or args.tflm_root / TFLM_LIB_REL
    build_probe(
        probe=args.probe,
        source=args.source,
        tflm_root=args.tflm_root,
        tflm_lib=tflm_lib,
        rebuild=args.rebuild,
    )

    labels: list[str] = []
    paths: list[Path] = []
    for arg in args.models:
        label, path = parse_model_arg(arg)
        labels.append(label)
        paths.append(path)

    rows = run_probe(args.probe, paths)
    for label, row in zip(labels, rows):
        row["label"] = label

    print(f"{'model':<28} {'int8 B':>8} {'input B':>8} {'arena B':>8} {'+16 B':>8}")
    for row in rows:
        print(
            f"{row['label']:<28} {row['model_bytes']:>8} {row['input_bytes']:>8} "
            f"{row['arena_used']:>8} {row['arena_used_plus_16']:>8}"
        )

    if args.out is not None:
        ensure_dir(args.out.parent)
        fieldnames = [
            "label",
            "model",
            "model_bytes",
            "input_bytes",
            "output_bytes",
            "inputs",
            "outputs",
            "arena_used",
            "arena_used_plus_16",
        ]
        with args.out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
