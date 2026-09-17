# sEMG Gesture Classifier (nRF5340 DK)

## Overview

This Zephyr application receives raw 12-channel sEMG windows over UART, applies
the per-channel z-score normalization fitted during training, runs a
TensorFlow Lite Micro (LiteRT Micro) CNN+FCN classifier, and replies with the
predicted gesture class.

The model is trained on NinaPro DB2 (subject 1, exercise 1) by the
`ninapro_semg_poc` host pipeline and embedded as `src/model_data.cpp`.

The embedded model is the **int8-quantized** variant (62 KB, accuracy parity
with float32) and inference runs integer-only via the CMSIS-NN optimized
kernels; the firmware transparently supports float32 models as well.

## UART protocol

Host -> board (all little-endian):

* `magic`: 4 bytes `"SEMG"`
* `data`: `400 * 12` float32 values, time-major (one raw window)

Board -> host:

* `<index> <name>\n`, e.g. `3 Movement_3\n` or `0 Rest\n`
* `READY\n` printed **once** on boot — attach your serial monitor *before*
  resetting the board, or you will miss it.

Default baud rate is 115200 (`uart0`).

Debug builds (`SEMG_DEBUG 1` in `src/main.cpp`) append a `DBG:...` diagnostic
line after every protocol line; readers must skip lines starting with `DBG:`
or `D:`. Set `SEMG_DEBUG 0` and rebuild for a protocol-clean image.

## Building

This app expects the `tflite-micro` Zephyr module. This repository's
[west.yml](../west.yml) declares it as a pinned project, so a workspace
bootstrapped from this repo already has it — no manual edits to the NCS
checkout are needed (see the repo root README for the one-time
`west init` / `west update` bootstrap).

From inside the west workspace (repository checked out as
`semg-gesture-poc/`):

```console
west build -b nrf5340dk/nrf5340/cpuapp/ns -d build-firmware semg-gesture-poc/app
west flash -d build-firmware
```

`west flash` re-runs the build automatically before flashing.

### Memory (int8 model + CMSIS-NN kernels)

* FLASH: ~174 KB of 720 KB
* RAM: ~148 KB of 256 KB (includes a 128 KB static tensor arena)

## Regenerating the model

From the `host/` directory:

```console
.venv/bin/python -m ninapro.quantize_int8
.venv/bin/python -m ninapro.eval_tflite \
    --model artifacts/model_int8.tflite --out artifacts/metrics_model_int8.json
.venv/bin/python -m ninapro.export_model_data \
    --model artifacts/model_int8.tflite --out-dir ../app/src
```

The float32 variant is produced by training (`ninapro.train` →
`artifacts/model_float.tflite`) and can be exported the same way by passing
`--model artifacts/model_float.tflite`.

## Host streaming script

From `host/` (adjust `--port`; on this DK the app VCOM enumerated as
`/dev/ttyACM1`):

```console
.venv/bin/python -m ninapro.stream_to_board --port /dev/ttyACM1 --baud 115200 \
    --split test
```

## Host-side verification without hardware

The firmware can also be built and run on the host via the Zephyr
`native_sim` board, which connects `uart0` to stdin/stdout. This exercises
the real TFLM inference path (arena, op resolver, normalization, input layout)
without a board — it validates *logic*, not hardware timing:

```console
west build -b native_sim/native/64 -d build-native semg-gesture-poc/app
```

Then run the harness from `host/`:

```console
.venv/bin/python -m ninapro.test_native_firmware \
    --exe ../build-native/app/zephyr/zephyr.exe --num-windows 100
```

An end-to-end check on 100 windows matched the host-side TFLite accuracy (~87%).
