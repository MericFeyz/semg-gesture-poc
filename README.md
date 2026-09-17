# sEMG Gesture Classification PoC (nRF5340-DK)

Proof-of-concept: hand-gesture classification from surface EMG, running
entirely on an nRF5340-DK (Cortex-M33) with TensorFlow Lite Micro and the Arm
CMSIS-NN optimized int8 kernels. The host streams recorded NinaPro DB2 windows
over UART; the board normalizes, quantizes, runs the CNN, and replies with the
predicted gesture.

This repository is self-contained: a fresh clone plus a standard
`nrfutil`/`west` bootstrap is all a second person needs to replicate every
result (see [Replicating](#replicating) below).

## Results snapshot (nRF5340-DK, app core @ 128 MHz)

| Metric | Value |
|---|---|
| Held-out test accuracy (int8, 1511 windows) | 82.3% |
| Inference time (int8 + CMSIS-NN) | 142 ms (~7.5 cycles/MAC) |
| History (float32) | 11,510 ms soft-float → 7,943 ms hard-float reference kernels |
| Model size (int8 / float) | 62 KB / 192 KB |
| App FLASH / RAM | 174 KB / 148 KB of 256 KB |

## Layout

```
semg-gesture-poc/
├── west.yml              # west manifest: NCS v3.3.0 + pinned tflite-micro module
├── app/                  # Zephyr firmware (nRF5340DK, TF-M non-secure build)
│   ├── src/              #   UART protocol, z-score + int8 quantization, TFLM invoke
│   ├── prj.conf          #   FPU, CMSIS-NN kernels, fault visibility
├── host/                 # host-side ML pipeline (self-contained Python package)
│   ├── ninapro/          #   loader, windowing, train, quantize, export, eval, streaming
│   ├── artifacts/        #   trained models + metrics (committed; see below)
│   └── data/             #   dataset download instructions (data itself NOT in git)
└── README.md
```

## Replicating

### 1. Prerequisites

* nRF Connect SDK tooling: [`nrfutil`](https://www.nordicsemi.com/Products/Development-tools/nRF-Util) with the `device` and `sdk-manager` extensions
* Python ≥ 3.12 for the host pipeline
* nRF5340-DK (or the `native_sim` board target for host-only verification)

### 2. Firmware

```bash
# Activate the NCS v3.3.0 toolchain (sets PATH/west env in this shell)
nrfutil sdk-manager toolchain launch --ncs-version v3.3.0 --shell

# Create a west workspace from this repository (clones NCS + tflite-micro)
west init -m <clone-url-of-this-repo> --mr main semg-workspace
cd semg-workspace
west update                       # multi-GB; fetches sdk-nrf, zephyr, tflite-micro, ...

# Build & flash
west build -b nrf5340dk/nrf5340/cpuapp/ns -d build-firmware semg-gesture-poc/app
west flash -d build-firmware
```

The first build compiles TF-M (secure side); if you later toggle
FPU-related Kconfig options, delete `build-firmware/<app>/tfm/`, a stale
TF-M CMake cache silently keeps the old FP decisions.

### 3. Dataset (not redistributable)

NinaPro DB2 is needed to be downloaded manually and placed
`S1_E1_A1.mat` (subject 1, exercise 1) under `host/data/DB2_s1/`.
Instructions: [host/data/README.md](host/data/README.md).

### 4. Host pipeline

```bash
cd semg-gesture-poc/host
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# Evaluate the committed int8 model on the held-out test split (expects ~82.3%)
.venv/bin/python -m ninapro.eval_tflite --model artifacts/model_int8.tflite

# Stream windows to the board and measure on-device accuracy
.venv/bin/python -m ninapro.stream_to_board --port /dev/ttyACM1 --baud 115200 \
    --split test
```

`--split test` streams exactly the held-out windows (repetition 6 + temporal
rest slice) used by `eval_tflite`, so host and on-device numbers are directly
comparable. The first 30 test windows are 23× Rest + 7× Movement_1 — a
rest-heavy, confusion-prone slice; judge accuracy only on the full split.

### 5. Host-only verification (no board)

```bash
west build -b native_sim/native/64 -d build-native semg-gesture-poc/app
semg-gesture-poc/host/.venv/bin/python -m ninapro.test_native_firmware \
    --exe build-native/app/zephyr/zephyr.exe --num-windows 100
```

### 6. Re-training from scratch (optional)

The committed `artifacts/` make evaluation instant; retraining reproduces the
pipeline end-to-end (note: results may vary slightly with TF/GPU nondeterminism):

```bash
.venv/bin/python -m ninapro.train          # → artifacts/model_float.tflite
.venv/bin/python -m ninapro.quantize_int8  # → artifacts/model_int8.tflite
.venv/bin/python -m ninapro.eval_tflite --model artifacts/model_int8.tflite
.venv/bin/python -m ninapro.export_model_data \
    --model artifacts/model_int8.tflite --out-dir ../app/src
```

## UART protocol

Host → board: `"SEMG"` codeword + 400×12 float32 window (little-endian, time-major).
Board → host: `"<index> <name>\n"`, e.g. `3 Movement_3`. `READY` is printed
once on boot — attach the serial monitor *before* resetting the board.
Debug builds append `D:`/`DBG:` diagnostic lines; the harnesses skip them.
