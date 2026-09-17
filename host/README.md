# NinaPro DB2 sEMG Gesture Classification (PoC)

Self-contained proof-of-concept that trains a small CNN+FCN on NinaPro DB2
single-subject sEMG data and exports a float32 TFLite model for deployment to an
nRF5340DK via TensorFlow Lite Micro (LiteRT Micro).

## Layout

```
host/
├── data/DB2_s1/S1_E1_A1.mat   # subject 1, exercise 1 (17 movements + rest)
├── ninapro/                   # self-contained Python package
│   ├── loader.py              # NinaPro DB2 .mat loader
│   ├── windowing.py           # sliding windows + per-channel z-score standardization
│   ├── data.py                # window -> train/val/test split (by repetition)
│   ├── model.py               # 1D CNN + FCN
│   ├── train.py               # training loop + float TFLite export
│   ├── eval_tflite.py         # TFLite evaluation on held-out test set
│   ├── export_model_data.py   # export model + normalization as C++ for firmware
│   ├── stream_to_board.py     # stream raw windows to the nRF board over UART
│   ├── test_native_firmware.py # end-to-end firmware check via Zephyr native_sim
│   ├── tflite.py              # TFLite conversion/IO helpers
│   └── utils.py
├── artifacts/                 # outputs (gitignored)
├── requirements.txt
└── .venv/                     # complete virtualenv
```

## Data

- NinaPro DB2, subject 1, exercise 1 (`S1_E1_A1.mat`).
- 12 EMG channels @ 2 kHz.
- Windows of 400 samples (200 ms) with 50% overlap (stride 200).
- Per-channel z-score standardization using train-fitted statistics (12 means + 12 stds, exported alongside the model and reproducible on the MCU).
- Rest (`restimulus == 0`) is kept as a class -> 18 classes total.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Train + export

```bash
.venv/bin/python -m ninapro.train
```

Outputs to `artifacts/`: `saved_model/`, `model_float.tflite`, `train_metrics.json`.

## Evaluate TFLite

```bash
.venv/bin/python -m ninapro.eval_tflite --model artifacts/model_float.tflite
```

Writes `artifacts/metrics_model_float.json` (accuracy + confusion matrix).

## Split

Repetition-aware split to avoid leakage: repetitions 1-4 train, 5 validation,
6 test. Rest windows (repetition 0) are split temporally 70/15/15.

## Results (subject 1, exercise 1)

- 18 classes (rest + 17 movements).
- Held-out test (repetition 6): ~83% overall accuracy, ~72% gesture-only.
- Float32 TFLite: 188 KB, 46,386 params.

## Export for firmware

Generates `model_data.h`/`model_data.cpp` (model bytes + normalization constants
+ class names) for embedding in the nRF firmware:

```bash
.venv/bin/python -m ninapro.export_model_data --out-dir <firmware>/src
```

## Stream to board (after flashing)

Requires the board flashed with the firmware built from `app/`:

```bash
.venv/bin/python -m ninapro.stream_to_board --port /dev/ttyACM1 --baud 115200 --split test
```

Sends raw 400x12 windows framed with a `SEMG` codeword, referred to as magic in the code, and prints the board's
prediction vs. ground truth.

## Test firmware on host (no board, via Zephyr native_sim)

Build the firmware for `native_sim/native/64` (see `app/README.md`), then:

```bash
.venv/bin/python -m ninapro.test_native_firmware \
  --exe <build-native>/app/zephyr/zephyr.exe --num-windows 100
```

Runs the real LiteRT Micro inference path (arena, op resolver, normalization,
input layout) on the host and reports accuracy vs. ground truth.
