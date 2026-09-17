# NinaPro DB2 Dataset

The NinaPro DB2 dataset is **not redistributable** — you must download it
yourself with a registered account.

## Steps

1. Go to https://ninapro.hevs.ch/instructions/DB2.html
2. Download the subject-1 exercise-1 recording: `DB2_s1.zip` (or the
   individual `S1_E1_A1.mat` file).
3. Place the file so the layout below holds:

```text
host/data/
  DB2_s1/
    S1_E1_A1.mat        # subject 1, exercise 1 (17 movements + rest, 12 EMG channels @ 2 kHz)
```

4. Verify: `python -m ninapro.loader`-based pipelines will fail with a clear
   error if the file is missing; `eval_tflite` on the committed
   `artifacts/model_int8.tflite` should reproduce **82.3%** on the test split.
