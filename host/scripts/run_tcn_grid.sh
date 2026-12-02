#!/usr/bin/env bash
# Train/quantize/eval one TCN configuration: run_tcn_grid.sh SUBJECT MOD(semg|fusion) KS SEED
set -euo pipefail
PY=/home/mfeyz/Work/semg-workspace/semg-gesture-poc/host/.venv/bin/python
DATA=/home/mfeyz/Work/semg-workspace/semg-gesture-poc/host/data
SUBJ=$1; MOD=$2; KS=$3; SEED=$4
OUT=artifacts/model_agnostic/tcn/subj${SUBJ}/${MOD}_s${KS}/seed${SEED}
mkdir -p "$OUT"
C=(--data-root "$DATA" --subject "$SUBJ" --emg-decimation "$KS")
if [ "$MOD" = fusion ]; then C+=(--fusion --imu-decimation 10 --imu-electrodes 0); STEM=fusion_k10; else STEM=semg; fi
[ "$KS" -gt 1 ] && STEM=${STEM}_s${KS}
export TF_CPP_MIN_LOG_LEVEL=2 OMP_NUM_THREADS=3 TF_NUM_INTRAOP_THREADS=3 TF_NUM_INTEROP_THREADS=1
$PY -m ninapro.train "${C[@]}" --arch tcn --seed "$SEED" --artifacts-dir "$OUT" > "$OUT/train.log" 2>&1
$PY -m ninapro.quantize_int8 "${C[@]}" --artifacts-dir "$OUT" > "$OUT/quant.log" 2>&1
$PY -m ninapro.eval_tflite "${C[@]}" --model "$OUT/model_${STEM}_int8.tflite" > "$OUT/eval.log" 2>&1
$PY -m ninapro.eval_tflite "${C[@]}" --model "$OUT/model_${STEM}_int8.tflite" --split val > "$OUT/eval_val.log" 2>&1
echo "$OUT $(grep Accuracy "$OUT/eval.log")"
