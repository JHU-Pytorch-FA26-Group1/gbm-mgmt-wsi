#!/usr/bin/env bash
# Separate Run:AI allocation; never starts another GPU process in the attention workspace.
set -euo pipefail
BASE=/workspace/persist/crivas4-microscopy
CODE="$(cd "$(dirname "$0")/../.." && pwd)"
EXP="$BASE/experiments/alternative-models"
BACKBONE=convnext_v2_t
if [ "$#" -ge 2 ]; then BACKBONE="$2"; fi
case "$BACKBONE" in convnext_v2_t|swin_v2_t) ;; *) echo "Unsupported backbone"; exit 2;; esac
TAG="$(printf '%s' "$BACKBONE" | tr '_' '-')"
OUT="$EXP/he-patch-$TAG-v1"
PY="$BASE/alternative-models-training-env/bin/python"
export PATH="$BASE/bin:/root/.runai/bin:$PATH"
export RUNAI_CLI_CONFIG_PATH="$BASE/runai-config"
export HF_TOKEN_PATH="$BASE/huggingface-auth/token"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export LD_PRELOAD=""
export LD_LIBRARY_PATH="$BASE/alternative-models-training-env/lib/python3.12/site-packages/torch/lib"
export PYTHONPATH="$CODE"
unset PYTHONHOME
MODE=""
if [ "$#" -ge 1 ]; then MODE="$1"; fi

invoke() {
  "$PY" -u -m alternative_models.patch_level.cli "$@" \
    --package "$BASE/packages/AB_qc-v5" \
    --roi-scores "$EXP/direct-wsi-roi-v1" --backbone "$BACKBONE"
}

case "$MODE" in
  preflight)
    invoke preflight --out "$OUT/preflight"
    ;;
  submit)
    test -x "$PY"
    mkdir -p "$OUT/runai"
    exec 8>"$OUT/.submit.lock"
    flock -n 8 || { echo "Another patch submission is in progress"; exit 1; }
    # Only CPU metadata work before allocating a new GPU.
    invoke preflight --out "$OUT/preflight"
    git -C "$CODE" diff --exit-code HEAD
    JOB="mgmt-he-patch-$TAG-native1"
    RECORD="$OUT/runai/$(date -u +%Y%m%d-%H%M%S)"
    mkdir -p "$RECORD"
    runai cluster set runai-cluster1
    runai training standard list --project runai-users > "$RECORD/workloads-before.txt"
    # Fixed workload name makes duplicate active/queued submissions fail at the scheduler.
    printf '%s\n' "$JOB" > "$RECORD/job-name.txt"
    git -C "$CODE" rev-parse HEAD > "$RECORD/code-commit.txt"
    runai version > "$RECORD/cli-version.txt"
    runai training standard submit "$JOB" --project runai-users \
      --image nvcr.io/nvidia/pytorch:25.06-py3 \
      --gpu-devices-request 1 --gpu-request-type portion --gpu-portion-request 0.25 \
      --cpu-core-request 4 --cpu-memory-request 16G \
      --existing-pvc 'claimname=persistant-datasource-runai-cluster1-f06e9,path=/workspace/persist' \
      --environment-variable "PATCH_RECORD=$RECORD" \
      --auto-deletion-time-after-completion 10m --backoff-limit 0 --restart-policy Never \
      --command -- timeout --kill-after=2m 94h bash "$CODE/alternative_models/patch_level/job.sh" worker "$BACKBONE" \
      2>&1 | tee "$RECORD/submission.txt"
    printf '\nSubmitted %s\nPersistent log: %s/runtime.log\n' "$JOB" "$RECORD"
    ;;
  worker)
    test -n "$PATCH_RECORD"
    exec > >(tee -a "$PATCH_RECORD/runtime.log") 2>&1
    exec 8>"$OUT/.worker.lock"
    flock -n 8 || { echo "Another patch worker is active"; exit 1; }
    # The shared venv contains Python wheels, but fresh pods need their OS libraries.
    timeout --kill-after=30s 10m bash "$CODE/alternative_models/patch_level/bootstrap_native.sh" "$PY" "$PATCH_RECORD"
    # Same declared batch size as CV, actual pretrained weights and real pixels;
    # smoke patient/tile limits and two epochs make it invalid for scientific results.
    timeout --kill-after=30s 30m bash "$CODE/alternative_models/patch_level/job.sh" smoke "$BACKBONE"
    invoke cv --out "$OUT/cv" --folds 0 1 2 3 4
    ;;
  smoke)
    invoke smoke --out "$OUT/smoke" --folds 0 --batch-size 32 --workers 2
    ;;
  status)
    if [ -d "$OUT/runai" ]; then
      find "$OUT/runai" -maxdepth 2 -name runtime.log -print -exec tail -n 8 {} \;
    fi
    find "$OUT" -maxdepth 3 -name complete.json -o -name summary.json
    ;;
  *)
    echo "Usage: bash alternative_models/patch_level/job.sh preflight|submit|status [convnext_v2_t|swin_v2_t]"
    echo "smoke/worker are called by the separate Run:AI job, not in the active attention workspace."
    exit 2
    ;;
esac
