#!/usr/bin/env bash
# Separate future reproductions only. Never migrates the current 1614c6fa run.
set -euo pipefail
MODE=${1:-help}
BACKBONE=${2:-convnext_v2_t}
case "$BACKBONE" in convnext_v2_t|swin_v2_t) ;; *) echo 'Unsupported backbone' >&2; exit 2;; esac
BASE=/workspace/persist/crivas4-microscopy
CODE=$(cd "$(dirname "$0")/../../.." && pwd)
TAG=${BACKBONE//_/-}
ROOT="$BASE/experiments/alternative-models/he-patch-$TAG-catalog-v1"
PY="$BASE/alternative-models-training-env/bin/python"
export PATH="$BASE/bin:/root/.runai/bin:$PATH"
export RUNAI_CLI_CONFIG_PATH="$BASE/runai-config" HF_TOKEN_PATH="$BASE/huggingface-auth/token"
export LD_PRELOAD='' LD_LIBRARY_PATH="$BASE/alternative-models-training-env/lib/python3.12/site-packages/torch/lib"
export PYTHONPATH="$CODE" PYTHONFAULTHANDLER=1 TORCH_SHOW_CPP_STACKTRACES=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONHOME
invoke() {
 "$PY" -u -m alternative_models.patch_level.cli "$@" \
  --package "$BASE/packages/AB_qc-v5" \
  --roi-scores "$BASE/experiments/alternative-models/direct-wsi-roi-v1" \
  --backbone "$BACKBONE" --batch-size 32 --workers 0
}
case "$MODE" in
 help|--help|-h)
  echo 'Usage: bash alternative_models/jobs/patch/run_job.sh preflight|submit|status [convnext_v2_t|swin_v2_t]'
  echo 'New, separate catalog-v1 outputs; workers=0, GPU default=0.5 (PATCH_GPU_PORTION=0.25|0.5|1).'
  ;;
 preflight) invoke preflight --out "$ROOT/preflight" ;;
 status)
  if [[ -d "$ROOT/runai" ]]; then
   find "$ROOT/runai" -maxdepth 2 -name runtime.log -print -exec tail -n 8 {} \;
  fi
  if [[ -d "$ROOT/cv" ]]; then find "$ROOT/cv" -maxdepth 3 -name complete.json -o -name summary.json; fi
  ;;
 submit)
  GPU=${PATCH_GPU_PORTION:-0.5}
  case "$GPU" in 0.25|0.5|1|1.0) ;; *) echo 'PATCH_GPU_PORTION must be 0.25, 0.5 or 1' >&2; exit 2;; esac
  [[ "$CODE" == "$BASE/"* ]] || { echo 'Use a persistent checkout under the project base.' >&2; exit 1; }
  [[ -z "$(git -C "$CODE" status --porcelain)" ]] || { echo 'Source checkout must be clean.' >&2; exit 1; }
  mkdir -p "$ROOT/runai"
  exec 8>"$ROOT/.submit.lock"
  flock -n 8 || { echo 'Submission already in progress'; exit 1; }
  exec 7>"$ROOT/.worker.lock"
  flock -n 7 || { echo 'Existing patch worker is active'; exit 1; }
  invoke preflight --out "$ROOT/preflight"
  JOB="mgmt-he-patch-$TAG-catalog-v1"
  RECORD="$ROOT/runai/$(date -u +%Y%m%d-%H%M%S-%N)"
  mkdir "$RECORD"
  cp "${BASH_SOURCE[0]}" "$RECORD/worker.sh"
  chmod 500 "$RECORD/worker.sh"
  git -C "$CODE" rev-parse HEAD > "$RECORD/code-commit.txt"
  printf '%s\n' "$JOB" > "$RECORD/job-name.txt"
  printf '%s\n' "$GPU" > "$RECORD/gpu-request.txt"
  sha256sum "$RECORD/worker.sh" > "$RECORD/worker-script.sha256"
  runai cluster set runai-cluster1
  runai training standard list --project runai-users > "$RECORD/workloads-before.txt"
  if awk -v name="$JOB" '$1==name {found=1} END {exit !found}' "$RECORD/workloads-before.txt"; then
   echo 'Workload name already exists; inspect it instead of submitting a duplicate.' >&2; exit 1
  fi
  runai version > "$RECORD/cli-version.txt"
  flock -u 7
  exec 7>&-
  runai training standard submit "$JOB" --project runai-users \
   --image nvcr.io/nvidia/pytorch:25.06-py3 \
   --gpu-devices-request 1 --gpu-request-type portion --gpu-portion-request "$GPU" \
   --cpu-core-request 4 --cpu-memory-request 16G \
   --existing-pvc 'claimname=persistant-datasource-runai-cluster1-f06e9,path=/workspace/persist' \
   --environment-variable "PATCH_RECORD=$RECORD" --environment-variable "PATCH_CODE=$CODE" \
   --auto-deletion-time-after-completion 10m --backoff-limit 0 --restart-policy Never \
   --command -- timeout --kill-after=2m 94h bash "$RECORD/worker.sh" worker "$BACKBONE" \
   2>&1 | tee "$RECORD/submission.txt"
  printf 'Submitted %s\nLog: %s/runtime.log\n' "$JOB" "$RECORD"
  ;;
 worker)
  : "${PATCH_RECORD:?Only run through a recorded submission}"
  : "${PATCH_CODE:?Missing persistent code checkout}"
  CODE=$PATCH_CODE
  export PYTHONPATH="$CODE"
  [[ "$(git -C "$CODE" rev-parse HEAD)" == "$(cat "$PATCH_RECORD/code-commit.txt")" ]] || { echo 'Worker code commit changed'; exit 1; }
  [[ -z "$(git -C "$CODE" status --porcelain)" ]] || { echo 'Worker checkout changed'; exit 1; }
  exec > >(tee -a "$PATCH_RECORD/runtime.log") 2>&1
  exec 8>"$ROOT/.worker.lock"
  flock -n 8 || { echo 'Another patch worker is active'; exit 1; }
  cd "$CODE"
  timeout --kill-after=30s 10m bash "$CODE/alternative_models/patch_level/bootstrap_native.sh" "$PY" "$PATCH_RECORD"
  timeout --kill-after=30s 30m "$PY" -u -m alternative_models.patch_level.cli smoke \
   --package "$BASE/packages/AB_qc-v5" --roi-scores "$BASE/experiments/alternative-models/direct-wsi-roi-v1" \
   --backbone "$BACKBONE" --batch-size 32 --workers 0 --out "$ROOT/smoke-workers0" --folds 0
  invoke cv --out "$ROOT/cv" --folds 0 1 2 3 4
  ;;
 *) echo 'Unknown mode; use --help' >&2; exit 2;;
esac
