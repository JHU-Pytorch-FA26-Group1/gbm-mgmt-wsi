#!/usr/bin/env bash
set -euo pipefail
BASE=/workspace/persist/crivas4-microscopy
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="$BASE/experiments/alternative-models/he-convnext-cptac65-aug-full-v1"
PY="$BASE/alternative-models-training-env/bin/python"
export PATH="$BASE/bin:/root/.runai/bin:$PATH"
export RUNAI_CLI_CONFIG_PATH="$BASE/runai-config"
export HF_TOKEN_PATH="$BASE/huggingface-auth/token"
export GH_CONFIG_DIR="$BASE/github-cli-config"
export LD_PRELOAD=""
export LD_LIBRARY_PATH="$BASE/alternative-models-training-env/lib/python3.12/site-packages/torch/lib"
export PYTHONPATH="$CODE"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
unset PYTHONHOME
JOB=mgmt-he-cptac65-aug-full-v1
case "${1:-status}" in
 submit|resume)
   mkdir -p "$OUT/runai"
   exec 8>"$OUT/.submit.lock";flock -n 8
   test -x "$PY"
   "$PY" - <<'PY'
from datetime import datetime,timezone
if datetime.now(timezone.utc)>=datetime.fromisoformat('2026-12-08T17:00:00+00:00'):
    raise SystemExit('Tuesday noon Eastern deadline has passed; not submitting')
PY
   # CPU metadata, exact variant QC and file hashes, before requesting a GPU.
   "$PY" -u -m alternative_models.he_deadline.cli prepare
   runai cluster set runai-cluster1
   if [ "${1:-}" = resume ]; then
     # Inspect every prior job record: never launch a second worker beside an active one.
     for old in "$OUT"/runai/*/job-name.txt; do
       [ -f "$old" ] || continue
       old_job="$(cat "$old")"
       if runai training standard describe "$old_job" --project runai-users > "$OUT/resume-inspection.txt" 2>&1; then
         if grep -Eq '^Phase:[[:space:]]+(Running|Pending|Creating|Initializing|Resuming)' "$OUT/resume-inspection.txt"; then
           echo "Existing patch worker active or queued: $old_job. Use status.";exit 1
         fi
       elif ! grep -Eiq 'not found|does not exist|404' "$OUT/resume-inspection.txt"; then
         cat "$OUT/resume-inspection.txt";exit 1
       fi
     done
     JOB="mgmt-he-cptac65-aug-full-$(date -u +%Y%m%d-%H%M%S)"
   fi
   if runai training standard describe "$JOB" --project runai-users > "$OUT/existing-workload.txt" 2>&1; then
     echo "Workload already exists: $JOB. Use status; no duplicate submitted."
     exit 1
   fi
   if ! grep -Eiq 'not found|does not exist|404' "$OUT/existing-workload.txt"; then
     cat "$OUT/existing-workload.txt"
     echo 'Could not establish that the workload is absent; no submission attempted.';exit 1
   fi
   RECORD="$OUT/runai/$(date -u +%Y%m%d-%H%M%S)"
   mkdir -p "$RECORD"
   git -C "$CODE" diff --exit-code HEAD
   git -C "$CODE" rev-parse HEAD > "$RECORD/code-commit.txt"
   runai training standard list --project runai-users > "$RECORD/workloads-before.txt"
   printf '%s\n' "$JOB" > "$RECORD/job-name.txt"
   runai training standard submit "$JOB" --project runai-users \
      --image nvcr.io/nvidia/pytorch:25.06-py3 \
      --gpu-devices-request 1 --gpu-request-type portion --gpu-portion-request 1 \
      --cpu-core-request 4 --cpu-memory-request 24G \
      --existing-pvc 'claimname=persistant-datasource-runai-cluster1-f06e9,path=/workspace/persist' \
      --environment-variable "PATCH_RECORD=$RECORD" \
      --auto-deletion-time-after-completion 10m --backoff-limit 0 --restart-policy Never \
      --command -- timeout --kill-after=2m 72h bash "$CODE/alternative_models/he_deadline/job.sh" worker \
      2>&1 | tee "$RECORD/submission.txt"
   printf '\nSubmitted %s\nManifest: %s/manifest/manifest.json\nLog: %s/runtime.log\n' "$JOB" "$OUT" "$RECORD"
   ;;
 worker)
   test -n "${PATCH_RECORD:-}"
   exec > >(tee -a "$PATCH_RECORD/runtime.log") 2>&1
   timeout --kill-after=30s 10m bash "$CODE/alternative_models/patch_level/bootstrap_native.sh" "$PY" "$PATCH_RECORD"
   "$PY" -u -m alternative_models.he_deadline.cli train
   ;;
 status)
   runai training standard list --project runai-users || true
   "$PY" -u -m alternative_models.he_deadline.cli status
   ;;
 *) echo 'Usage: RUN.sh submit|status';exit 2;;
esac
