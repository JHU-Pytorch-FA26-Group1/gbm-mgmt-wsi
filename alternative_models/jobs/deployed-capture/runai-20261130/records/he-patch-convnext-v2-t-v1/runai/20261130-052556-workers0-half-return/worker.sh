#!/usr/bin/env bash
# He-style ConvNeXt recovery: same scientific checkout, DataLoader workers=0.
# Usage: bash run_patch_inprocess.sh submit  (requests a NEW 0.5 GPU job)
# Raw data, existing failed-smoke output and the attention job are untouched.
set -euo pipefail
BASE=/workspace/persist/crivas4-microscopy
EXP="$BASE/experiments/alternative-models"
CODE="$EXP/checkouts/he-patch-1614c6fa30b0c4542a75a0f9ac53993a944e36e6"
ROOT="$EXP/he-patch-convnext-v2-t-v1"
PY="$BASE/alternative-models-training-env/bin/python"
SELF="$(readlink -f "$0")"
MODE="${1:-submit}"
export PATH="$BASE/bin:/root/.runai/bin:$PATH"
export RUNAI_CLI_CONFIG_PATH="$BASE/runai-config"
export HF_TOKEN_PATH="$BASE/huggingface-auth/token"
export LD_PRELOAD=""
export LD_LIBRARY_PATH="$BASE/alternative-models-training-env/lib/python3.12/site-packages/torch/lib"
export PYTHONPATH="$CODE" PYTHONFAULTHANDLER=1 TORCH_SHOW_CPP_STACKTRACES=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONHOME
invoke() {
  "$PY" -u -m alternative_models.patch_level.cli "$@" \
    --package "$BASE/packages/AB_qc-v5" --roi-scores "$EXP/direct-wsi-roi-v1" \
    --backbone convnext_v2_t --batch-size 32 --workers 0
}
case "$MODE" in
  submit)
    test -x "$PY"
    test "$(git -C "$CODE" rev-parse HEAD)" = 1614c6fa30b0c4542a75a0f9ac53993a944e36e6
    test -z "$(git -C "$CODE" status --porcelain)"
    mkdir -p "$ROOT/runai"
    exec 8>"$ROOT/.submit.lock"
    flock -n 8 || { echo 'Another patch submission is in progress'; exit 1; }
    # A live worker blocks this recovery; no jobs are stopped or deleted.
    exec 7>"$ROOT/.worker.lock"
    flock -n 7 || { echo 'A patch worker is still active; stopped.'; exit 1; }
    cd "$CODE"
    # Stable checkout keeps the canonical-manifest inventory paths unchanged.
    bash "$CODE/alternative_models/patch_level/job.sh" preflight
    "$PY" - "$ROOT" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
for name in ('smoke-workers0','cv'):
    folder=root/name
    if not folder.exists():
        continue
    record=folder/'run_config.json'
    if not record.exists():
        if any(folder.iterdir()):
            raise SystemExit('Unrecognized existing output: '+str(folder))
        continue
    config=json.loads(record.read_text())['config']
    if config.get('workers')!=0 or config.get('smoke')!=(name=='smoke-workers0'):
        raise SystemExit('Existing output has incompatible loader settings: '+str(folder))
print('Output settings compatible; original failed smoke is preserved.')
PY
    JOB=mgmt-he-patch-convnext-v2-t-workers0-half-return
    RECORD="$ROOT/runai/$(date -u +%Y%m%d-%H%M%S)-workers0-half-return"
    mkdir -p "$RECORD"
    if [ -f "$ROOT/runai/20261130-035054/runtime.log" ]; then
      tail -n 250 "$ROOT/runai/20261130-035054/runtime.log" > "$RECORD/previous-runtime-tail.txt"
    fi
    cp "$SELF" "$RECORD/worker.sh"
    chmod 500 "$RECORD/worker.sh"
    sha256sum "$RECORD/worker.sh" > "$RECORD/worker-script.sha256"
    printf '%s\n' "$JOB" > "$RECORD/job-name.txt"
    git -C "$CODE" rev-parse HEAD > "$RECORD/code-commit.txt"
    printf '%s\n' \
      'DataLoader workers: 0 (in-process loading, no worker tensor IPC)' \
      'Scientific trainer files: unchanged' \
      'Batch size: 32; GPU request: 0.5' \
      'Smoke output: smoke-workers0; full CV output: cv' \
      'Python faulthandler and C++ stack traces enabled' > "$RECORD/recovery.txt"
    # Do not hold the worker lock while the scheduler starts the new pod.
    flock -u 7
    exec 7>&-
    runai cluster set runai-cluster1
    runai training standard list --project runai-users > "$RECORD/workloads-before.txt"
    runai version > "$RECORD/cli-version.txt"
    runai training standard submit "$JOB" --project runai-users \
      --image nvcr.io/nvidia/pytorch:25.06-py3 \
      --gpu-devices-request 1 --gpu-request-type portion --gpu-portion-request 0.5 \
      --cpu-core-request 4 --cpu-memory-request 16G \
      --existing-pvc 'claimname=persistant-datasource-runai-cluster1-f06e9,path=/workspace/persist' \
      --environment-variable "PATCH_RECORD=$RECORD" \
      --auto-deletion-time-after-completion 10m --backoff-limit 0 --restart-policy Never \
      --command -- timeout --kill-after=2m 94h bash "$RECORD/worker.sh" worker \
      2>&1 | tee "$RECORD/submission.txt"
    printf '\nSubmitted %s\nLog: %s/runtime.log\nSmoke completion: %s/smoke-workers0/summary.json\nCV completion: %s/cv/summary.json\n' \
      "$JOB" "$RECORD" "$ROOT" "$ROOT"
    ;;
  worker)
    test -n "${PATCH_RECORD:-}"
    exec > >(tee -a "$PATCH_RECORD/runtime.log") 2>&1
    trap 'PATCH_EXIT=$?; printf "Patch worker exit status: %s\n" "$PATCH_EXIT"' EXIT
    mkdir -p "$ROOT"
    exec 8>"$ROOT/.worker.lock"
    flock -n 8 || { echo 'Another patch worker is active'; exit 1; }
    cd "$CODE"
    printf 'Loader recovery: workers=0, batch=32, same scientific code and data.\n'
    timeout --kill-after=30s 10m bash "$CODE/alternative_models/patch_level/bootstrap_native.sh" "$PY" "$PATCH_RECORD"
    # New technical output avoids rewriting or migrating the failed workers=2 smoke.
    timeout --kill-after=30s 30m "$PY" -u -m alternative_models.patch_level.cli smoke \
      --package "$BASE/packages/AB_qc-v5" --roi-scores "$EXP/direct-wsi-roi-v1" \
      --backbone convnext_v2_t --batch-size 32 --workers 0 \
      --out "$ROOT/smoke-workers0" --folds 0
    printf 'In-process smoke passed; starting full five-fold patch CV.\n'
    invoke cv --out "$ROOT/cv" --folds 0 1 2 3 4
    ;;
  *) echo 'Usage: bash run_patch_inprocess.sh submit'; exit 2;;
esac
