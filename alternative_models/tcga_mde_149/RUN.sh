#!/usr/bin/env bash
set -euo pipefail
BASE=/workspace/persist/crivas4-microscopy
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PY="$BASE/alternative-models-training-env/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ -f "$HERE/FILES.sha256" ]]; then
    (cd "$HERE" && sha256sum --quiet -c FILES.sha256)
fi
TASK=${1:-help}
if [[ $# -gt 0 ]]; then shift; fi
case "$TASK" in
    inventory) exec python3 "$HERE/inventory.py" --base "$BASE" "$@" ;;
    prepare|benchmark|run|status) exec "$PY" -u "$HERE/runner.py" "$TASK" --base "$BASE" "$@" ;;
    convnext) exec "$PY" -u "$HERE/runner.py" run --base "$BASE" --encoder convnext_v2_t "$@" ;;
    reuse-swin) exec "$PY" -u "$HERE/swin_inputs.py" reuse --base "$BASE" "$@" ;;
    swin-benchmark) exec "$PY" -u "$HERE/swin_inputs.py" benchmark --base "$BASE" "$@" ;;
    swin-encode) exec "$PY" -u "$HERE/swin_inputs.py" encode --base "$BASE" "$@" ;;
    test) cd "$HERE"; exec "$PY" -m unittest -v test_mde.py ;;
    publish) exec bash "$HERE/PUBLISH.sh" "$@" ;;
    *) cat <<'HELP'
Run unchanged: bash /workspace/persist/crivas4-microscopy/tcga-mde-149/RUN.sh TASK
  inventory       Read-only feature metadata inventory; no simulation
  prepare         Verify/reuse original ConvNeXt arrays; check Swin pairing
  test            Synthetic unit tests only; no real-patient analysis
  reuse-swin      CPU pooling of exact compatible existing Swin caches, if present
  benchmark       CPU simulation timing; excludes probes from scientific results
  run             Both encoders; refuses to start unless both inputs are ready
  convnext        Explicitly run only the ready ConvNeXt study
  status          Read saved results and regenerate figures; no simulation
  swin-benchmark  Optional GPU image-encoding benchmark, idle workspace required
  swin-encode     Optional restartable Swin means extraction, idle GPU required
  publish         Explicit GitHub code publication using existing gh login
Same run command resumes atomic blocks; default CPU budget is 3 hours/invocation.
Use --budget-seconds 7200 or --workers 2 after benchmark/run/convnext if needed.
This script never pauses trainers or requests/schedules cluster GPU resources.
HELP
    ;;
esac
