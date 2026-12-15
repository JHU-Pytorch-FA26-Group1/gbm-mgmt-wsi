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
    test) cd "$HERE"; exec "$PY" -m unittest -v test_handoff.py ;;
    check) exec "$PY" -u "$HERE/swin_inputs.py" check --base "$BASE" "$@" ;;
    benchmark|encode|status|resume) exec "$PY" -u "$HERE/gpu_handoff.py" "$TASK" --base "$BASE" "$@" ;;
    publish) exec bash "$HERE/PUBLISH.sh" "$@" ;;
    *) cat <<'HELP'
Run unchanged: bash /workspace/persist/crivas4-microscopy/tcga-mde-149-handoff/RUN.sh TASK
  test       Synthetic/mocked tests only; no data analysis or real signals
  check      Recover and verify each fold's exact source; no trainer signal/GPU work
  benchmark  Preflight, pause recorded attention trainer, benchmark Swin, resume
  encode     Preflight, pause recorded trainer, encode Swin means, resume
  status     Current receipt, trainer identity and latest attention log lines
  resume     Recover an abandoned handoff in this same workspace
  publish    Push exact delivered code bundle using the existing GitHub login
Benchmark limit: 30 minutes. Encoding segment: 3 hours, then training resumes.
Optional: --max-seconds 7200 after encode changes only the segment duration.
Repeat encode to continue saved patient cursors; it does not restart from zero.
No MMD simulation is executed by this wrapper; use the original analysis package.
HELP
    ;;
esac
