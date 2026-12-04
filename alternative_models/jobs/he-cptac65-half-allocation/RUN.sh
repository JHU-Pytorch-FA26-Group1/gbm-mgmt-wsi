#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
(cd "$HERE" && sha256sum -c SHA256SUMS)
MODE="${1:-switch}"
if [ "$MODE" = publish ]; then
  BASE=/workspace/persist/crivas4-microscopy
  export PATH="$BASE/bin:/root/.runai/bin:$PATH"
  export GH_CONFIG_DIR="$BASE/github-cli-config"
  export GIT_TERMINAL_PROMPT=0
  REPO="$BASE/gbm-mgmt-wsi-alternative-models"
  COMMIT="$(cat "$HERE/CONTROL_COMMIT.txt")"
  git -C "$REPO" bundle verify "$HERE/allocation-control.bundle"
  git -C "$REPO" fetch "$HERE/allocation-control.bundle" refs/heads/repro/he-cptac65-half-allocation
  test "$(git -C "$REPO" rev-parse FETCH_HEAD)" = "$COMMIT"
  if command -v gh >/dev/null 2>&1; then
    git -C "$REPO" -c credential.helper= -c 'credential.helper=!gh auth git-credential' \
      push origin "$COMMIT:refs/heads/repro/he-cptac65-half-allocation"
  else
    git -C "$REPO" push origin "$COMMIT:refs/heads/repro/he-cptac65-half-allocation"
  fi
else
  python3 "$HERE/switch.py" "$MODE"
fi
