#!/usr/bin/env bash
# Installs an isolated checkout. --submit requests a separate quarter-GPU job.
set -euo pipefail
BASE=/workspace/persist/crivas4-microscopy
ALT="$BASE/gbm-mgmt-wsi-alternative-models"
EXP="$BASE/experiments/alternative-models"
HERE="$(cd "$(dirname "$0")" && pwd)"
EXPECTED=163f384f2eadfcc25c026529d90546601c8770be
PARENT=c574a18fd9e64e196f525c87c9cbed8f744e6b04
CODE="$EXP/checkouts/he-patch-$EXPECTED"
PY="$BASE/alternative-models-training-env/bin/python"
ACTION="${1:---install-only}"
case "$ACTION" in --install-only|--submit) ;; *) echo 'Usage: INSTALL_AND_RUN.sh [--install-only|--submit]'; exit 2;; esac
export PATH="$BASE/bin:/root/.runai/bin:$PATH"
export RUNAI_CLI_CONFIG_PATH="$BASE/runai-config"
export GH_CONFIG_DIR="$BASE/github-cli-config"
mkdir -p "$EXP/checkouts" "$EXP/he-patch-convnext-v2-t-v1"
exec 9>"$EXP/.he-patch-install.lock"
flock -n 9 || { echo 'Another patch installation is running'; exit 1; }
(
  cd "$HERE"
  sha256sum -c SHA256SUMS
)
test -x "$PY"
git -C "$ALT" rev-parse --git-dir >/dev/null
if ! git -C "$ALT" cat-file -e "$PARENT^{commit}" 2>/dev/null; then
  GIT_TERMINAL_PROMPT=0 git -C "$ALT" fetch origin repro/paired-convnext-cv
fi
git -C "$ALT" cat-file -e "$PARENT^{commit}"
git -C "$ALT" bundle verify "$HERE/he-patch-level.bundle"
git -C "$ALT" fetch "$HERE/he-patch-level.bundle" refs/heads/feat/he-patch-level-v1
GOT="$(git -C "$ALT" rev-parse FETCH_HEAD)"
test "$GOT" = "$EXPECTED"
# Only the new component may differ from the published paired-CV parent.
UNEXPECTED="$(git -C "$ALT" diff --name-only "$PARENT" "$EXPECTED" | sed '\#^alternative_models/patch_level/#d')"
if [ -n "$UNEXPECTED" ]; then
  echo 'Unexpected owner-file modifications; stopped.'; exit 1
fi
if [ ! -e "$CODE" ]; then
  git -C "$ALT" worktree add --detach "$CODE" "$EXPECTED"
fi
test "$(git -C "$CODE" rev-parse HEAD)" = "$EXPECTED"
if [ -n "$(git -C "$CODE" status --porcelain)" ]; then
  echo 'Installed checkout has local changes; stopped.'; exit 1
fi
export LD_PRELOAD=""
export LD_LIBRARY_PATH="$BASE/alternative-models-training-env/lib/python3.12/site-packages/torch/lib"
export PYTHONPATH="$CODE"
unset PYTHONHOME
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$CODE"
# CPU-only tests do not contend with the running attention GPU process.
"$PY" -m unittest alternative_models.patch_level.test_patch_level -v 2>&1 |
  tee "$EXP/he-patch-convnext-v2-t-v1/installation-tests.log"
bash -n alternative_models/patch_level/job.sh
printf '%s\n' "$CODE" > "$EXP/he-patch-convnext-v2-t-v1/installed-code.txt"
if [ "$ACTION" = --submit ]; then
  bash alternative_models/patch_level/job.sh submit
else
  bash alternative_models/patch_level/job.sh preflight
  printf '\nInstalled and checked. Submit the separate job with:\nbash "%s/alternative_models/patch_level/job.sh" submit\n' "$CODE"
fi
