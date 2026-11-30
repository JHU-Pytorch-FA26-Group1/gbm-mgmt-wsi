#!/usr/bin/env bash
set -euo pipefail
BASE=/workspace/persist/crivas4-microscopy
ALT="$BASE/gbm-mgmt-wsi-alternative-models"
EXP="$BASE/experiments/alternative-models"
HERE="$(cd "$(dirname "$0")" && pwd)"
OLD=163f384f2eadfcc25c026529d90546601c8770be
EXPECTED=1614c6fa30b0c4542a75a0f9ac53993a944e36e6
CODE="$EXP/checkouts/he-patch-$EXPECTED"
export PATH="$BASE/bin:/root/.runai/bin:$PATH"
export RUNAI_CLI_CONFIG_PATH="$BASE/runai-config"
mkdir -p "$EXP/checkouts"
exec 9>"$EXP/.he-patch-native-install.lock"
flock -n 9 || { echo 'Another native-runtime fix installation is active'; exit 1; }
(cd "$HERE"; sha256sum -c SHA256SUMS)
git -C "$ALT" cat-file -e "$OLD^{commit}"
git -C "$ALT" bundle verify "$HERE/native-runtime.bundle"
git -C "$ALT" fetch "$HERE/native-runtime.bundle" refs/heads/fix/he-patch-native-runtime
test "$(git -C "$ALT" rev-parse FETCH_HEAD)" = "$EXPECTED"
if [ ! -e "$CODE" ]; then
  git -C "$ALT" worktree add --detach "$CODE" "$EXPECTED"
fi
test "$(git -C "$CODE" rev-parse HEAD)" = "$EXPECTED"
if [ -n "$(git -C "$CODE" status --porcelain)" ]; then
  echo 'The fixed checkout has local changes; stopped.'; exit 1
fi
# Verify the scientific trainer files are byte-identical to the installed job.
git -C "$ALT" diff --exit-code "$OLD" "$EXPECTED" -- \
  alternative_models/patch_level/cli.py alternative_models/patch_level/runtime.py \
  alternative_models/patch_level/protocol.py alternative_models/patch_level/test_patch_level.py
python3 -m unittest discover -s "$CODE/alternative_models/patch_level/tests" -v
bash -n "$CODE/alternative_models/patch_level/job.sh"
bash -n "$CODE/alternative_models/patch_level/bootstrap_native.sh"
mkdir -p "$EXP/he-patch-convnext-v2-t-v1"
printf '%s\n' "$CODE" > "$EXP/he-patch-convnext-v2-t-v1/installed-code.txt"
# Native packages are installed later, ONLY inside the fresh worker container.
bash "$CODE/alternative_models/patch_level/job.sh" submit
