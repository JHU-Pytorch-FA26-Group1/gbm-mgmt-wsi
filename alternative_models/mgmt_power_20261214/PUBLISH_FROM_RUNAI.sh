#!/usr/bin/env bash
# Publish the reviewed commit from a bundle using the RunAI user's Git credentials.
set -euo pipefail
BASE=/workspace/persist/crivas4-microscopy
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
BUNDLE="$HERE/mgmt-calibrated-power.bundle"
BRANCH=feat/mgmt-calibrated-power-20261214
test -f "$BUNDLE" || { echo "Place mgmt-calibrated-power.bundle beside this script." >&2; exit 1; }
mkdir -p "$BASE/experiments/alternative-models/checkouts"
DEST=$(mktemp -d "$BASE/experiments/alternative-models/checkouts/publish-power.XXXXXXXX")
git clone --filter=blob:none --no-checkout --single-branch \
  https://github.com/JHU-Pytorch-FA26-Group1/gbm-mgmt-wsi.git "$DEST"
git -C "$DEST" bundle verify "$BUNDLE"
git -C "$DEST" fetch "$BUNDLE" "refs/heads/$BRANCH"
git -C "$DEST" show --stat --oneline FETCH_HEAD
git -C "$DEST" push origin "FETCH_HEAD:refs/heads/$BRANCH"
echo "Published: https://github.com/JHU-Pytorch-FA26-Group1/gbm-mgmt-wsi/tree/$BRANCH"
echo "Open a PR: https://github.com/JHU-Pytorch-FA26-Group1/gbm-mgmt-wsi/compare/main...$BRANCH?expand=1"
