#!/usr/bin/env bash
set -euo pipefail
BASE=/workspace/persist/crivas4-microscopy
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PATH="$BASE/bin:$PATH"
command -v gh >/dev/null || { echo 'Existing GitHub CLI not found. No password prompt or new login started.'; exit 1; }
gh auth status --hostname github.com >/dev/null 2>&1 || { echo 'Existing GitHub login is unavailable. Nothing pushed; no login flow started.'; exit 1; }
gh auth setup-git --hostname github.com
BUNDLE="$HERE/tcga-mde-149.bundle"
[[ -f "$BUNDLE" ]] || { echo 'The delivery Git bundle is missing. Nothing pushed.'; exit 1; }
CHECKOUT=$(mktemp -d "$BASE/experiments/alternative-models/checkouts/publish-tcga-mde.XXXXXXXX")
gh repo clone JHU-Pytorch-FA26-Group1/gbm-mgmt-wsi "$CHECKOUT"
git -C "$CHECKOUT" bundle verify "$BUNDLE"
git -C "$CHECKOUT" fetch "$BUNDLE" refs/heads/feat/tcga-mde-149
git -C "$CHECKOUT" push origin FETCH_HEAD:refs/heads/feat/tcga-mde-149
echo 'Published the exact delivered code under alternative_models/tcga_mde_149.'
echo 'Patient inputs, image features and workspace output folders were not pushed.'
