#!/usr/bin/env bash
# Called only inside the new worker pod; never changes the shared Python venv.
set -euo pipefail
if [ "$#" -ne 2 ]; then
  echo 'Usage: bootstrap_native.sh PYTHON RUN_RECORD (worker container only)'; exit 2
fi
PATCH_PY="$1"
PATCH_NATIVE_RECORD="$2"
PATCH_NATIVE_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
mkdir -p "$PATCH_NATIVE_RECORD"
packages=(libxcb1 libgl1 libsm6 libxext6 libxrender1 libgomp1
          libopenslide0 libopenjp2-7 libopenjp2-tools libpixman-1-0 libsqlite3-0)
probe() {
  "$PATCH_PY" - "$PATCH_NATIVE_CODE" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1])/'data_prep'))
import cv2, h5py
from tiatoolbox.tools.stainnorm import MacenkoNormalizer
from training.data import TilePipeline
print('Native imports passed:', {'opencv': cv2.__version__, 'h5py': h5py.__version__})
PY
}
if probe > "$PATCH_NATIVE_RECORD/native-before.log" 2>&1; then
  echo 'Native OpenCV/stain-normalization imports already pass.'
else
  echo 'Installing missing image-library dependencies in this worker container.'
  tail -n 5 "$PATCH_NATIVE_RECORD/native-before.log"
  if [ "$(id -u)" != 0 ] || ! command -v apt-get >/dev/null; then
    echo 'Native imports failed and this container cannot install Ubuntu libraries.'
    exit 1
  fi
  export DEBIAN_FRONTEND=noninteractive
  apt_options=(-o Acquire::Retries=2 -o Acquire::http::Timeout=30 -o Acquire::https::Timeout=30)
  if ! apt-get "${apt_options[@]}" update > "$PATCH_NATIVE_RECORD/native-apt.log" 2>&1; then
    tail -n 40 "$PATCH_NATIVE_RECORD/native-apt.log"; exit 1
  fi
  if ! apt-get "${apt_options[@]}" install -y --no-install-recommends "${packages[@]}" \
    >> "$PATCH_NATIVE_RECORD/native-apt.log" 2>&1; then
    tail -n 40 "$PATCH_NATIVE_RECORD/native-apt.log"; exit 1
  fi
fi
# Success must be demonstrated in a fresh process before any CUDA smoke/training.
if ! probe > "$PATCH_NATIVE_RECORD/native-after.log" 2>&1; then
  cat "$PATCH_NATIVE_RECORD/native-after.log"
  echo 'Native import check failed; smoke and full CV will not start.'
  exit 1
fi
cat "$PATCH_NATIVE_RECORD/native-after.log"
dpkg-query -W -f='${Package}\t${Version}\n' "${packages[@]}" \
  > "$PATCH_NATIVE_RECORD/native-packages.tsv" 2> "$PATCH_NATIVE_RECORD/native-package-notices.log" || true
sha256sum "${BASH_SOURCE[0]}" > "$PATCH_NATIVE_RECORD/native-bootstrap.sha256"
printf 'passed\n' > "$PATCH_NATIVE_RECORD/native-imports.ok"
