#!/usr/bin/env bash
# Rebuild the report's model inputs from the public slides: download -> tiling pipeline -> package.
#
# Usage:
#   scripts/reproduce_data.sh --root ~/gbm-data --packages ~/gbm-packages --dry-run
#   scripts/reproduce_data.sh --root ~/gbm-data --packages ~/gbm-packages --workers 8
#   scripts/reproduce_data.sh --root ~/gbm-data --packages ~/gbm-packages --extra
#
# Options (or the environment variables in brackets):
#   --root DIR        data folder for TCGA and CPTAC: raw/, state/, patches/ (required) [GBM_ROOT]
#   --packages DIR    folder for the packages (required) [GBM_PACKAGES]
#   --workers N       slides tiled and audited in parallel (default: tile.py's) [GBM_WORKERS]
#   --extra           also build the extra IDH-wildtype cohort and the IDH-mutant control, in sibling
#                     folders <root>_wt_extra and <root>_idh, and join the extra cohort to the main one
#   --python CMD      Python to use (default: python from the active environment) [GBM_PYTHON]
#   --create-env      create the gbm-mgmt conda environment from environment.yml if it is missing, and run
#                     every step with its Python (no need to activate it; overrides --python)
#   --dry-run         print the commands without running them
#
# Before step 1 the chosen Python must import the pipeline's packages (TIAToolbox, OpenSlide, OpenCV,
# scikit-image, h5py, pandas, PyYAML, PyTorch, timm, scikit-learn); otherwise the script stops with the
# setup commands. This check also runs with --dry-run.
#
# Steps, each with the frozen settings used for the report (tiling-v7, QC policies qc-v5 and qc-v5-cptac):
#   1. download  every TCGA and CPTAC slide of the frozen manifest, verified (data_prep/download.py)
#   2. masks     check that the GrandQC masks are in <root>/external/grandqc/{TCGA,CPTAC} (see README)
#   3. pipeline  tile, audit, grandqc, qc and export for --subset full (scripts/run_pipeline.sh)
#   4. package   the newest full export as a 1,000-tile-per-patient package: <packages>/full_qc-v5_cap1000
#   with --extra:
#   5. wt_extra  the 43 extra IDH-wildtype patients -> <packages>/WTX_qc-v5_cap1000 (scripts/wt_extra/run.py)
#   6. idh       the IDH-mutant control -> <packages>/IDH_qc-v5_cap1000 (scripts/idh_mutant/run.py)
#   7. combine   full + WTX -> <packages>/FULLW_qc-v5_cap1000 (scripts/wt_extra/combine.py)
#
# Rerunning resumes: download and tiling skip finished slides, and a package or combination whose folder
# already exists is left alone. Embeddings are a separate step (README, "Frozen-encoder analysis").
# Stops at the first step that does not exit 0 and passes its exit code through (1 = some slides or
# patients unfinished, 2 = setup problem, 130 = interrupted). Each step writes its own log to logs/.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
root="${GBM_ROOT:-}"
packages="${GBM_PACKAGES:-}"
workers="${GBM_WORKERS:-}"
python="${GBM_PYTHON:-python}"
extra=0
create_env=0
dry_run=0
env_name=gbm-mgmt

usage() { sed -n '2,39p' "$0" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --root) root="$2"; shift 2 ;;
        --packages) packages="$2"; shift 2 ;;
        --workers) workers="$2"; shift 2 ;;
        --extra) extra=1; shift ;;
        --python) python="$2"; shift 2 ;;
        --create-env) create_env=1; shift ;;
        --dry-run) dry_run=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -z "$root" || -z "$packages" ]]; then
    echo "--root and --packages are required" >&2
    exit 2
fi
if [[ -n "$workers" && ! "$workers" =~ ^[1-9][0-9]*$ ]]; then
    echo "--workers must be a positive integer: $workers" >&2
    exit 2
fi
root="${root%/}"
packages="${packages%/}"
masks="$root/external/grandqc"
tiling="$(sed -n 's/^version:[[:space:]]*\([^[:space:]#]*\).*/\1/p' "$repo/configs/tiling.yaml")"
worker_args=()
[[ -n "$workers" ]] && worker_args=(--workers "$workers")

run() {   # run one command, or print it with --dry-run; exit on failure
    local name="$1"
    shift
    echo "==> $name: $*"
    [[ $dry_run -eq 1 ]] && return 0
    set +e
    "$@"
    local code=$?
    set -e
    if [[ $code -ne 0 ]]; then
        echo "==> $name stopped with exit code $code; later steps not run." >&2
        exit "$code"
    fi
}

check_masks() {   # stop unless every cohort has a GrandQC mask folder with masks in it
    local source
    for source in TCGA CPTAC; do
        if ! compgen -G "$masks/$source/*_mask.png" > /dev/null; then
            echo "==> masks: no GrandQC masks in $masks/$source" >&2
            echo "    TCGA: the released masks (README, \"GrandQC artifact fractions\")." >&2
            echo "    CPTAC: generate them with GrandQC_CPTAC_RunAI_README.md." >&2
            exit 2
        fi
    done
    echo "==> masks: found in $masks/TCGA and $masks/CPTAC"
}

newest_export() {   # the newest export folder of the full subset
    local found
    found="$(ls -td "$root/patches/$tiling/export/"*/full_* 2> /dev/null | head -n 1 || true)"
    if [[ -z "$found" ]]; then
        [[ $dry_run -eq 1 ]] && { echo "$root/patches/$tiling/export/<policies>/full_<time>"; return 0; }
        echo "==> package: no full export under $root/patches/$tiling/export" >&2
        exit 2
    fi
    echo "$found"
}

cohort() {   # run a cohort wrapper (wt_extra or idh_mutant) step by step, then package it once
    local name="$1" data="$2" out="$3"
    local wrapper=("$python" "$repo/scripts/$name/run.py")
    local paths=(--root "$data" --masks "$masks" --out "$out")
    run "$name download" "${wrapper[@]}" download "${paths[@]}"
    run "$name tile" "${wrapper[@]}" tile "${paths[@]}" ${worker_args[@]+"${worker_args[@]}"}
    run "$name audit" "${wrapper[@]}" audit "${paths[@]}" ${worker_args[@]+"${worker_args[@]}"}
    run "$name grandqc qc export" "${wrapper[@]}" grandqc qc export "${paths[@]}"
    if [[ -e "$out" ]]; then
        echo "==> $name package: $out exists, skipped"
    else
        run "$name package" "${wrapper[@]}" package "${paths[@]}"
    fi
}

setup_env() {   # with --create-env: make sure the environment exists, then use its Python
    if ! command -v conda > /dev/null; then
        echo "==> environment: --create-env needs conda on PATH" >&2
        exit 2
    fi
    if conda run -n "$env_name" true > /dev/null 2>&1; then
        echo "==> environment: $env_name exists"
    else
        run "create environment" conda env create -f "$repo/environment.yml"
        if [[ $dry_run -eq 1 ]]; then
            python="<$env_name python>"
            return 0
        fi
    fi
    python="$(conda run -n "$env_name" python -c 'import sys; print(sys.executable)')"
}

check_env() {   # stop unless $python imports every package the pipeline needs
    local modules="tiatoolbox, openslide, cv2, skimage, h5py, pandas, yaml, torch, timm, sklearn"
    if [[ "$python" == "<"*">" ]]; then
        echo "==> environment: checked after the environment is created"
        return 0
    fi
    if ! "$python" -c "import $modules" > /dev/null 2>&1; then
        echo "==> environment: $python cannot import the pipeline's packages ($modules)." >&2
        echo "    Set it up first (README, \"Reproducing the report\"):" >&2
        echo "      conda env create -f environment.yml" >&2
        echo "      conda activate $env_name" >&2
        echo "    or rerun this script with --create-env." >&2
        exit 2
    fi
    echo "==> environment: $python has the pipeline's packages"
}

full="$packages/full_qc-v5_cap1000"

if [[ $create_env -eq 1 ]]; then setup_env; fi
check_env

run download "$python" "$repo/data_prep/download.py" --root "$root" --subset full
if [[ $dry_run -eq 1 ]]; then
    echo "==> masks: check $masks/TCGA and $masks/CPTAC for *_mask.png"
else
    check_masks
fi
run pipeline "$repo/scripts/run_pipeline.sh" --root "$root" --subset full \
    --steps tile,audit,grandqc,qc,export \
    --policy "$repo/configs/qc_policy.yaml" --policy "$repo/configs/qc_policy_cptac.yaml" \
    --python "$python" ${worker_args[@]+"${worker_args[@]}"}
if [[ -e "$full" ]]; then
    echo "==> package: $full exists, skipped"
else
    export_folder="$(newest_export)"
    run package "$python" "$repo/data_prep/package.py" --root "$root" --export "$export_folder" \
        --out "$full" --max-tiles-per-patient 1000 --stored-only
fi

if [[ $extra -eq 1 ]]; then
    cohort wt_extra "${root}_wt_extra" "$packages/WTX_qc-v5_cap1000"
    cohort idh_mutant "${root}_idh" "$packages/IDH_qc-v5_cap1000"
    combined="$packages/FULLW_qc-v5_cap1000"
    if [[ -e "$combined" ]]; then
        echo "==> combine: $combined exists, skipped"
    else
        run combine "$python" "$repo/scripts/wt_extra/combine.py" \
            --parts "FULL=$full" "WTX=$packages/WTX_qc-v5_cap1000" --out "$combined"
    fi
fi
echo "==> done. Next: embeddings and analysis (README, \"Frozen-encoder analysis\")."
