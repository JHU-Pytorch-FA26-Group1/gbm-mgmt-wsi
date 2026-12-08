"""Run the data_prep pipeline on the extra IDH-wildtype TCGA-GBM patients (data_prep unchanged).

    python scripts/wt_extra/run.py download --dry-run
    python scripts/wt_extra/run.py download
    python scripts/wt_extra/run.py register tile audit grandqc
    (pen review, then configs/qc_policy_wt_extra.yaml)
    python scripts/wt_extra/run.py qc export package

Each step calls the real data_prep script's main() with this cohort's manifest, --subset full, its
fold file and the defaults below, so the slides get the frozen cohort's exact tiling (tiling.yaml)
and the same GrandQC, export and package code. Other options (such as --workers or --dry-run) are
passed on to the step's script, so give them with a single step that takes them. Steps run in the
order given and stop at the first that does not exit 0.

What differs from the frozen cohort, and only while this script runs:
  - download.load_manifest (and the copies tile.py and export.py imported) accept only
    collection_manifest_wt_extra.json, pinned by MANIFEST_SHA256, instead of the frozen manifest;
  - split.build_patient_split, assignment_files and subset_totals are no-ops: the A/B split exists
    only for the frozen manifest, and --subset full selects every slide here;
  - loader.stale_inputs, which package.py uses to check that the export is current, reads this
    cohort's fold file.
QC uses this batch's own policy, configs/qc_policy_wt_extra.yaml: the frozen TCGA policy's cutoffs,
with the pen rule applied to this batch's slides confirmed by eye (the frozen policy's pen list
names only frozen-cohort slides). qc.py checks its pen_slides against this cohort's manifest. The
qc and export steps refuse to run until that file exists.

Defaults: data folder ~/Coding/WSI/data_wt_extra, GrandQC masks from
~/Coding/WSI/data/external/grandqc (the released TCGA masks cover every slide of the 43 patients),
package
~/Coding/WSI/packages/WTX_qc-v5_cap1000 (up to 1,000 stored tiles per patient, as AB_qc-v5_cap1000).
"""
import argparse
import contextlib
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "data_prep"))

import download  # noqa: E402  pylint: disable=wrong-import-position
import export  # noqa: E402  pylint: disable=wrong-import-position
import grandqc  # noqa: E402  pylint: disable=wrong-import-position
import loader  # noqa: E402  pylint: disable=wrong-import-position
import package  # noqa: E402  pylint: disable=wrong-import-position
import qc  # noqa: E402  pylint: disable=wrong-import-position
import split  # noqa: E402  pylint: disable=wrong-import-position
import tile  # noqa: E402  pylint: disable=wrong-import-position

MANIFEST = REPO_ROOT / "manifests" / "collection_manifest_wt_extra.json"
MANIFEST_SHA256 = "e449c37d32c6afaed8d2e16fcba68f156ddd95ff81fff3dfacd48d8f7bdb0289"
EXPECTED = {"patients": 43, "slides": 50}
FOLDS = REPO_ROOT / "manifests" / "wt_extra_folds.csv"
POLICY = REPO_ROOT / "configs" / "qc_policy_wt_extra.yaml"
DEFAULT_ROOT = Path("~/Coding/WSI/data_wt_extra")
DEFAULT_MASKS = Path("~/Coding/WSI/data/external/grandqc")
DEFAULT_PACKAGE = Path("~/Coding/WSI/packages/WTX_qc-v5_cap1000")
MAX_TILES_PER_PATIENT = 1000
STEPS = ("download", "register", "tile", "audit", "grandqc", "qc", "export", "package")


def load_wt_manifest(path):
    """download.load_manifest's contract for this cohort's manifest: (raw bytes, manifest)."""
    if MANIFEST_SHA256 is None or EXPECTED is None:
        raise RuntimeError("manifest not pinned yet: set MANIFEST_SHA256 and EXPECTED in run.py")
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != MANIFEST_SHA256:
        raise RuntimeError(f"manifest sha256 {digest[:12]} != {MANIFEST_SHA256[:12]}: {path}")
    manifest = json.loads(data)
    files = manifest["files"]
    found = {"patients": len({r["patient_id"] for r in files}), "slides": len(files)}
    if found != EXPECTED or {r["source"] for r in files} != {"TCGA"}:
        raise RuntimeError(f"wt_extra manifest: {found} != {EXPECTED}, or not TCGA only")
    if len({r["slide_id"] for r in files}) != len(files):
        raise RuntimeError("duplicate slide IDs in manifest")
    for row in files:
        if row["size_bytes"] <= 0 or not row["file_name"].lower().endswith(".svs"):
            raise RuntimeError(f"bad manifest row: {row['slide_id']}")
        for field in ("patient_id", "slide_id", "file_name"):
            if Path(row[field]).name != row[field] or row[field] in (".", ".."):
                raise RuntimeError(f"unsafe {field}: {row[field]!r}")
    return data, manifest


@contextlib.contextmanager
def wt_cohort():
    """Swap in this cohort's manifest and an empty A/B split for the duration; then restore."""
    check_stale = loader.stale_inputs
    swaps = [(download, "load_manifest", load_wt_manifest),
             (tile, "load_manifest", load_wt_manifest),
             (export, "load_manifest", load_wt_manifest),
             (split, "build_patient_split", lambda _files: []),
             (split, "assignment_files", lambda _manifest, _assignments: {}),
             (split, "subset_totals", lambda _assignments: []),
             (loader, "stale_inputs",
              lambda export_dir, folds_path=None, root=None: check_stale(export_dir, FOLDS, root))]
    missing = [f"{module.__name__}.{name}" for module, name, _ in swaps
               if not hasattr(module, name)]
    if missing:
        raise RuntimeError(f"data_prep changed; not found: {missing}")
    saved = [(module, name, getattr(module, name)) for module, name, _ in swaps]
    try:
        for module, name, value in swaps:
            setattr(module, name, value)
        yield
    finally:
        for module, name, value in saved:
            setattr(module, name, value)


def latest_export(root):
    """The newest export folder of this cohort (subset full) under the data folder."""
    found = sorted((root / "patches").glob("*/export/*/full_*"))
    if not found:
        raise RuntimeError(f"no export under {root / 'patches'}; run the export step first")
    return found[-1]


def step_argv(step, root, masks, out):
    """The argument list for one step's main()."""
    common = ["--root", str(root), "--subset", "full"]
    if step == "package":
        return ["--root", str(root), "--export", str(latest_export(root)), "--out", str(out),
                "--max-tiles-per-patient", str(MAX_TILES_PER_PATIENT), "--stored-only"]
    if step == "grandqc":
        return common + ["--masks", str(masks), "--sources", "TCGA"]
    if step in ("qc", "export") and not POLICY.exists():
        raise RuntimeError(f"no batch QC policy yet ({POLICY.name}): review pen candidates first")
    if step == "qc":
        return common + ["--folds", str(FOLDS), "--policy", str(POLICY),
                         "--manifest", str(MANIFEST)]
    if step == "export":
        return common + ["--folds", str(FOLDS), "--manifest", str(MANIFEST),
                         "--policy", str(POLICY)]
    common += ["--manifest", str(MANIFEST), "--sources", "TCGA"]
    return common + {"register": ["--register"], "audit": ["--audit"]}.get(step, [])


MAINS = {"download": download.main, "register": download.main, "tile": tile.main,
         "audit": tile.main, "grandqc": grandqc.main, "qc": qc.main, "export": export.main,
         "package": package.main}


def main(argv=None):
    """Run the requested steps in order; return the first non-zero exit code, else 0."""
    parser = argparse.ArgumentParser(
        description="data_prep steps for the extra IDH-wildtype patients.")
    parser.add_argument("steps", nargs="+", choices=STEPS, metavar="STEP",
                        help=f"one or more of: {', '.join(STEPS)}")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                        help="data folder (default: %(default)s)")
    parser.add_argument("--masks", type=Path, default=DEFAULT_MASKS,
                        help="GrandQC mask folder (default: %(default)s)")
    parser.add_argument("--out", type=Path, default=DEFAULT_PACKAGE,
                        help="package folder to create (default: %(default)s)")
    args, extra = parser.parse_known_args(argv)
    root, masks, out = (p.expanduser().resolve() for p in (args.root, args.masks, args.out))
    try:
        with wt_cohort():
            for step in args.steps:
                print(f"==> {step}", flush=True)
                code = MAINS[step](step_argv(step, root, masks, out) + extra)
                if code != 0:
                    print(f"{step} exited {code}; stopping", flush=True)
                    return code
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
