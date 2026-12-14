"""Join packages A, B and the extra IDH-wildtype batch (WTX) into one model input.

    python scripts/wt_extra/combine.py

data_prep/combine.py refuses this join: WTX was made under its own QC policy (qc-v5-wtx, the
frozen cutoffs plus this batch's pen list) and its own fold file, so its policy and fold hashes
differ from A's and B's. This script joins them anyway, with the same checks for everything
else, and writes the same folder layout (modeling_patches.csv with `part` and `part_dir`,
patient_index.csv with `part`, combined_settings.json), so loader.load_modeling, loader.TileReader
and training read it unchanged. What differs from data_prep/combine.py:

  - the parts must share tiling version, tiling config, code version and per-patient cap; each
    part's own QC policy and fold-file hashes are recorded under `parts` instead of being required
    to match;
  - EXCLUDED patients (make_experiments.py: in the batch, but given no label) are dropped from
    both lists;
  - every remaining patient must be in --folds (default manifests/wt_extra/mgmt_cv_folds.csv), and
    every patient of --folds must be in a part; the `fold` column of both lists is rewritten from
    --folds, so the folder agrees with the fold map that training reads.

No tiles are copied: keep the part folders where they are relative to --out (by default all in
~/Coding/WSI/packages). Exit codes: 0 = combined, 2 = setup problem.
"""
import argparse
import csv
import importlib.util
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "data_prep"))

import loader  # noqa: E402  pylint: disable=wrong-import-position
from common import read_folds, read_rows, sha256_file, write_rows  # noqa: E402  pylint: disable=wrong-import-position
from download import DEFAULT_LOG_DIR, setup_logging, write_json  # noqa: E402  pylint: disable=wrong-import-position

PACKAGES = Path("~/Coding/WSI/packages")
DEFAULT_PARTS = [f"A={PACKAGES / 'A_qc-v5_cap1000'}", f"B={PACKAGES / 'B_qc-v5_cap1000'}",
                 f"WTX={PACKAGES / 'WTX_qc-v5_cap1000'}"]
DEFAULT_OUT = PACKAGES / "ABW_qc-v5_cap1000"
DEFAULT_FOLDS = REPO_ROOT / "manifests" / "wt_extra" / "mgmt_cv_folds.csv"
SHARED = ("tiling_version", "config_sha256", "code_version", "max_tiles_per_patient", "stored_only")
PER_PART = ("subset", "policy_version", "policy_sha256", "folds_sha256")

log = logging.getLogger("combine_wt_extra")


def batch_exclusions():
    """make_experiments.EXCLUDED: patients in the batch that get no label."""
    spec = importlib.util.spec_from_file_location(
        "wt_extra_make_experiments", Path(__file__).resolve().parent / "make_experiments.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return set(module.EXCLUDED)


def parse_args(argv=None):
    """Parse command-line options; pass `argv` as a list to test without a shell."""
    parser = argparse.ArgumentParser(description="Join A, B and WTX into one model input.")
    parser.add_argument("--parts", nargs="+", default=DEFAULT_PARTS, metavar="NAME=FOLDER",
                        help="packages to join, each as name=folder (default: A, B, WTX)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="new folder for the combination (default: %(default)s)")
    parser.add_argument("--folds", type=Path, default=DEFAULT_FOLDS,
                        help="fold map the combination must match (default: %(default)s)")
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR,
                        help="folder for run .log files (default: %(default)s)")
    return parser.parse_args(argv)


def read_parts(specs):
    """{name: (folder, package manifest)} for name=folder specs; raises on a damaged part."""
    parts = {}
    for spec in specs:
        name, _, folder = spec.partition("=")
        if not name or not folder or name in parts:
            raise RuntimeError(f"use distinct name=folder pairs: {spec}")
        folder = Path(folder).expanduser().resolve()
        if loader.folder_kind(folder) != "package":
            raise RuntimeError(f"{name}: not a package folder: {folder}")
        problems = loader.package_problems(folder)
        if problems:
            raise RuntimeError(f"{name}: {'; '.join(problems[:3])}")
        manifest = json.loads((folder / loader.PACKAGE_MANIFEST).read_text())
        if not manifest["complete"]:
            raise RuntimeError(f"{name}: incomplete package")
        with (folder / "modeling_patches.csv").open(newline="") as handle:
            columns = next(csv.reader(handle))
        parts[name] = (folder, manifest, columns)
    _, first, first_columns = next(iter(parts.values()))
    for name, (_, manifest, columns) in parts.items():
        differ = [k for k in SHARED if manifest.get(k) != first.get(k)]
        if differ:
            raise RuntimeError(f"{name} differs from the other parts in {differ}")
        if columns != first_columns:
            raise RuntimeError(f"{name}: modeling_patches.csv has other columns")
    return {name: (folder, manifest) for name, (folder, manifest, _) in parts.items()}


def owners(parts, folds, excluded):
    """({(source, patient): part}, patient_index rows by part), excluded patients dropped; raises on
    overlap, a patient missing from the fold map, an excluded patient in it, or a fold-map patient
    in no part."""
    owner, indexes = {}, {}
    for name, (folder, _) in parts.items():
        indexes[name] = []
        for row in read_rows(folder / "patient_index.csv"):
            key = (row["source"], row["patient_id"])
            if key in owner:
                raise RuntimeError(f"{key[1]} is in {owner[key]} and {name}")
            owner[key] = name
            if key[1] not in excluded:
                indexes[name].append({**row, "fold": folds.get(key, ""), "part": name})
    flagged = sorted(p for (_, p) in folds if p in excluded)
    if flagged:
        raise RuntimeError(f"excluded patients in the fold map: {flagged}")
    unfolded = sorted(p for (s, p) in owner if p not in excluded and (s, p) not in folds)
    if unfolded:
        raise RuntimeError(f"{len(unfolded)} packaged patients have no fold, e.g. {unfolded[:3]}")
    missing = sorted(p for (s, p) in folds if (s, p) not in owner)
    if missing:
        raise RuntimeError(f"{len(missing)} fold-map patients in no part, e.g. {missing[:3]}")
    return {k: v for k, v in owner.items() if k[1] not in excluded}, indexes


def write_modeling(parts, out, folds, excluded):
    """Write out/modeling_patches.csv from every part; returns (tiles kept, tiles dropped)."""
    kept = dropped = 0
    with (out / "modeling_patches.csv").open("w", newline="") as target:
        writer = None
        for name, (folder, _) in parts.items():
            extra = {"part": name, "part_dir": os.path.relpath(folder, out)}
            with (folder / "modeling_patches.csv").open(newline="") as handle:
                reader = csv.DictReader(handle)
                if writer is None:
                    writer = csv.DictWriter(target, fieldnames=[*reader.fieldnames, *extra])
                    writer.writeheader()
                for row in reader:
                    if row["patient_id"] in excluded:
                        dropped += 1
                        continue
                    writer.writerow({**row, "fold": folds[(row["source"], row["patient_id"])],
                                     **extra})
                    kept += 1
    return kept, dropped


def main(argv=None, excluded=None):
    """Check and join the parts. Returns the process exit code."""
    args = parse_args(argv)
    excluded = batch_exclusions() if excluded is None else set(excluded)
    out = args.out.expanduser().resolve()
    log_path = setup_logging(log, args.log_dir.expanduser().resolve(), "combine_wt_extra")
    log.info("Command: %s", " ".join(sys.argv))
    try:
        parts = read_parts(args.parts)
        folds_path = args.folds.expanduser().resolve()
        folds = read_folds(folds_path)
        owner, indexes = owners(parts, folds, excluded)
        if out.exists():
            raise RuntimeError(f"output folder already exists: {out}")
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        log.error("%s", error)
        return 2

    out.mkdir(parents=True)
    n_tiles, n_dropped = write_modeling(parts, out, folds, excluded)
    write_rows(out / "patient_index.csv", [row for rows in indexes.values() for row in rows])
    first = next(iter(parts.values()))[1]
    write_json(out / loader.COMBINED_SETTINGS, {
        "kind": "combined", "complete": True, "missing_patients": [], "incomplete_parts": [],
        **{k: first.get(k) for k in SHARED},
        "folds_csv": os.path.relpath(folds_path, REPO_ROOT),
        "folds_sha256": sha256_file(folds_path),
        "excluded_patients": sorted(excluded),
        "parts": {name: {"path": os.path.relpath(folder, out), **{k: m.get(k) for k in PER_PART},
                         "manifest_sha256": sha256_file(folder / loader.PACKAGE_MANIFEST),
                         "modeling_sha256": m["files"]["modeling_patches.csv"]["sha256"]}
                  for name, (folder, m) in parts.items()},
        "counts": {"tiles": n_tiles, "excluded_tiles": n_dropped, "patients": len(owner)},
        "modeling_sha256": sha256_file(out / "modeling_patches.csv"),
        "created_at_utc": datetime.now(timezone.utc).isoformat()})
    log.info("Combined %d parts: %d tiles, %d patients (%d tiles of %s left out) into %s | log %s",
             len(parts), n_tiles, len(owner), n_dropped, ", ".join(sorted(excluded)), out, log_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
