"""Tests for scripts/idh_mutant: the manifest builder and the pipeline wrapper.

The end-to-end test runs register, tile, audit, grandqc, qc, export and package through run.py on two
synthetic slides (tests/make_slides.py) with the frozen QC policy, as the real cohort will run.
"""
import csv
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))


def load(name, path):
    """Import a script that is not in a package."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run = load("idh_run", REPO / "scripts" / "idh_mutant" / "run.py")
maker = load("idh_make_manifest", REPO / "scripts" / "idh_mutant" / "make_manifest.py")
experiments = load("idh_make_experiments", REPO / "scripts" / "idh_mutant" / "make_experiments.py")


def test_the_pinned_manifest_holds_the_cohort_and_matches_its_fold_file():
    """66 slides of 23 TCGA patients; every patient in the fold file, single-slide ones in fold 0."""
    _, manifest = run.load_idh_manifest(run.MANIFEST)
    files = manifest["files"]
    assert len(files) == 66 and len({r["patient_id"] for r in files}) == 23
    with open(run.FOLDS, newline="", encoding="utf-8") as handle:
        folds = {r["patient_id"]: r["fold"] for r in csv.DictReader(handle)}
    counts = {}
    for row in files:
        counts[row["patient_id"]] = counts.get(row["patient_id"], 0) + 1
    assert all((folds[p] == "0") == (n == 1) for p, n in counts.items())
    assert all(r["url"].endswith(r["slide_id"]) and len(r["md5"]) == 32 for r in files)


def test_only_the_idh_manifest_is_accepted_and_everything_is_restored_afterwards():
    """The frozen manifest is refused while swapped in; data_prep is back to normal on exit."""
    original = run.download.load_manifest
    with run.idh_cohort():
        assert run.download.load_manifest is run.load_idh_manifest
        assert run.split.build_patient_split([]) == []
        with pytest.raises(RuntimeError, match="sha256"):
            run.download.load_manifest(run.download.DEFAULT_MANIFEST)
        files = run.download.load_manifest(run.MANIFEST)[1]["files"]
        chosen = run.split.select_files(files, "full", run.split.build_patient_split(files))
        assert len(chosen) == 66
    assert run.download.load_manifest is original and run.tile.load_manifest is original
    assert len(run.download.load_manifest(run.download.DEFAULT_MANIFEST)[1]["files"]) == 524


def test_the_builder_puts_single_slide_patients_in_fold_zero():
    """He et al.'s rule: one slide -> fold 0; several -> folds 1-4 in turn; no clash with the map."""
    rows = [{"patient_id": p, "file_id": f"id{i}", "file_name": f"{p}-01Z-00-DX{i}.svs",
             "file_size": "10", "md5sum": "0" * 32}
            for i, p in enumerate(["TCGA-AA-0001", "TCGA-AA-0002", "TCGA-AA-0002",
                                   "TCGA-AA-0003", "TCGA-AA-0003"])]
    added = maker.fold_rows(rows, [])
    assert [r["fold"] for r in added] == ["0", "1", "2"]
    with pytest.raises(ValueError, match="already in the fold map"):
        maker.fold_rows(rows, [{"source": "TCGA", "patient_id": "TCGA-AA-0001", "fold": "3"}])


@pytest.fixture(name="cohort")
def fixture_cohort(tmp_path, monkeypatch):  # pylint: disable=too-many-locals
    """Two synthetic slides placed in raw/, a manifest and fold file for them, pinned in run.py."""
    import make_slides  # pylint: disable=import-outside-toplevel
    root = tmp_path / "data"
    rows = []
    for i, patient in enumerate(["TCGA-ZZ-0001", "TCGA-ZZ-0002"]):
        name = f"{patient}-01Z-00-DX1.test.svs"
        made = tmp_path / "slides" / name
        made.parent.mkdir(parents=True, exist_ok=True)
        make_slides.make(made, 0.25, "mixed", seed=i + 1)
        place = root / "raw" / "TCGA" / patient / name
        place.parent.mkdir(parents=True)
        shutil.copy(made, place)
        rows.append({"patient_id": patient, "file_id": f"0000000{i}-test", "file_name": name,
                     "file_size": str(made.stat().st_size),
                     "md5sum": hashlib.md5(made.read_bytes()).hexdigest()})
    text = json.dumps(maker.manifest_for(rows, "test"), indent=2) + "\n"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(text)
    folds = tmp_path / "folds.csv"
    with open(maker.BASE_FOLDS, newline="", encoding="utf-8") as handle:
        base = list(csv.DictReader(handle))
    with open(folds, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source", "patient_id", "fold"])
        writer.writeheader()
        writer.writerows(maker.fold_rows(rows, base))
    monkeypatch.setattr(run, "MANIFEST", manifest)
    monkeypatch.setattr(run, "MANIFEST_SHA256", hashlib.sha256(text.encode()).hexdigest())
    monkeypatch.setattr(run, "EXPECTED", {"patients": 2, "slides": 2})
    monkeypatch.setattr(run, "FOLDS", folds)
    return root, tmp_path


def test_the_whole_pipeline_runs_on_a_tiny_cohort(cohort):  # pylint: disable=too-many-locals
    """register -> tile -> audit -> grandqc -> qc -> export -> package, each exiting 0."""
    root, work = cohort
    logs = ["--log-dir", str(work / "logs")]
    assert run.main(["register", "--root", str(root), *logs]) == 0
    assert run.main(["tile", "--root", str(root), "--workers", "1", *logs]) == 0
    assert run.main(["audit", "--root", str(root), *logs]) == 0
    import grandqc  # pylint: disable=import-outside-toplevel
    index = next((root / "patches").glob("*/index_full.csv"))
    with open(index, newline="", encoding="utf-8") as handle:
        indexed = list(csv.DictReader(handle))
    assert len(indexed) == 2
    masks = work / "masks"
    for row in indexed:
        width, height, mpp_x, mpp_y = grandqc.slide_geometry(root / row["h5"])
        path = grandqc.mask_path(masks, row)
        path.parent.mkdir(parents=True, exist_ok=True)
        mask = np.ones((round(height * mpp_y), round(width * mpp_x)), np.uint8)
        Image.fromarray(mask, mode="L").save(path)
    steps = ["grandqc", "qc", "export"]
    assert run.main([*steps, "--root", str(root), "--masks", str(masks), *logs]) == 0
    out = work / "package"
    assert run.main(["package", "--root", str(root), "--out", str(out), *logs]) == 0
    with open(out / "modeling_patches.csv", newline="", encoding="utf-8") as handle:
        patients = {r["patient_id"] for r in csv.DictReader(handle)}
    assert patients == {"TCGA-ZZ-0001", "TCGA-ZZ-0002"}
    settings = json.loads((out / "package_manifest.json").read_text())
    assert settings["max_tiles_per_patient"] == 1000 and settings["stored_only"] is True


def test_steps_stop_at_the_first_failure(cohort, capsys):
    """Exporting before tiling fails, and the package step after it never runs."""
    root, work = cohort
    code = run.main(["export", "package", "--root", str(root), "--log-dir", str(work / "logs")])
    assert code != 0 and "export exited" in capsys.readouterr().out


def test_each_experiment_pairs_labels_and_folds_for_the_same_patients():
    """Labels and folds list the same patients; He-rule and IDH counts are as expected."""
    files = {name: rows for name, (_, rows) in experiments.experiments(
        experiments.read(experiments.MANIFESTS / "patient_labels.csv"),
        experiments.read(experiments.MANIFESTS / "patient_folds.csv"),
        experiments.read(experiments.MANIFESTS / "he2024_split_folds.csv"),
        experiments.read(experiments.STATUS),
        maker_counts()).items()}
    ids = {name: {r["patient_id"] for r in rows} for name, rows in files.items()}
    assert ids["mgmt_labels.csv"] == ids["mgmt_cv_folds.csv"] == ids["mgmt_he_folds.csv"]
    assert ids["idh_labels.csv"] == ids["idh_cv_folds.csv"]
    assert len(ids["mgmt_labels.csv"]) == 234 + 18 and len(ids["idh_labels.csv"]) == 151 + 23
    he_added = files["mgmt_he_folds.csv"][-18:]
    counts = maker_counts()
    assert all((r["fold"] == "0") == (counts[r["patient_id"]] == 1) for r in he_added)
    status = [r["idh_status"] for r in files["idh_labels.csv"]]
    assert status.count("Mutant") == 23 and status.count("Wildtype") == 151


def maker_counts():
    """{patient: slide count} from the pinned IDH-mutant manifest."""
    counts = {}
    for row in json.loads(run.MANIFEST.read_text())["files"]:
        counts[row["patient_id"]] = counts.get(row["patient_id"], 0) + 1
    return counts
