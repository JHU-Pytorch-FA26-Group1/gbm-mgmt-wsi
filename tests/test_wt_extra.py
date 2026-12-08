"""Tests for scripts/wt_extra: the manifest builder, the experiment files and the pipeline wrapper.

The end-to-end test runs register, tile, audit, grandqc, qc, export and package through run.py on
two synthetic slides (tests/make_slides.py) with a batch QC policy made from the frozen one, as the
real batch will run.
"""
import csv
import hashlib
import importlib.util
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))


def load(name, path):
    """Import a script that is not in a package."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run = load("wt_run", REPO / "scripts" / "wt_extra" / "run.py")
maker = load("wt_make_manifest", REPO / "scripts" / "wt_extra" / "make_manifest.py")
experiments = load("wt_make_experiments", REPO / "scripts" / "wt_extra" / "make_experiments.py")


def real_inputs():
    """The real base files, the Ceccarelli table and the IDH-mutant files."""
    read, manifests = experiments.read, experiments.MANIFESTS
    idh = {n: read(experiments.IDH / n) for n in ("mgmt_labels.csv", "mgmt_cv_folds.csv",
                                                   "mgmt_he_folds.csv")}
    return (read(manifests / "patient_labels.csv"), read(manifests / "patient_folds.csv"),
            read(manifests / "he2024_split_folds.csv"), read(experiments.STATUS), idh)


def extra_counts(status, base_labels):
    """Slide counts for every Ceccarelli IDH-wildtype patient with a call outside the base: the
    first three have two slides, the rest one (a stand-in for the GDC slide list)."""
    taken = {r["patient_id"] for r in base_labels} | set(experiments.EXCLUDED)
    ids = sorted(r["patient_id"] for r in status if r["idh_status"] == "WT"
                 and r["mgmt_status"] in experiments.CALLS and r["patient_id"] not in taken)[:43]
    return {p: (2 if i < 3 else 1) for i, p in enumerate(ids)}


def test_every_experiment_pairs_labels_and_folds_and_keeps_existing_folds():
    """Same patients in each label/fold pair; 151 + 43 TCGA; existing folds unchanged; the extra
    patients spread over all five CV folds and by He et al.'s rule in the He split."""
    base_labels, base_folds, he_folds, status, idh = real_inputs()
    counts = extra_counts(status, base_labels)
    files = {n: rows for n, (_, rows) in experiments.experiments(
        base_labels, base_folds, he_folds, status, counts, idh).items()}
    ids = {n: {(r["source"], r["patient_id"]) for r in rows} for n, rows in files.items()}
    for stem in ("", "_with_idh"):
        assert ids[f"mgmt_labels{stem}.csv"] == ids[f"mgmt_cv_folds{stem}.csv"] \
            == ids[f"mgmt_he_folds{stem}.csv"]
    assert ids["team_labels_151.csv"] == ids["ceccarelli_labels_151.csv"] == ids["cv_folds_151.csv"]
    tcga = [r for r in files["mgmt_labels.csv"] if r["source"] == "TCGA"]
    assert len(tcga) == 151 + 43 and len(ids["mgmt_labels_with_idh.csv"]) == 234 + 43 + 18
    old = {(r["source"], r["patient_id"]): r["fold"] for r in base_folds}
    assert all(old[k] == r["fold"] for r in files["mgmt_cv_folds.csv"]
               if (k := (r["source"], r["patient_id"])) in old)
    added_cv = Counter(r["fold"] for r in files["mgmt_cv_folds.csv"][len(base_folds):])
    assert set(added_cv) == set(experiments.FOLDS)
    assert max(added_cv.values()) - min(added_cv.values()) <= 1
    added_he = files["mgmt_he_folds.csv"][len(he_folds):]
    assert all((r["fold"] == "0") == (counts[r["patient_id"]] == 1) for r in added_he)


def test_relabelling_changes_only_tcga_and_matches_the_known_disagreements():
    """Seven TCGA labels change (team table vs Ceccarelli); CPTAC rows are untouched."""
    base_labels, _, _, status, _ = real_inputs()
    relabelled = experiments.relabel(base_labels, status)
    changed = [(a["patient_id"], b["mgmt_status"]) for a, b in zip(base_labels, relabelled)
               if a["mgmt_status"] != b["mgmt_status"]]
    assert len(changed) == 7 and all(p.startswith("TCGA-") for p, _ in changed)
    assert [r for r in base_labels if r["source"] == "CPTAC"] == \
        [r for r in relabelled if r["source"] == "CPTAC"]


def test_patients_outside_the_wildtype_calls_or_already_labelled_are_refused():
    """An IDH-mutant patient or a base patient in the slide list stops the builder."""
    base_labels, _, _, status, _ = real_inputs()
    mutant = next(r["patient_id"] for r in status if r["idh_status"] == "Mutant")
    with pytest.raises(ValueError, match="not IDH-wildtype"):
        experiments.added_patients(status, {mutant: 1}, base_labels)
    base = next(r["patient_id"] for r in base_labels
                if r["source"] == "TCGA" and r["patient_id"] != "TCGA-19-1787")
    with pytest.raises(ValueError, match="already labelled"):
        experiments.added_patients(status, {base: 1}, base_labels)


def test_the_builder_puts_single_slide_patients_in_fold_zero():
    """He et al.'s rule: one slide -> fold 0; several -> folds 1-4 in turn; no clash with map."""
    rows = [{"patient_id": p, "file_id": f"id{i}", "file_name": f"{p}-01Z-00-DX{i}.svs",
             "file_size": "10", "md5sum": "0" * 32}
            for i, p in enumerate(["TCGA-AA-0001", "TCGA-AA-0002", "TCGA-AA-0002",
                                   "TCGA-AA-0003", "TCGA-AA-0003"])]
    assert [r["fold"] for r in maker.fold_rows(rows, [])] == ["0", "1", "2"]
    with pytest.raises(ValueError, match="already in the fold map"):
        maker.fold_rows(rows, [{"source": "TCGA", "patient_id": "TCGA-AA-0001", "fold": "3"}])


def test_an_unpinned_manifest_and_a_missing_policy_are_refused(tmp_path, monkeypatch):
    """Nothing runs before the manifest is pinned; qc and export need the batch policy."""
    monkeypatch.setattr(run, "MANIFEST_SHA256", None)
    with pytest.raises(RuntimeError, match="not pinned"):
        run.load_wt_manifest(run.MANIFEST)
    monkeypatch.setattr(run, "POLICY", tmp_path / "absent.yaml")
    for step in ("qc", "export"):
        with pytest.raises(RuntimeError, match="no batch QC policy"):
            run.step_argv(step, tmp_path, tmp_path, tmp_path)
    assert "--register" in run.step_argv("register", tmp_path, tmp_path, tmp_path)


def test_data_prep_is_restored_after_the_swap():
    """The manifest loaders and the split are swapped only inside wt_cohort()."""
    original = run.download.load_manifest
    with run.wt_cohort():
        assert run.download.load_manifest is run.load_wt_manifest
        assert run.split.build_patient_split([]) == []
    assert run.download.load_manifest is original and run.tile.load_manifest is original
    assert len(run.download.load_manifest(run.download.DEFAULT_MANIFEST)[1]["files"]) == 524


@pytest.fixture(name="cohort")
def fixture_cohort(tmp_path, monkeypatch):  # pylint: disable=too-many-locals
    """Two synthetic slides in raw/, a manifest, fold file and batch policy, pinned in run.py."""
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
    policy = yaml.safe_load((REPO / "configs" / "qc_policy.yaml").read_text())
    policy.update(version="qc-v5-wtx-test", sources=["TCGA"], pen_slides=[],
                  pen_tile_review_above=None, calibration_patients=["TCGA-ZZ-0001"])
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(yaml.safe_dump(policy, sort_keys=False))
    monkeypatch.setattr(run, "MANIFEST", manifest)
    monkeypatch.setattr(run, "MANIFEST_SHA256", hashlib.sha256(text.encode()).hexdigest())
    monkeypatch.setattr(run, "EXPECTED", {"patients": 2, "slides": 2})
    monkeypatch.setattr(run, "FOLDS", folds)
    monkeypatch.setattr(run, "POLICY", policy_path)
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
    assert list((root / "patches").glob("*/qc/qc-v5-wtx-test"))
    out = work / "package"
    assert run.main(["package", "--root", str(root), "--out", str(out), *logs]) == 0
    with open(out / "modeling_patches.csv", newline="", encoding="utf-8") as handle:
        patients = {r["patient_id"] for r in csv.DictReader(handle)}
    assert patients == {"TCGA-ZZ-0001", "TCGA-ZZ-0002"}
    settings = json.loads((out / "package_manifest.json").read_text())
    assert settings["max_tiles_per_patient"] == 1000 and settings["stored_only"] is True


def test_the_pinned_manifest_holds_the_cohort_and_matches_its_fold_file():
    """50 slides of 43 TCGA patients; every patient in the fold file, single-slide ones in fold 0;
    all of them IDH-wildtype with an MGMT call in Ceccarelli and new to the cohort."""
    _, manifest = run.load_wt_manifest(run.MANIFEST)
    files = manifest["files"]
    counts = Counter(r["patient_id"] for r in files)
    assert len(files) == 50 and len(counts) == 43
    with open(run.FOLDS, newline="", encoding="utf-8") as handle:
        folds = {r["patient_id"]: r["fold"] for r in csv.DictReader(handle)}
    assert all((folds[p] == "0") == (n == 1) for p, n in counts.items())
    base_labels, _, _, status, _ = real_inputs()
    added = experiments.added_patients(status, counts, base_labels)
    assert len(added) == 42 and "TCGA-26-5133" not in added


combine = load("wt_combine", REPO / "scripts" / "wt_extra" / "combine.py")
MODEL_FIELDS = ["source", "patient_id", "slide_id", "fold", "patch_id", "pixel_sha256"]


def fake_package(folder, patients, **settings):
    """A package folder whose lists and manifest pass loader.package_problems: two tiles for each
    (source, patient_id, fold) in `patients`."""
    folder.mkdir(parents=True)
    tiles = [{"source": s, "patient_id": p, "slide_id": f"{p}-slide", "fold": f,
              "patch_id": f"{p}_{i}", "pixel_sha256": "0" * 64}
             for s, p, f in patients for i in range(2)]
    with (folder / "modeling_patches.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MODEL_FIELDS)
        writer.writeheader()
        writer.writerows(tiles)
    with (folder / "patient_index.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source", "patient_id", "fold", "model_tiles"])
        writer.writeheader()
        writer.writerows({"source": s, "patient_id": p, "fold": f, "model_tiles": 2}
                         for s, p, f in patients)
    files = {name: {"bytes": (folder / name).stat().st_size,
                    "sha256": hashlib.sha256((folder / name).read_bytes()).hexdigest()}
             for name in ("modeling_patches.csv", "patient_index.csv")}
    manifest = {"kind": "package", "complete": True, "subset": folder.name,
                "tiling_version": "tiling-v7", "config_sha256": "c" * 64, "code_version": 7,
                "policy_version": "qc-v5", "policy_sha256": "p" * 64, "folds_sha256": "f" * 64,
                "max_tiles_per_patient": 1000, "stored_only": True, "files": files, **settings}
    (folder / "package_manifest.json").write_text(json.dumps(manifest))
    return folder


def write_folds(path, rows):
    """A fold map of (source, patient_id, fold) rows."""
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source", "patient_id", "fold"])
        writer.writeheader()
        writer.writerows({"source": s, "patient_id": p, "fold": f} for s, p, f in rows)
    return path


@pytest.fixture(name="parts")
def fixture_parts(tmp_path):
    """Parts A (TCGA), B (CPTAC) and WTX (made under another policy and fold file, with one excluded
    patient), and the final fold map, in which TCGA-XX-0003 has moved from fold 0 to fold 2."""
    packages = tmp_path / "packages"
    fake_package(packages / "A", [("TCGA", "TCGA-XX-0001", "0"), ("TCGA", "TCGA-XX-0002", "1")])
    fake_package(packages / "B", [("CPTAC", "C3L-00001", "external")])
    fake_package(packages / "WTX", [("TCGA", "TCGA-XX-0003", "0"), ("TCGA", "TCGA-XX-0009", "0")],
                 policy_version="qc-v5-wtx", policy_sha256="w" * 64, folds_sha256="g" * 64)
    folds = write_folds(tmp_path / "folds.csv", [
        ("TCGA", "TCGA-XX-0001", "0"), ("TCGA", "TCGA-XX-0002", "1"),
        ("CPTAC", "C3L-00001", "external"), ("TCGA", "TCGA-XX-0003", "2")])
    args = ["--parts", *(f"{n}={packages / n}" for n in ("A", "B", "WTX")),
            "--out", str(packages / "ABW"), "--folds", str(folds),
            "--log-dir", str(tmp_path / "logs")]
    return packages, folds, args


def test_the_join_drops_the_excluded_patient_and_takes_folds_from_the_fold_map(parts):
    """Every kept tile, the fold map's folds, each part's own policy recorded, and a folder the
    loader accepts as it is."""
    packages, folds, args = parts
    assert combine.main(args, excluded={"TCGA-XX-0009"}) == 0
    out = packages / "ABW"
    assert combine.loader.folder_problems(out) == []
    tiles = combine.loader.load_modeling(out)
    assert len(tiles) == 8 and "TCGA-XX-0009" not in set(tiles["patient_id"])
    assert dict(zip(tiles["patient_id"], tiles["fold"]))["TCGA-XX-0003"] == "2"
    assert set(tiles["part_dir"]) == {"../A", "../B", "../WTX"}
    index = {r["patient_id"]: r for r in csv.DictReader((out / "patient_index.csv").open())}
    assert set(index) == {"TCGA-XX-0001", "TCGA-XX-0002", "C3L-00001", "TCGA-XX-0003"}
    assert index["TCGA-XX-0003"]["fold"] == "2" and index["TCGA-XX-0003"]["part"] == "WTX"
    settings = json.loads((out / "combined_settings.json").read_text())
    assert settings["parts"]["WTX"]["policy_sha256"] == "w" * 64
    assert settings["parts"]["A"]["policy_sha256"] == "p" * 64
    assert settings["folds_sha256"] == hashlib.sha256(folds.read_bytes()).hexdigest()
    assert settings["counts"] == {"tiles": 8, "excluded_tiles": 2, "patients": 4}
    assert settings["excluded_patients"] == ["TCGA-XX-0009"]


@pytest.mark.parametrize("change", ["tiling", "overlap", "no_fold", "not_in_a_part",
                                    "excluded_in_fold_map", "out_exists"])
def test_a_join_that_would_mislead_is_refused(parts, change):
    """Other tiling, a patient in two parts, a packaged patient with no fold, a fold-map patient in
    no part, an excluded patient with a fold, or an existing output folder: exit 2, nothing written
    (the existing folder left as it was)."""
    packages, folds, args = parts
    excluded = {"TCGA-XX-0009"}
    if change == "tiling":
        path = packages / "B" / "package_manifest.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "tiling_version": "tiling-v6"}))
    elif change == "overlap":
        fake_package(packages / "C", [("TCGA", "TCGA-XX-0001", "0")])
        args = [*args[:4], f"C={packages / 'C'}", *args[4:]]
    elif change == "no_fold":
        excluded = set()
    elif change == "not_in_a_part":
        rows = list(csv.reader(folds.open()))[1:] + [["TCGA", "TCGA-XX-0004", "3"]]
        write_folds(folds, rows)
    elif change == "excluded_in_fold_map":
        rows = list(csv.reader(folds.open()))[1:] + [["TCGA", "TCGA-XX-0009", "3"]]
        write_folds(folds, rows)
    else:
        (packages / "ABW").mkdir()
    assert combine.main(args, excluded=excluded) == 2
    assert not (packages / "ABW").exists() or not any((packages / "ABW").iterdir())


def test_the_batch_exclusion_is_the_g_cimp_patient():
    """The default exclusion list is make_experiments.EXCLUDED."""
    assert combine.batch_exclusions() == {"TCGA-26-5133"}
