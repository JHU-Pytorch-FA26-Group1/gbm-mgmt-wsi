"""Regression tests for the linear classifiers on frozen embeddings (training/probe.py) and the
stratified patient bootstrap (metrics.bootstrap_interval), on synthetic embeddings with a known
label signal and a known site effect."""
import json

import numpy as np
import pandas as pd
import pytest

from training import metrics, probe, run

sha256_file = probe.sha256_file

WIDTH = 6


def synthetic(folder, signal=2.0, site_shift=3.0, seed=0):  # pylint: disable=too-many-locals
    """An embeddings folder: 50 TCGA patients over 5 folds and two sites (02, 06), 10 CPTAC
    patients, 8 tiles each. Feature 0 carries the label; feature 1 carries the site."""
    rng = np.random.default_rng(seed)
    rows, vectors, labels, folds = [], [], {}, []
    patients = [("TCGA", f"TCGA-{'02' if i % 2 else '06'}-{i:04d}", str(i % 5)) for i in range(50)]
    patients += [("CPTAC", f"C3L-{i:05d}", "external") for i in range(10)]
    for number, (source, patient, fold) in enumerate(patients):
        label = int(rng.random() < 0.5) if number not in (0, 1, 50, 51) else number % 2
        labels[patient] = label
        folds.append((source, patient, fold))
        site = 1.0 if "-06-" in patient else 0.0
        for tile in range(8):
            vector = rng.normal(size=WIDTH)
            vector[0] += signal * label
            vector[1] += site_shift * site
            vectors.append(vector)
            rows.append({"source": source, "patient_id": patient, "slide_id": f"{patient}-s",
                         "patch_id": f"{patient}-{tile}"})
    folder.mkdir(parents=True)
    np.save(folder / "embeddings.npy", np.array(vectors, dtype=np.float16))
    pd.DataFrame(rows).to_csv(folder / "tiles.csv", index=False)
    (folder / "record.json").write_text(json.dumps({
        "embeddings_sha256": sha256_file(folder / "embeddings.npy"),
        "tiles_csv_sha256": sha256_file(folder / "tiles.csv")}))
    folds_csv = folder.parent / "folds.csv"
    folds_csv.write_text("source,patient_id,fold\n"
                         + "".join(f"{s},{p},{f}\n" for s, p, f in folds))
    return labels, folds_csv


# --- bootstrap ----------------------------------------------------------------------------------

def test_the_bootstrap_interval_brackets_the_estimate_and_repeats_with_the_seed():
    """A noisy score gives an interval around its AUROC; the same seed gives the same interval."""
    rng = np.random.default_rng(1)
    labels = np.array([1] * 30 + [0] * 40)
    scores = labels + rng.normal(scale=1.0, size=70)
    value, low, high = metrics.bootstrap_interval(labels, scores, resamples=500)
    assert low < value < high and 0.5 < value < 1
    assert metrics.bootstrap_interval(labels, scores, resamples=500) == (value, low, high)
    assert metrics.bootstrap_interval(labels, labels.astype(float), resamples=200) == (1, 1, 1)


def test_a_paired_difference_of_a_score_with_itself_is_zero():
    """The same patients are drawn for both scores, so identical scores differ by exactly 0."""
    labels = np.array([1, 0, 1, 0, 1, 0])
    scores = np.array([0.9, 0.1, 0.4, 0.6, 0.7, 0.2])
    assert metrics.bootstrap_interval(labels, scores, scores, resamples=200) == (0, 0, 0)
    with pytest.raises(ValueError, match="both classes"):
        metrics.bootstrap_interval([1, 1], [0.2, 0.3])


# --- pieces -------------------------------------------------------------------------------------

def two_sites(rows=400, seed=0):
    """Features where site b is shifted, stretched and has its first two features correlated."""
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(rows, 3)).astype(np.float32)
    b = np.arange(rows) >= rows // 2
    stretch = np.array([[2, 1.5, 0], [0, 1, 0], [0, 0, 3]], np.float32)
    features[b] = features[b] @ stretch + [5, -3, 9]
    return features, np.where(b, "b", "a")


def test_site_standardization_centres_and_scales_each_site():
    """After standardizing, every site has mean 0 and spread 1 in every feature."""
    features, sites = two_sites()
    out = probe.site_transform("standardize", features, sites)(features, sites)
    for site in ("a", "b"):
        assert np.allclose(out[sites == site].mean(axis=0), 0, atol=1e-5)
        assert np.allclose(out[sites == site].std(axis=0), 1, atol=1e-5)


def test_coral_gives_every_site_the_same_mean_and_covariance():
    """CORAL: after the map the sites share a mean and (up to shrinkage) a covariance, which
    before it differed by several units."""
    features, sites = two_sites(rows=4000)
    out = probe.site_transform("coral", features, sites)(features, sites)
    a, b = out[sites == "a"], out[sites == "b"]
    assert np.allclose(a.mean(axis=0), b.mean(axis=0), atol=1e-4)
    assert np.abs(probe.covariance(a) - probe.covariance(b)).max() < 0.1
    before = probe.covariance(features[sites == "a"]) - probe.covariance(features[sites == "b"])
    assert np.abs(before).max() > 2


def test_projection_removes_the_site_mean_difference_and_needs_no_site_to_apply():
    """After projecting, the two TCGA sites share a mean; the map ignores the sites given."""
    features, sites = two_sites()
    transform = probe.site_transform("project", features, sites)
    out = transform(features, sites)
    assert np.allclose(out[sites == "a"].mean(axis=0), out[sites == "b"].mean(axis=0), atol=1e-4)
    assert np.allclose(transform(features, np.full(len(sites), "x")), out)
    with pytest.raises(ValueError, match="two TCGA sites"):
        probe.site_transform("project", features, np.full(len(sites), "CPTAC"))


def test_patient_means_average_each_patients_tiles():
    """Tiles out of order still average into their own patient's row."""
    features = np.array([[1.0, 0], [3, 0], [10, 2], [20, 4]])
    ids, means = probe.patient_means(features, np.array(["b", "a", "b", "a"]))
    assert list(ids) == ["a", "b"] and np.allclose(means, [[11.5, 2], [5.5, 1]])


def test_site_balancing_halves_each_site_between_classes_and_drops_one_class_sites():
    """Site x has 3 methylated and 1 unmethylated; site y has only methylated, so it gets 0."""
    labels = [1, 1, 1, 0, 1, 1]
    sites = ["x", "x", "x", "x", "y", "y"]
    w = probe.weights(labels, sites, "balance")
    assert w[:3].sum() == pytest.approx(w[3]) and (w[4:] == 0).all()
    plain = probe.weights(labels, sites, "none")
    assert plain[np.array(labels) == 1].sum() == pytest.approx(plain[np.array(labels) == 0].sum())


# --- whole runs ---------------------------------------------------------------------------------

def test_a_probe_finds_a_planted_signal_and_writes_every_table(tmp_path):
    """Feature 0 carries the label, so every configuration should rank patients well."""
    labels, folds_csv = synthetic(tmp_path / "emb")
    results = probe.run(tmp_path / "emb", tmp_path / "out", folds_csv=folds_csv, labels=labels,
                        tile_fit_per_patient=4, resamples=200)
    assert len(results) == 3 * 3   # patient_mean, tile he_weighted, tile mean; 3 options
    assert (results["pooled_auroc"] > 0.8).all() and (results["cptac_auroc"] > 0.8).all()
    assert (results["low"] <= results["pooled_auroc"]).all()
    predictions = pd.read_csv(tmp_path / "out" / "predictions.csv", dtype={"fold": str})
    one = predictions[(predictions["classifier"] == "patient_mean")
                      & (predictions["site_option"] == "none")]
    assert sorted(one.loc[one["fold"] != "final", "patient_id"]) == sorted(
        p for p in labels if p.startswith("TCGA"))
    assert sorted(one.loc[one["fold"] == "final", "patient_id"]) == sorted(
        p for p in labels if p.startswith("C3L"))
    paired = pd.read_csv(tmp_path / "out" / "paired.csv")
    base = paired[(paired["classifier"] == "patient_mean") & (paired["site_option"] == "none")]
    assert base["minus_baseline"].iloc[0] == 0
    record = json.loads((tmp_path / "out" / "record.json").read_text())
    assert record["folds_run"] == ["0", "1", "2", "3", "4"] and record["final"] is True


def test_with_no_signal_the_probe_stays_near_chance(tmp_path):
    """No label signal: the pooled AUROC interval should include 0.5."""
    labels, folds_csv = synthetic(tmp_path / "emb", signal=0.0)
    results = probe.run(tmp_path / "emb", tmp_path / "out", folds_csv=folds_csv, labels=labels,
                        classifiers=["patient_mean"], site_options=["none"], final=False,
                        resamples=300)
    row = results.iloc[0]
    assert row["low"] < 0.5 < row["high"]


def test_the_site_diagnostic_sees_the_site_until_it_is_standardized_away(tmp_path):
    """Feature 1 marks the site: predictable from raw features, near chance after standardizing."""
    synthetic(tmp_path / "emb", signal=0.0, site_shift=3.0)
    from training import embed  # pylint: disable=import-outside-toplevel
    features, tiles = embed.load(tmp_path / "emb")
    result = probe.site_diagnostic(features, tiles)
    accuracy = result["balanced_accuracy"]
    assert result["sites"] == 2 and result["chance"] == 0.5 and result["patients"] == 50
    assert set(accuracy) == {"none", "standardize", "coral", "project"}
    assert accuracy["none"] > 0.9
    assert all(accuracy[option] < 0.75 for option in ("standardize", "coral", "project"))


def test_the_command_runs_one_fold_with_a_given_fold_file(tmp_path, monkeypatch, capsys):
    """--fold and --folds-csv reach the run; the table prints."""
    labels, folds_csv = synthetic(tmp_path / "emb")
    monkeypatch.setattr(probe, "labels_from_config", lambda *_, **__: (labels, folds_csv))
    code = run.main(["probe", "--embeddings", str(tmp_path / "emb"), "--out", str(tmp_path / "o"),
                     "--fold", "0", "--no-final", "--classifiers", "patient_mean",
                     "--site-options", "none", "--resamples", "100"])
    assert code == 0 and "pooled_auroc" in capsys.readouterr().out
    record = json.loads((tmp_path / "o" / "record.json").read_text())
    assert record["folds_run"] == ["0"] and record["final"] is False


def test_a_tile_list_keeps_only_listed_tiles_and_records_what_dropped(tmp_path):
    """IDs from a CSV's patch_id column and a gzipped text list are joined; a patient with no
    listed tile drops out and is named in the record."""
    import gzip  # pylint: disable=import-outside-toplevel
    labels, folds_csv = synthetic(tmp_path / "emb")
    tiles = pd.read_csv(tmp_path / "emb" / "tiles.csv")
    listed = tiles[~tiles["patient_id"].isin(["TCGA-06-0002", "C3L-00005"])
                   & tiles["patch_id"].str[-1].isin(list("0123"))]["patch_id"]
    half = len(listed) // 2
    pd.DataFrame({"patch_id": listed[:half], "other": 1}).to_csv(tmp_path / "a.csv", index=False)
    with gzip.open(tmp_path / "b.txt.gz", "wt") as handle:
        handle.write("\n".join(listed[half:]) + "\n")
    probe.run(tmp_path / "emb", tmp_path / "o", folds_csv=folds_csv, labels=labels,
              folds_to_run=["0"], classifiers=["patient_mean"], site_options=["none"],
              resamples=50, tile_lists=[tmp_path / "a.csv", tmp_path / "b.txt.gz"])
    facts = json.loads((tmp_path / "o" / "record.json").read_text())["tile_list"]
    assert facts["tiles_before"] == 480 and facts["tiles_kept"] == len(listed) == 232
    assert facts["patients_dropped"] == ["C3L-00005", "TCGA-06-0002"]
    assert set(facts["tile_lists"]) == {str(tmp_path / "a.csv"), str(tmp_path / "b.txt.gz")}
    predicted = pd.read_csv(tmp_path / "o" / "predictions.csv")
    assert not predicted["patient_id"].isin(["C3L-00005", "TCGA-06-0002"]).any()
    (tmp_path / "none.txt").write_text("nothing\n")
    with pytest.raises(ValueError, match="no embedded tile"):
        probe.run(tmp_path / "emb", tmp_path / "o2", folds_csv=folds_csv, labels=labels,
                  tile_lists=[tmp_path / "none.txt"])


def test_the_command_passes_a_labels_file_and_tile_lists(tmp_path, monkeypatch):
    """--labels-csv reaches labels_from_config; --tile-list reaches the run."""
    labels, folds_csv = synthetic(tmp_path / "emb")
    seen = {}

    def fake_labels(labels_csv=None, **_):
        seen["labels_csv"] = labels_csv
        return labels, folds_csv
    monkeypatch.setattr(probe, "labels_from_config", fake_labels)
    (tmp_path / "list.txt").write_text("\n".join(f"TCGA-02-{i:04d}-0" for i in range(1, 50, 2)))
    code = run.main(["probe", "--embeddings", str(tmp_path / "emb"), "--out", str(tmp_path / "o"),
                     "--fold", "0", "--no-final", "--classifiers", "patient_mean",
                     "--site-options", "none", "--resamples", "50",
                     "--labels-csv", str(tmp_path / "shuffled.csv"),
                     "--tile-list", str(tmp_path / "list.txt")])
    assert code == 0
    assert seen["labels_csv"] == tmp_path / "shuffled.csv"
    record = json.loads((tmp_path / "o" / "record.json").read_text())
    assert record["tile_list"]["tiles_kept"] == 25
    assert "skipped" in json.loads((tmp_path / "o" / "site_diagnostic.json").read_text())


# --- tile split (leak demonstration) ------------------------------------------------------------

def test_the_tile_split_puts_every_tile_in_one_part_and_every_patient_in_all_three():
    """6:2:2 of the tiles, no tile twice, seeded."""
    train, validation, test = probe.tile_parts(1000, seed=3)
    assert (len(train), len(validation), len(test)) == (600, 200, 200)
    assert len(np.unique(np.concatenate([train, validation, test]))) == 1000
    assert all((a == b).all() for a, b in zip(probe.tile_parts(1000, 3), (train, validation, test)))


def leaky(folder, seed=0, slides=1):
    """Embeddings with no label signal but a strong per-patient signature: 40 TCGA patients,
    30 tiles each over `slides` slides, every patient's tiles sharing a random offset."""
    rng = np.random.default_rng(seed)
    rows, vectors, labels, folds = [], [], {}, []
    for i in range(40):
        patient = f"TCGA-{'02' if i % 2 else '06'}-{i:04d}"
        labels[patient] = i % 4 < 2
        folds.append(("TCGA", patient, str(i % 5)))
        offset = rng.normal(scale=3.0, size=64)
        for tile in range(30):
            vectors.append(offset + rng.normal(size=64))
            rows.append({"source": "TCGA", "patient_id": patient,
                         "slide_id": f"{patient}-s{tile % slides}",
                         "patch_id": f"{patient}-{tile}"})
    labels = {p: int(v) for p, v in labels.items()}
    folder.mkdir(parents=True)
    np.save(folder / "embeddings.npy", np.array(vectors, dtype=np.float16))
    pd.DataFrame(rows).to_csv(folder / "tiles.csv", index=False)
    (folder / "record.json").write_text(json.dumps({
        "embeddings_sha256": sha256_file(folder / "embeddings.npy"),
        "tiles_csv_sha256": sha256_file(folder / "tiles.csv")}))
    folds_csv = folder.parent / "folds.csv"
    folds_csv.write_text("source,patient_id,fold\n"
                         + "".join(f"{s},{p},{f}\n" for s, p, f in folds))
    return labels, folds_csv


def test_a_tile_split_scores_patient_identity_that_a_patient_split_does_not(tmp_path):
    """With no label signal, only patient signatures: the tile split scores near 1, cross-
    validation by patient stays near chance."""
    labels, folds_csv = leaky(tmp_path / "emb")
    leak = probe.run_tile_split(tmp_path / "emb", tmp_path / "tiles", folds_csv=folds_csv,
                                labels=labels, folds_to_run=["0"], site_options=["none"],
                                tile_fit_per_patient=30, resamples=100)
    assert set(leak["aggregation"]) == {"he_weighted", "mean"}
    assert (leak["tile_auroc"] > 0.9).all() and (leak["all_auroc"] > 0.95).all()
    assert (leak["fold_0_patients"] == 8).all()
    record = json.loads((tmp_path / "tiles" / "record.json").read_text())
    assert record["tiles"] == {"training": 720, "validation": 240, "test": 240}
    assert record["patients_missing_from"] == {"training": [], "validation": [], "test": []}
    clean = probe.run(tmp_path / "emb", tmp_path / "patients", folds_csv=folds_csv,
                      labels=labels, final=False, classifiers=["tile"], site_options=["none"],
                      tile_fit_per_patient=30, resamples=100)
    assert (clean["pooled_auroc"] < 0.8).all()


def test_the_command_runs_the_tile_split(tmp_path, monkeypatch, capsys):
    """--split tiles reaches run_tile_split; the fold columns print."""
    labels, folds_csv = leaky(tmp_path / "emb")
    monkeypatch.setattr(probe, "labels_from_config", lambda *_, **__: (labels, folds_csv))
    code = run.main(["probe", "--embeddings", str(tmp_path / "emb"), "--out", str(tmp_path / "o"),
                     "--split", "tiles", "--fold", "0", "--site-options", "none",
                     "--resamples", "50"])
    printed = capsys.readouterr().out
    assert code == 0 and "tile_auroc" in printed and "fold_0_auroc" in printed


def test_the_slide_split_keeps_each_slide_whole():
    """Every slide's rows land in one part; 6:2:2 of the slides."""
    slides = np.repeat([f"s{i}" for i in range(10)], 7)
    parts = probe.slide_parts(slides, seed=1)
    assert [len(set(slides[part])) for part in parts] == [6, 2, 2]
    assert sorted(np.concatenate(parts)) == list(range(70))
    assert not set(slides[parts[0]]) & set(slides[parts[2]])


def test_a_held_out_fold_stays_out_of_the_split_and_scores_like_a_patient_split(tmp_path):
    """Fold 0 never enters training: the internal test scores the patient signatures, the
    held-out patients see none of their own and get no help from them."""
    labels, folds_csv = leaky(tmp_path / "emb")
    result = probe.run_tile_split(tmp_path / "emb", tmp_path / "o", folds_csv=folds_csv,
                                  labels=labels, site_options=["none"], tile_fit_per_patient=30,
                                  resamples=100, hold_out="0")
    assert (result["all_auroc"] > 0.95).all() and (result["held_out_patients"] == 8).all()
    assert (result["held_out_auroc"] < result["all_auroc"]).all()
    record = json.loads((tmp_path / "o" / "record.json").read_text())
    assert record["hold_out"] == "0" and record["held_out_tiles"] == 240
    assert record["patients"] == 32
    assert sum(record["tiles"].values()) == 960
    predicted = pd.read_csv(tmp_path / "o" / "predictions.csv", dtype={"fold": str})
    assert set(predicted.loc[predicted["part"] == "held_out", "fold"]) == {"0"}
    assert "0" not in set(predicted.loc[predicted["part"] == "test", "fold"])


def test_a_slide_split_leaks_through_a_patients_other_slides(tmp_path):
    """Two slides per patient: whole slides split, yet a patient's other slide in training
    still gives the signature away."""
    labels, folds_csv = leaky(tmp_path / "emb", slides=2)
    result = probe.run_tile_split(tmp_path / "emb", tmp_path / "o", folds_csv=folds_csv,
                                  labels=labels, site_options=["none"], tile_fit_per_patient=30,
                                  resamples=100, unit="slides")
    record = json.loads((tmp_path / "o" / "record.json").read_text())
    assert record["split"] == "slides" and record["patients_in_test_and_training"] > 0
    assert (result["all_auroc"] > 0.8).all()


def test_hold_out_without_a_leaky_split_is_refused(tmp_path, monkeypatch, capsys):
    """--hold-out only means something with --split tiles or slides."""
    labels, folds_csv = leaky(tmp_path / "emb")
    monkeypatch.setattr(probe, "labels_from_config", lambda *_, **__: (labels, folds_csv))
    code = run.main(["probe", "--embeddings", str(tmp_path / "emb"), "--out", str(tmp_path / "o"),
                     "--hold-out", "0"])
    assert code == 2 and "--hold-out" in capsys.readouterr().err


# --- several embedding folders and other labels -------------------------------------------------

def split_folder(source, first, second, first_patients):
    """Write `source`'s tiles as two embedding folders: `first_patients` in `first`, the rest in
    `second`, each with its own record."""
    vectors = np.load(source / "embeddings.npy")
    tiles = pd.read_csv(source / "tiles.csv", dtype=str)
    mask = tiles["patient_id"].isin(first_patients).to_numpy()
    for folder, keep in ((first, mask), (second, ~mask)):
        folder.mkdir(parents=True)
        np.save(folder / "embeddings.npy", vectors[keep])
        tiles[keep].to_csv(folder / "tiles.csv", index=False)
        (folder / "record.json").write_text(json.dumps({
            "model": "test", "width": WIDTH,
            "embeddings_sha256": sha256_file(folder / "embeddings.npy"),
            "tiles_csv_sha256": sha256_file(folder / "tiles.csv")}))


def test_two_embedding_folders_give_the_same_result_as_one(tmp_path):
    """Joining the folders reproduces the single-folder run exactly, and the record lists both."""
    labels, folds_csv = synthetic(tmp_path / "emb")
    split_folder(tmp_path / "emb", tmp_path / "a", tmp_path / "b",
                 [f"TCGA-{'02' if i % 2 else '06'}-{i:04d}" for i in range(30)])
    options = {"folds_csv": folds_csv, "labels": labels, "classifiers": ["patient_mean"],
               "site_options": ["none"], "resamples": 100}
    one = probe.run(tmp_path / "emb", tmp_path / "one", **options)
    two = probe.run([tmp_path / "a", tmp_path / "b"], tmp_path / "two", **options)
    pd.testing.assert_frame_equal(one, two)
    record = json.loads((tmp_path / "two" / "record.json").read_text())
    assert [e["path"].rsplit("/", 1)[-1] for e in record["embeddings"]] == ["a", "b"]
    assert sum(e["tiles"] for e in record["embeddings"]) == 480


def test_embedding_folders_must_match_and_not_overlap(tmp_path):
    """A patient in two folders, or a folder embedded with another model, is refused."""
    synthetic(tmp_path / "emb")
    split_folder(tmp_path / "emb", tmp_path / "a", tmp_path / "b", ["TCGA-06-0000"])
    with pytest.raises(ValueError, match="is in"):
        probe.load_embeddings([tmp_path / "a", tmp_path / "b", tmp_path / "a"])
    record = json.loads((tmp_path / "b" / "record.json").read_text())
    (tmp_path / "b" / "record.json").write_text(json.dumps({**record, "model": "other"}))
    with pytest.raises(ValueError, match="embedded differently"):
        probe.load_embeddings([tmp_path / "a", tmp_path / "b"])


def test_patients_missing_from_the_fold_map_are_dropped_and_recorded(tmp_path):
    """A fold map without CPTAC runs TCGA alone; the left-out patients are named in the record."""
    labels, folds_csv = synthetic(tmp_path / "emb")
    rows = [r for r in folds_csv.read_text().splitlines() if not r.startswith("CPTAC")]
    (tmp_path / "tcga.csv").write_text("\n".join(rows) + "\n")
    tcga_labels = {p: v for p, v in labels.items() if p.startswith("TCGA")}
    probe.run(tmp_path / "emb", tmp_path / "o", folds_csv=tmp_path / "tcga.csv",
              labels=tcga_labels, final=False, classifiers=["patient_mean"],
              site_options=["none"], resamples=100)
    record = json.loads((tmp_path / "o" / "record.json").read_text())
    assert record["patients_not_in_folds"] == [f"C3L-{i:05d}" for i in range(10)]


def test_another_status_column_can_be_the_label(tmp_path):
    """labels_from_config reads idh_status with Mutant as 1 and Wildtype as 0."""
    path = tmp_path / "idh.csv"
    path.write_text("source,patient_id,idh_status\nTCGA,TCGA-A,Mutant\nTCGA,TCGA-B,Wildtype\n")
    labels, _ = probe.labels_from_config(path, column="idh_status", positive="Mutant",
                                         negative="Wildtype")
    assert labels == {"TCGA-A": 1, "TCGA-B": 0}
    with pytest.raises(RuntimeError, match="expected"):
        probe.labels_from_config(path, column="idh_status", positive="Mutant", negative="Other")


def test_the_command_takes_several_folders_and_label_options(tmp_path, monkeypatch):
    """--embeddings takes two folders; the label options reach labels_from_config."""
    labels, folds_csv = synthetic(tmp_path / "emb")
    split_folder(tmp_path / "emb", tmp_path / "a", tmp_path / "b", ["TCGA-06-0000"])
    seen = {}

    def fake_labels(labels_csv=None, **options):  # pylint: disable=unused-argument
        seen.update(options)
        return labels, folds_csv
    monkeypatch.setattr(probe, "labels_from_config", fake_labels)
    code = run.main(["probe", "--embeddings", str(tmp_path / "a"), str(tmp_path / "b"),
                     "--out", str(tmp_path / "o"), "--fold", "0", "--no-final",
                     "--classifiers", "patient_mean", "--site-options", "none",
                     "--resamples", "50", "--label-column", "idh_status",
                     "--positive", "Mutant", "--negative", "Wildtype"])
    assert code == 0
    assert seen == {"column": "idh_status", "positive": "Mutant", "negative": "Wildtype"}
