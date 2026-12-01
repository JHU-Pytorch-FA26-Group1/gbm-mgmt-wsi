"""Regression tests for the tile model (He et al. 2024 reproduction), inner validation, fold files
and the per-slide Vahadane normalizer."""
import csv
import gzip
import hashlib
import io
import json
import math

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch import nn

from tests.test_training_data import SIDE, make_package
from tests.test_training_references import E_TRUE, H_TRUE
from training import config, data, evaluate, experiment, metrics, models, report, stain, train

# Ten TCGA patients, a methylated and an unmethylated one in each fold, and one CPTAC patient.
PATIENTS = {f"T{fold}{kind}": ("TCGA", str(fold), 3 + fold) for fold in range(5) for kind in "MU"}
PATIENTS["C1"] = ("CPTAC", "external", 4)
LABELS = {patient: int(patient.endswith("M")) for patient in PATIENTS if patient != "C1"}
LABELS["C1"] = 1

TILE_OVERRIDES = ["model_kind=tile", "tile_batch_size=4", "tiles_per_class_per_epoch=8",
                  "tile_sampling=class", "aggregation=he_weighted", "input_size=null",
                  "validation_patients=inner", "inner_validation_fraction=0.25",
                  "early_stopping_metric=auroc", "optimizer=adamw", "weight_decay=0.05",
                  "scheduler=warmup_cosine", "warmup_epochs=1", "min_learning_rate=1.0e-5",
                  "mixed_precision=false", "smoke_train_on_validation=false",
                  "stages_real=[{learning_rate: 1.0e-3, epochs: 2, class_weighted: false}]"]


def tile_settings(*overrides):
    """Config settings for a small tile model."""
    return config.load_config(backbone="swin_v2_t", overrides=[*TILE_OVERRIDES, *overrides])[0]


def read(path):
    """Rows of a CSV as dicts."""
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


# --- config -------------------------------------------------------------------------------------

def test_the_he2024_config_loads_and_sets_the_tile_model():
    """The shipped reproduction config must pass every check."""
    settings, _ = config.load_config(config.REPO_ROOT / "configs" / "he2024.yaml", "swin_v2_t")
    assert settings["model_kind"] == "tile" and settings["input_size"] == 256
    assert settings["tile_batch_size"] == 148 and settings["aggregation"] == "he_weighted"
    assert settings["validation_patients"] == "inner"


@pytest.mark.parametrize("change, message", [
    ("tile_batch_size=null", "tile_batch_size is needed"),
    ("stages_real=[{learning_rate: 1.0e-3, epochs: 2, class_weighted: true}]", "class_weighted"),
    ("inner_validation_fraction=null", "inner_validation_fraction goes with"),
    ("optimizer=adam", "weight_decay is for adamw"),
    ("min_learning_rate=0.01", "below each stage"),
    ("stain_method=vahadane", "vahadane_file goes with"),
])
def test_settings_that_do_not_fit_together_are_refused(change, message):
    """Each mismatch names itself."""
    with pytest.raises(RuntimeError, match=message):
        tile_settings(change)


def test_bag_models_refuse_tile_only_settings():
    """A bag model with a tile key set would silently ignore it."""
    with pytest.raises(RuntimeError, match="only for tile models"):
        config.load_config(backbone="swin_v2_t", overrides=["tile_batch_size=8"])


def test_no_validation_cannot_stop_early():
    """Patience without validation patients would never be used."""
    with pytest.raises(RuntimeError, match="early stopping needs validation"):
        config.load_config(backbone="swin_v2_t", overrides=["validation_patients=none"])


# --- roles and folds ----------------------------------------------------------------------------

@pytest.fixture(name="package")
def fixture_package(tmp_path):
    """(package folder, modeling table) for ten TCGA patients and one CPTAC patient."""
    return tmp_path, make_package(tmp_path, PATIENTS)


def test_inner_validation_takes_each_class_from_the_training_folds_only(package):
    """Fold 0 is the test set; validation is a share of each class of folds 1 to 4."""
    _, tiles = package
    marked, groups = data.split_patients(tiles, 0, validation="inner", fraction=0.25,
                                         labels=LABELS, seed=0)
    assert groups["test"] == ["T0M", "T0U"]
    assert len(groups["validation"]) == 2
    assert {LABELS[p] for p in groups["validation"]} == {0, 1}
    assert not set(groups["validation"]) & set(groups["test"])
    assert not set(groups["validation"]) & set(groups["train"])
    assert len(groups["train"]) == 6
    roles = marked.groupby("patient_id")["role"].first()
    assert set(roles[groups["validation"]]) == {"validation"}
    assert set(roles[groups["test"]]) == {"test"}
    again = data.split_patients(tiles, 0, validation="inner", fraction=0.25, labels=LABELS,
                                seed=0)[1]
    assert again == groups


def test_inner_validation_refuses_a_share_that_empties_a_class(package):
    """Four patients per class: 0.1 gives none to validation, 0.9 leaves none to train."""
    _, tiles = package
    for fraction in (0.1, 0.9):
        with pytest.raises(ValueError, match="inner validation"):
            data.split_patients(tiles, 0, validation="inner", fraction=fraction, labels=LABELS)


def test_no_validation_leaves_the_test_set_alone_and_refuses_a_smoke_run(package):
    """With a fixed epoch count nothing validates, and a smoke run has nothing to train on."""
    _, tiles = package
    _, groups = data.split_patients(tiles, 2, validation="none")
    assert groups["validation"] == [] and groups["test"] == ["T2M", "T2U"]
    with pytest.raises(ValueError, match="smoke"):
        data.split_patients(tiles, 2, smoke=True, validation="none")


def test_folds_come_from_the_fold_file_not_the_package(package):
    """Moving a patient in the fold file moves it in the run; the package column is ignored."""
    _, tiles = package
    folds = {("TCGA", p): f for p, (s, f, _) in PATIENTS.items() if s == "TCGA"}
    folds[("CPTAC", "C1")] = "external"
    folds[("TCGA", "T0M")] = "3"
    assigned, moved = experiment.assign_folds(tiles, folds)
    assert moved == ["T0M"]
    _, groups = data.split_patients(assigned, 3)
    assert groups["test"] == ["T0M", "T3M", "T3U"]
    del folds[("TCGA", "T1U")]
    with pytest.raises(RuntimeError, match="no fold"):
        experiment.assign_folds(tiles, folds)


def test_moved_folds_refuse_per_fold_macenko_tiles(package, tmp_path, monkeypatch):
    """Reference tiles chosen for the package's folds could belong to a new test fold."""
    _, tiles = package
    folds_csv = tmp_path / "moved.csv"
    rows = [("TCGA", p, "4" if p == "T0M" else f) for p, (s, f, _) in PATIENTS.items()
            if s == "TCGA"] + [("CPTAC", "C1", "external")]
    folds_csv.write_text("source,patient_id,fold\n"
                         + "".join(f"{s},{p},{f}\n" for s, p, f in rows))
    monkeypatch.setattr(experiment.loader, "load_modeling", lambda _: tiles)
    settings = config.load_config(backbone="swin_v2_t", overrides=[
        f"folds_csv={folds_csv}", "macenko_reference_file=null"])[0]
    with pytest.raises(RuntimeError, match="change fold"):
        experiment.read_tiles(settings)
    settings["macenko_reference_file"] = "configs/macenko/cohort_tcga_start.npz"
    assert experiment.read_tiles(settings).set_index("patient_id")["fold"]["T0M"].iloc[0] == "4"


@pytest.mark.parametrize("name", ["tiles.txt", "tiles.txt.gz"])
def test_a_tile_list_keeps_only_the_listed_tiles(package, tmp_path, monkeypatch, name):
    """Patients with no listed tile drop out; the others keep exactly their listed tiles."""
    _, tiles = package
    kept = tiles[tiles["patient_id"].isin(["T0M", "T1M"])]
    path = tmp_path / name
    text = "\n".join(kept["patch_id"]) + "\n"
    with (gzip.open(path, "wt") if name.endswith(".gz") else open(path, "w")) as handle:
        handle.write(text)
    folds_csv = tmp_path / "folds.csv"
    folds_csv.write_text("source,patient_id,fold\n" + "".join(
        f"{s},{p},{f}\n" for p, (s, f, _) in PATIENTS.items()))
    monkeypatch.setattr(experiment.loader, "load_modeling", lambda _: tiles)
    settings = config.load_config(backbone="swin_v2_t", overrides=[
        f"tile_list_file={path}", f"folds_csv={folds_csv}",
        "macenko_reference_file=configs/macenko/cohort_tcga_start.npz"])[0]
    cut = experiment.read_tiles(settings)
    assert sorted(cut["patch_id"]) == sorted(kept["patch_id"])
    assert set(cut["patient_id"]) == {"T0M", "T1M"}


def test_a_tile_list_with_a_tile_the_package_lacks_is_refused(package, tmp_path):
    """A list made for another package must stop the run, not quietly train on fewer tiles."""
    _, tiles = package
    path = tmp_path / "tiles.txt"
    path.write_text("\n".join([*tiles["patch_id"].iloc[:3], "NOT_A_TILE"]) + "\n")
    with pytest.raises(RuntimeError, match="not in the package"):
        experiment.keep_listed_tiles(tiles, path)


def test_a_tile_list_that_repeats_a_tile_or_is_empty_is_refused(package, tmp_path):
    """A repeated id or an empty list means the list is not what was meant."""
    _, tiles = package
    twice = tmp_path / "twice.txt"
    twice.write_text("\n".join([tiles["patch_id"].iloc[0]] * 2) + "\n")
    empty = tmp_path / "empty.txt"
    empty.write_text("\n\n")
    for path in (twice, empty):
        with pytest.raises(RuntimeError, match="empty or repeats"):
            experiment.keep_listed_tiles(tiles, path)


def test_the_run_record_holds_the_hash_of_the_tile_list_or_none(tmp_path):
    """A result must say which tile list produced it."""
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "modeling_patches.csv").write_text("patch_id\n")
    listing = tmp_path / "tiles.txt"
    listing.write_text("a\n")
    base = [f"package_dir={tmp_path / 'pkg'}",
            "macenko_reference_file=configs/macenko/cohort_tcga_start.npz"]
    for overrides, expected in (([f"tile_list_file={listing}"], hashlib.sha256(b"a\n").hexdigest()),
                                ([], None)):
        settings = config.load_config(backbone="swin_v2_t", overrides=[*base, *overrides])[0]
        run = tmp_path / f"run{expected is None}"
        run.mkdir()
        experiment.write_record(run, settings, {})
        assert json.loads((run / "run_record.json").read_text())["tile_list_sha256"] == expected


# --- sampling -----------------------------------------------------------------------------------

def sampler_inputs():
    """Two methylated patients (90 and 10 tiles) and one unmethylated patient (20 tiles)."""
    patients = np.array(["A"] * 90 + ["B"] * 10 + ["C"] * 20)
    labels = np.array([1] * 100 + [0] * 20)
    return patients, labels


def test_class_sampling_draws_each_class_equally_and_follows_tile_counts_within_it():
    """Class mode: 50 per class; within the methylated class the 90-tile patient dominates."""
    patients, labels = sampler_inputs()
    sampler = data.BalancedTileSampler(patients, labels, 50, seed=0, mode="class")
    drawn = sampler.positions(1)
    assert len(drawn) == len(sampler) == 100
    assert (labels[drawn] == 1).sum() == 50
    methylated = drawn[labels[drawn] == 1]
    assert len(set(methylated)) == 50 and (patients[methylated] == "A").sum() > 30
    unmethylated = drawn[labels[drawn] == 0]
    assert set(unmethylated) == set(np.flatnonzero(labels == 0))


def test_patient_sampling_splits_a_class_evenly_over_its_patients():
    """Patient mode: the 10-tile patient gets half the methylated draws, so its tiles repeat."""
    patients, labels = sampler_inputs()
    drawn = data.BalancedTileSampler(patients, labels, 50, seed=0, mode="patient").positions(1)
    counts = pd.Series(patients[drawn]).value_counts()
    assert counts["A"] == counts["B"] == 25 and counts["C"] == 50
    b_draws = drawn[patients[drawn] == "B"]
    assert set(b_draws) == set(np.flatnonzero(patients == "B"))


def test_a_draw_depends_only_on_seed_and_epoch():
    """The same epoch gives the same order; another epoch or seed does not."""
    patients, labels = sampler_inputs()
    sampler = data.BalancedTileSampler(patients, labels, 20, seed=0, mode="class")
    assert np.array_equal(sampler.positions(1), sampler.positions(1))
    assert not np.array_equal(sampler.positions(1), sampler.positions(2))
    other = data.BalancedTileSampler(patients, labels, 20, seed=1, mode="class")
    assert not np.array_equal(sampler.positions(1), other.positions(1))
    sampler.set_epoch(3)
    keys = list(sampler)
    assert [key[0] for key in keys] == [3] * 40 and [key[1] for key in keys] == list(range(40))


def test_a_tile_carries_its_patients_label_and_each_draw_its_own_augmentation(package):
    """The draw number seeds the augmentation, so one tile drawn twice can look different."""
    folder, tiles = package
    settings = tile_settings()
    dataset = data.TileDataset(tiles, ["T1M", "T1U"], LABELS, settings,
                               data.TilePipeline(folder, settings))
    position = int(np.flatnonzero(dataset.patients == "T1M")[0])
    image, label = dataset[(1, 0, position)]
    assert image.shape == (3, SIDE, SIDE) and label.item() == 1.0
    assert any(not torch.equal(dataset[(1, draw, position)][0], image) for draw in range(1, 9))
    assert torch.equal(dataset[(1, 0, position)][0], image)


# --- scoring and metrics ------------------------------------------------------------------------

def test_the_he_weighted_score_on_a_hand_computed_case():
    """p = 0.9, 0.6, 0.2: weights 0.4, 0.1, 0.3, so (0.36 + 0.06 + 0.06) / 0.8 = 0.6."""
    assert evaluate.he_weighted([0.9, 0.6, 0.2]) == pytest.approx(0.6)
    assert evaluate.he_weighted([0.5, 0.5]) == 0.5
    scored = pd.DataFrame({"patient_id": ["P", "P", "P", "Q"],
                           "probability": [0.9, 0.6, 0.2, 0.3]})
    table = evaluate.patient_scores(scored, "mean").set_index("patient_id")
    assert table.loc["P", "score"] == pytest.approx((0.9 + 0.6 + 0.2) / 3)
    assert table.loc["P", "score_he_weighted"] == pytest.approx(0.6)
    assert table.loc["Q", "tiles"] == 1


def test_youden_picks_the_point_that_separates_best():
    """Scores 0.9, 0.7 methylated and 0.6, 0.2 unmethylated: 0.7 separates them perfectly."""
    assert metrics.youden_cutoff([1, 1, 0, 0], [0.9, 0.7, 0.6, 0.2]) == pytest.approx(0.7)
    assert metrics.youden_cutoff([1, 0], [0.2, 0.9]) is None


def test_each_patient_can_be_called_at_its_own_runs_cutoff():
    """Two runs, two cutoffs: 0.6 >= 0.5 is methylated in one, 0.6 < 0.7 is not in the other."""
    pooled = pd.DataFrame({"label": [1, 1, 0, 0], "score": [0.6, 0.6, 0.4, 0.65],
                           "cutoff": [0.5, 0.7, 0.5, 0.7]})
    result = report.cutoff_metrics(pooled)
    assert result["recall_methylated"] == 0.5 and result["recall_unmethylated"] == 1.0
    assert result["precision"] == 1.0


# --- model and optimization ---------------------------------------------------------------------

def test_resize_brings_tiles_to_the_input_size_and_leaves_that_size_alone():
    """224 px tiles become 256 px for Swin V2-T's weights; 256 px tiles pass unchanged."""
    resize = models.Resize(256)
    assert resize(torch.zeros(2, 3, 224, 224)).shape == (2, 3, 256, 256)
    tiles = torch.randn(1, 3, 256, 256)
    assert resize(tiles) is tiles


def test_the_tile_model_gives_one_logit_per_tile():
    """No pooling: n tiles in, n logits out."""
    model = models.TileModel(nn.Sequential(nn.Flatten(), nn.Linear(12, 5)), 5)
    assert model(torch.zeros(7, 3, 2, 2)).shape == (7,)


def test_adamw_skips_weight_decay_on_one_dimensional_parameters():
    """Norms and biases take no decay; weight matrices take the configured decay."""
    model = nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4))
    optimizer = train.make_optimizer({"optimizer": "adamw", "weight_decay": 0.05}, model, 1e-3)
    decayed, flat = optimizer.param_groups
    assert decayed["weight_decay"] == 0.05 and [p.ndim for p in decayed["params"]] == [2]
    assert flat["weight_decay"] == 0.0 and all(p.ndim == 1 for p in flat["params"])


def test_the_schedule_warms_up_from_a_thousandth_then_decays_to_the_floor():
    """10 steps, 2 of warmup, floor 0.1: 1e-3 at the start, the full rate at step 2, 0.1 at 10."""
    optimizer = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=1.0)
    schedule = train.warmup_cosine(optimizer, total_steps=10, warmup_steps=2, min_ratio=0.1)
    rates = []
    for _ in range(11):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        schedule.step()
    assert rates[0] == pytest.approx(1e-3) and rates[2] == pytest.approx(1.0)
    assert rates[6] == pytest.approx(0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 0.5)))
    assert rates[10] == pytest.approx(0.1)


def test_mixed_precision_needs_cuda_and_off_is_float32():
    """On a CPU the switch must fail loudly rather than train in float32 unannounced."""
    assert train.Precision(False, "cpu").name == "float32"
    with pytest.raises(RuntimeError, match="CUDA"):
        train.Precision(True, "cpu")


def test_label_smoothing_moves_targets_toward_one_half():
    """With smoothing 0.2 a methylated tile's target is 0.9 and an unmethylated one's 0.1."""
    seen = []

    def loss_fn(logits, targets):
        seen.append(targets.tolist())
        return logits.sum() * 0

    model = nn.Linear(1, 1)
    batches = [(torch.zeros(2, 1), torch.tensor([1.0, 0.0]))]
    train.train_tile_epoch(lambda_model(model), batches, torch.optim.SGD(model.parameters(), 0.1),
                           loss_fn, label_smoothing=0.2)
    assert seen[0] == pytest.approx([0.9, 0.1])


def lambda_model(linear):
    """A module that squeezes a linear layer's output to one logit per row."""
    class Squeezed(nn.Module):
        """Wraps `linear`."""

        def __init__(self):
            super().__init__()
            self.linear = linear

        def forward(self, tiles):
            """(n, 1) -> (n,)."""
            return self.linear(tiles).squeeze(-1)
    return Squeezed()


# --- whole runs ---------------------------------------------------------------------------------

@pytest.fixture(name="tile_setup")
def fixture_tile_setup(tmp_path, monkeypatch):
    """(settings, record, tiles) for a two-epoch tile run on the ten-patient package."""
    folder = tmp_path / "pkg"
    folder.mkdir()
    tiles = make_package(folder, PATIENTS)
    (tmp_path / "labels.csv").write_text("patient_id,mgmt_status\n" + "".join(
        f"{p},{'Methylated' if label else 'Unmethylated'}\n" for p, label in LABELS.items()))
    (tmp_path / "folds.csv").write_text("source,patient_id,fold\n" + "".join(
        f"{s},{p},{f}\n" for p, (s, f, _) in PATIENTS.items()))
    settings, record = config.load_config(backbone="swin_v2_t", overrides=[
        *TILE_OVERRIDES, f"package_dir={folder}", f"labels_csv={tmp_path / 'labels.csv'}",
        f"folds_csv={tmp_path / 'folds.csv'}", "macenko_reference_file=null",
        "macenko_reference_patch_ids={}"])

    def tiny(cfg, backbone, pretrained=True):
        del cfg, backbone, pretrained
        torch.manual_seed(0)
        return models.TileModel(nn.Sequential(nn.Flatten(), nn.Linear(3 * SIDE * SIDE, 4)), 4)

    monkeypatch.setattr(models, "build_model", tiny)
    monkeypatch.setattr(experiment, "read_tiles", lambda _: tiles)
    monkeypatch.setattr(experiment, "build_normalizer",
                        lambda *args: (None, {"failure_log": str(tmp_path / "f.csv")}))
    real_hash = experiment.sha256_file
    monkeypatch.setattr(experiment, "sha256_file",
                        lambda path: "x" if path.name == "modeling_patches.csv"
                        else real_hash(path))
    return settings, record, tiles


def test_a_tile_run_scores_only_the_held_out_fold_with_the_inner_cutoff(tile_setup, tmp_path):
    """Predictions hold fold 0's patients; every one of their tiles is scored; the record says how
    the epoch and the cutoff were chosen."""
    settings, record, tiles = tile_setup
    run = experiment.run_fold(settings, record, 0, tmp_path / "run")
    predictions = read(run / "predictions.csv")
    assert [row["patient_id"] for row in predictions] == ["T0M", "T0U"]
    assert {row["fold"] for row in predictions} == {"0"}
    scored = pd.read_csv(run / "tile_predictions.csv.gz")
    assert len(scored) == int(tiles["patient_id"].isin(["T0M", "T0U"]).sum())
    body = json.loads((run / "run_record.json").read_text(encoding="utf-8"))
    assert body["validation_patients"] == "inner" and body["selection_on_held_out_fold"] is False
    assert body["patients"]["validation"] == 2 and body["patients"]["test"] == 2
    assert body["steps_per_epoch"] == 4 and body["precision"] == "float32"
    assert {float(row["cutoff"]) for row in predictions} == {body["cutoff"]}
    lines = read(run / "metrics.csv")
    assert [row["epoch"] for row in lines] == ["1", "2"]
    assert all(row["validation_auroc"] != "" and row["learning_rate"] != "" for row in lines)
    assert (run / "model.pt").exists()


def test_a_tile_final_fit_trains_on_all_tcga_and_scores_cptac(tile_setup, tmp_path):
    """No validation, a fixed epoch count, the 0.5 cutoff, and only CPTAC scored."""
    settings, record, _ = tile_setup
    run = experiment.run_fold(settings, record, "final", tmp_path / "final")
    assert [row["patient_id"] for row in read(run / "predictions.csv")] == ["C1"]
    body = json.loads((run / "run_record.json").read_text(encoding="utf-8"))
    assert body["epochs"] == [2] and body["cutoff"] == 0.5
    assert body["patients"]["train"] == 10


def test_out_of_fold_refuses_runs_made_with_different_fold_files(tmp_path):
    """Pooling folds from two fold assignments would score some patients twice or never."""
    tiles = pd.DataFrame({"patient_id": [f"P{i}" for i in range(5)],
                          "fold": [str(i) for i in range(5)]})
    runs = {}
    for fold in range(5):
        folder = tmp_path / f"r{fold}"
        folder.mkdir()
        (folder / "predictions.csv").write_text(
            f"patient_id,fold,label,score\nP{fold},{fold},1,0.5\n")
        (folder / "run_record.json").write_text(json.dumps(
            {"valid_for_results": True, "folds_csv_sha256": "b" if fold == 3 else "a"}))
        runs[fold] = folder
    with pytest.raises(ValueError, match="another fold file"):
        report.out_of_fold(runs, tiles)


# --- Vahadane -----------------------------------------------------------------------------------

def sparse_tile(seed, size=64):
    """A tile where each pixel is mostly hematoxylin or mostly eosin, as in real H&E."""
    rng = np.random.default_rng(seed)
    nuclei = rng.random((size, size)) < 0.4
    conc = np.zeros((size, size, 2))
    conc[..., 0] = np.where(nuclei, rng.uniform(0.3, 1.5, (size, size)), 0.0)
    conc[..., 1] = np.where(nuclei, 0.0, rng.uniform(0.2, 1.0, (size, size)))
    od = conc[..., :1] * H_TRUE + conc[..., 1:] * E_TRUE
    return (255 * np.exp(-od)).clip(0, 255).astype(np.uint8)


def test_the_stain_fit_recovers_the_stains_the_tiles_were_made_from():
    """Hematoxylin first, both vectors non-negative and close to the ones used."""
    vectors, max_c = stain.fit_stains(np.concatenate([sparse_tile(s) for s in range(4)]), seed=0)
    assert (vectors >= 0).all() and max_c.shape == (2,)
    assert np.abs(vectors[0] - H_TRUE / np.linalg.norm(H_TRUE)).max() < 0.03
    assert np.abs(vectors[1] - E_TRUE / np.linalg.norm(E_TRUE)).max() < 0.03
    again, _ = stain.fit_stains(np.concatenate([sparse_tile(s) for s in range(4)]), seed=0)
    assert np.array_equal(vectors, again)


def test_a_slide_transform_matches_tiatoolbox_when_the_slide_is_the_tile():
    """Per-slide statistics fitted on one tile must give TIAToolbox's per-tile arithmetic."""
    # pylint: disable=import-outside-toplevel
    from tiatoolbox.tools.stainextract import CustomExtractor
    from tiatoolbox.tools.stainnorm import StainNormalizer
    tile = sparse_tile(5)
    source, source_max_c = stain.fit_stains(tile, seed=1)
    target, target_max_c = stain.fit_stains(sparse_tile(9), seed=2)
    reference = StainNormalizer()
    reference.extractor = CustomExtractor(source)
    reference.stain_matrix_target = target
    reference.maxC_target = target_max_c.reshape(1, 2)
    expected = reference.transform(tile.copy())
    got = stain.SlideTransform(source, source_max_c, target, target_max_c).transform(tile)
    assert got.dtype == np.uint8 and got.shape == tile.shape
    assert np.abs(got.astype(int) - expected.astype(int)).max() <= 1


def stained_package(folder, slides):
    """A package with {slide_id: (patient, tile count)} of sparse stained tiles."""
    rows = []
    for number, (slide_id, (patient, count)) in enumerate(slides.items()):
        path = folder / "tiles" / f"{slide_id}.h5"
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as handle:
            stored = handle.create_dataset("tiles", shape=(count,), dtype=h5py.vlen_dtype(np.uint8))
            for index in range(count):
                rgb = sparse_tile(100 * number + index, size=32)
                buffer = io.BytesIO()
                Image.fromarray(rgb).save(buffer, format="PNG")
                stored[index] = np.frombuffer(buffer.getvalue(), dtype=np.uint8)
                rows.append({"source": "TCGA", "patient_id": patient, "slide_id": slide_id,
                             "fold": "0", "patch_id": f"{slide_id}_{index}", "stored": "True",
                             "h5": str(path.relative_to(folder)), "h5_index": index,
                             "pixel_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                             "slide_relpath": "", "part_dir": "", "x_target": 0, "y_target": 0})
    return pd.DataFrame(rows)


def test_a_fitted_package_saves_loads_and_normalizes_by_slide(tmp_path):
    """Every slide gets its own matrix; the file loads back and refuses a slide it lacks."""
    tiles = stained_package(tmp_path, {"s1": ("P1", 3), "s2": ("P1", 2), "s3": ("P2", 4)})
    target, target_max_c, slides, facts = stain.fit_package(tiles, tmp_path, seed=0, per_slide=2)
    assert sorted(slides) == ["s1", "s2", "s3"] and facts["target_patients"] == 2
    stain.save(tmp_path / "v.npz", target, target_max_c, slides, facts)
    normalizer, record = stain.load(tmp_path / "v.npz", {"s1", "s3"})
    assert record["vahadane_sha256"]
    assert json.loads((tmp_path / "v.json").read_text())["slides"] == 3
    tile = sparse_tile(1, size=32)
    out = normalizer.for_slide("s3").transform(tile)
    assert out.shape == tile.shape and out.dtype == np.uint8
    with pytest.raises(ValueError, match="lacks 1 slides"):
        stain.load(tmp_path / "v.npz", {"s1", "s9"})
    with pytest.raises(KeyError):
        normalizer.for_slide("s9")


def test_the_pipeline_normalizes_each_tile_with_its_own_slides_matrix(tmp_path):
    """Two slides with different matrices must give different results for the same pixels."""
    tiles = stained_package(tmp_path, {"s1": ("P1", 1), "s2": ("P2", 1)})
    target, target_max_c = stain.fit_stains(sparse_tile(3), seed=0)
    swapped = target[[1, 0]]
    normalizer = stain.SlideVahadane(target, target_max_c, {
        "s1": (target, target_max_c), "s2": (swapped, target_max_c)})
    settings = tile_settings()
    pipeline = data.TilePipeline(tmp_path, settings, normalizer, tmp_path / "failures.csv")
    first = pipeline.tile(tiles.iloc[0])
    second_row = tiles.iloc[1].copy()
    second_row["patch_id"], second_row["h5"] = tiles.iloc[0]["patch_id"], tiles.iloc[0]["h5"]
    second_row["h5_index"], second_row["pixel_sha256"] = 0, tiles.iloc[0]["pixel_sha256"]
    assert not torch.equal(first, pipeline.tile(second_row))


def test_the_benchmark_times_both_halves_and_sizes_an_epoch(tile_setup):
    """Loader and GPU-step rates come back positive, and the epoch estimate uses the slower."""
    from training import benchmark  # pylint: disable=import-outside-toplevel
    settings, _, _ = tile_setup
    result = benchmark.run(settings, "cpu", steps=2)
    assert result["loader_tiles_per_second"] > 0 and result["gpu_tiles_per_second"] > 0
    slower = min(result["loader_tiles_per_second"], result["gpu_tiles_per_second"])
    assert result["minutes_per_epoch_of_training"] == pytest.approx(16 / slower / 60, abs=0.06)
