"""Tests for training/signal_check.py: permutation tests for label signal, on synthetic data."""
import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from training import run, signal_check
from training.probe import sha256_file

WIDTH = 24


def make(folder, *, signal=0.0, site_shift=0.0, site_rates=None, seed=0, patients=120, sites=6):  # pylint: disable=too-many-arguments,too-many-locals
    """TCGA embeddings: `patients` over `sites` hospitals, 6 tiles each. Features 0-2 move with the
    label by `signal`; feature 3 moves with the hospital by `site_shift`; `site_rates` sets each
    hospital's share of positives (default 0.45 everywhere). Returns (labels, fold file)."""
    rng = np.random.default_rng(seed)
    rates = site_rates or [0.45] * sites
    rows, vectors, labels, folds = [], [], {}, []
    for number in range(patients):
        site = number % sites
        patient = f"TCGA-{10 + site:02d}-{number:04d}"
        label = int(rng.random() < rates[site])
        labels[patient] = label
        folds.append(f"TCGA,{patient},{number % 5}")
        centre = rng.normal(size=WIDTH)
        centre[:3] += signal * label
        centre[3] += site_shift * site
        for tile in range(6):
            vectors.append(centre + 0.5 * rng.normal(size=WIDTH))
            rows.append({"source": "TCGA", "patient_id": patient, "slide_id": f"{patient}-s",
                         "patch_id": f"{patient}-{tile}"})
    folder.mkdir(parents=True)
    np.save(folder / "embeddings.npy", np.array(vectors, dtype=np.float16))
    pd.DataFrame(rows).to_csv(folder / "tiles.csv", index=False)
    (folder / "record.json").write_text(json.dumps({
        "embeddings_sha256": sha256_file(folder / "embeddings.npy"),
        "tiles_csv_sha256": sha256_file(folder / "tiles.csv")}))
    folds_csv = folder.parent / "folds.csv"
    folds_csv.write_text("source,patient_id,fold\n" + "\n".join(folds) + "\n")
    return labels, folds_csv


def test_shuffling_within_strata_keeps_each_hospitals_label_counts():
    """Every permuted row has the same number of positives in each stratum as the real labels."""
    y = np.array([1, 0, 0, 1, 1, 0, 0, 0, 1, 1])
    strata = np.array(list("aaabbbbccc"))
    rows = signal_check.permutations(y, strata, 200, seed=1)
    for stratum in "abc":
        assert (rows[:, strata == stratum].sum(axis=1) == y[strata == stratum].sum()).all()
    assert len({tuple(r) for r in rows}) > 20


def test_rank_aurocs_match_sklearn_and_q_values_match_scipy():
    """Per-feature AUROCs from ranks equal roc_auc_score (ties included); BH matches scipy."""
    # pylint: disable=import-outside-toplevel
    from scipy.stats import false_discovery_control, rankdata
    rng = np.random.default_rng(2)
    x = rng.integers(0, 5, size=(40, 6)).astype(float)
    y = rng.integers(0, 2, size=40)
    ours = signal_check.feature_aurocs(rankdata(x, axis=0), y)[0]
    assert np.allclose(ours, [roc_auc_score(y, x[:, j]) for j in range(6)])
    p = rng.random(50)
    assert np.allclose(signal_check.bh_qvalues(p), false_discovery_control(p))


def test_the_energy_statistic_matches_its_definition():
    """2 E|X - Y| - E|X - X'| - E|Y - Y'| (V-statistic), computed directly."""
    from scipy.spatial.distance import cdist  # pylint: disable=import-outside-toplevel
    rng = np.random.default_rng(3)
    points, y = rng.normal(size=(30, 4)), np.array([1] * 12 + [0] * 18)
    a, b = points[y == 1], points[y == 0]
    direct = 2 * cdist(a, b).mean() - cdist(a, a).mean() - cdist(b, b).mean()
    assert np.isclose(signal_check.energy_statistics(cdist(points, points), y)[0], direct)


def test_a_planted_signal_is_found_by_every_test(tmp_path):
    """Features 0-2 carry the label: they pass FDR, and the energy, MMD and classifier tests
    reject."""
    labels, folds_csv = make(tmp_path / "emb", signal=1.0)
    summary = signal_check.run(tmp_path / "emb", tmp_path / "o", folds_csv=folds_csv,
                               labels=labels, permutations_count=500, classifier_permutations=100)
    table = pd.read_csv(tmp_path / "o" / "features.csv")
    assert set(table.loc[table["q_bh"] < 0.05, "feature"]) == {0, 1, 2}
    assert summary["features"]["largest_effect"]["family_wise_p"] < 0.01
    assert all(test["p"] < 0.01 for test in summary["energy"].values())
    assert all(test["p"] < 0.01 for test in summary["mmd"].values())
    assert summary["classifier"]["auroc"] > 0.8 and summary["classifier"]["p"] < 0.02
    assert (tmp_path / "o" / "features.png").stat().st_size > 0


def test_no_signal_gives_no_discoveries(tmp_path):
    """Pure noise: no feature passes FDR and no test rejects at 0.05."""
    labels, folds_csv = make(tmp_path / "emb", seed=4)
    summary = signal_check.run(tmp_path / "emb", tmp_path / "o", folds_csv=folds_csv,
                               labels=labels, permutations_count=500, classifier_permutations=100)
    assert summary["features"]["q_below_0.05"] == 0
    assert summary["features"]["largest_effect"]["family_wise_p"] > 0.05
    assert all(test["p"] > 0.05 for test in summary["energy"].values())
    assert all(test["p"] > 0.05 for test in summary["mmd"].values())
    assert summary["classifier"]["p"] > 0.05


def test_a_hospital_confound_fools_overall_shuffling_but_not_shuffling_within_hospitals(tmp_path):
    """Positives cluster in some hospitals and feature 3 tracks the hospital, with no signal inside
    any hospital: overall shuffling 'finds' feature 3, within-hospital shuffling does not."""
    labels, folds_csv = make(tmp_path / "emb", site_shift=1.5, seed=5,
                             site_rates=[0.1, 0.1, 0.2, 0.7, 0.8, 0.9])
    options = {"folds_csv": folds_csv, "labels": labels, "permutations_count": 500,
               "classifier_permutations": 50}
    overall = signal_check.run(tmp_path / "emb", tmp_path / "overall", within_strata=False,
                               **options)
    within = signal_check.run(tmp_path / "emb", tmp_path / "within", **options)
    assert overall["features"]["largest_effect"]["feature"] == 3
    assert overall["features"]["largest_effect"]["family_wise_p"] < 0.01
    assert within["features"]["largest_effect"]["family_wise_p"] > 0.05


def test_the_command_runs_and_prints_each_test(tmp_path, monkeypatch, capsys):
    """signal: labels from labels_from_config, every test printed, exit 0."""
    labels, folds_csv = make(tmp_path / "emb", signal=1.0)
    monkeypatch.setattr("training.probe.labels_from_config",
                        lambda *_, **__: (labels, folds_csv))
    code = run.main(["signal", "--embeddings", str(tmp_path / "emb"),
                     "--out", str(tmp_path / "o"), "--permutations", "200",
                     "--classifier-permutations", "20"])
    printed = capsys.readouterr().out
    assert code == 0 and "energy, pca_10" in printed and "classifier (C 0.01)" in printed


def test_one_class_is_refused(tmp_path):
    """A cohort with a single label value cannot be tested."""
    labels, folds_csv = make(tmp_path / "emb")
    with pytest.raises(ValueError, match="one class"):
        signal_check.run(tmp_path / "emb", tmp_path / "o", folds_csv=folds_csv,
                         labels={p: 1 for p in labels}, permutations_count=10)


# --- Part 2: information ------------------------------------------------------------------------

def test_the_multivariate_estimator_matches_scikit_learn_on_one_feature():
    """On one continuous feature, Ross's estimator agrees with mutual_info_classif."""
    # pylint: disable=import-outside-toplevel
    from sklearn.feature_selection import mutual_info_classif
    rng = np.random.default_rng(6)
    y = rng.integers(0, 2, size=400)
    x = rng.normal(size=400) + 0.8 * y
    theirs = mutual_info_classif(x[:, None], y, n_neighbors=3, random_state=0)[0]
    assert abs(signal_check.ross_information(x, y) - theirs) < 0.02


def test_the_estimator_recovers_the_binormal_information():
    """Two normal classes, d = 1.5 (AUROC 0.856), half positive: kNN estimate near the exact bits,
    also when two pure-noise dimensions are added."""
    from scipy.stats import norm  # pylint: disable=import-outside-toplevel
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=4000)
    x = np.column_stack([rng.normal(size=4000) + 1.5 * y, rng.normal(size=(4000, 2))])
    exact = signal_check.binormal_information(norm.cdf(1.5 / np.sqrt(2)), 0.5)
    assert abs(signal_check.ross_information(x[:, 0], y) / np.log(2) - exact) < 0.03
    assert abs(signal_check.ross_information(x, y) / np.log(2) - exact) < 0.06


def test_binormal_information_and_its_inverse():
    """0 bits at AUROC 0.5, rising towards the label entropy (values checked by Monte Carlo, 2M
    draws); auroc_for_information inverts it."""
    values = [signal_check.binormal_information(a, 0.42) for a in (0.5, 0.6, 0.8, 0.999)]
    assert values[0] == 0 and values == sorted(values)
    assert 0.9 < values[-1] < signal_check.entropy_bits(0.42)
    assert abs(values[1] - 0.0222) < 0.0005 and abs(values[2] - 0.213) < 0.0005
    assert abs(signal_check.auroc_for_information(values[2], 0.42) - 0.8) < 1e-4
    assert signal_check.auroc_for_information(-0.01, 0.42) == 0.5


def test_a_planted_signal_carries_measurable_information(tmp_path):
    """With signal: positive gain with an interval above 0, and kNN information above its null."""
    labels, folds_csv = make(tmp_path / "emb", signal=1.0)
    summary = signal_check.run_information(tmp_path / "emb", tmp_path / "o", folds_csv=folds_csv,
                                           labels=labels, gain_permutations=50,
                                           knn_permutations=200, resamples=500)
    best = max(summary["information_gain"].values(), key=lambda g: g["bits_per_patient"])
    assert best["interval"][0] > 0 and best["p"] < 0.05 and best["upper_bound_auroc"] > 0.7
    assert all(k["p"] < 0.05 and k["excess_bits"] > 0 for k in summary["knn_information"].values())
    table = pd.read_csv(tmp_path / "o" / "conversion.csv")
    assert list(table["auroc"])[:2] == [0.55, 0.6] and table["bits"].is_monotonic_increasing


def test_noise_carries_no_measurable_information(tmp_path, capsys):
    """Pure noise: every gain interval includes 0 or lies below it; kNN not above its null; the
    command prints each estimate."""
    labels, folds_csv = make(tmp_path / "emb", seed=8)
    summary = signal_check.run_information(tmp_path / "emb", tmp_path / "o", folds_csv=folds_csv,
                                           labels=labels, gain_permutations=50,
                                           knn_permutations=200, resamples=500)
    assert all(g["interval"][0] <= 0 for g in summary["information_gain"].values())
    assert all(k["p"] > 0.05 for k in summary["knn_information"].values())
    assert run.print_information(summary) == 0
    assert "information gain, C 0.01" in capsys.readouterr().out


# --- Part 3: sample sizes and learning curves ---------------------------------------------------

def test_hanley_mcneil_sample_sizes():
    """At 42% positive: AUROC 0.6 needs ~210 patients, and 149 patients (63/86) detect ~0.62."""
    assert abs(signal_check.hanley_mcneil_patients(0.6, 0.423) - 210) <= 2
    assert signal_check.smallest_detectable(63, 86) == 0.619
    sizes = [signal_check.hanley_mcneil_patients(a, 0.423) for a in (0.55, 0.6, 0.7)]
    assert sizes == sorted(sizes, reverse=True)


def test_the_stein_bound_is_below_the_test_based_size():
    """The best possible test (known distributions) needs fewer patients than a real AUROC test."""
    table = signal_check.sample_size_table(0.423)
    assert (table["patients_stein_bound"] < table["patients_hanley_mcneil"]).all()
    assert table["bits_per_patient"].is_monotonic_increasing


def test_a_learning_curve_rises_with_signal_and_stays_flat_without(tmp_path, capsys):
    """Planted signal: AUROC grows with training patients and the fit plateaus above 0.6; noise:
    no upward trend, so nothing is extrapolated."""
    labels, folds_csv = make(tmp_path / "emb", signal=0.8, patients=200)
    rising = signal_check.run_samples(tmp_path / "emb", tmp_path / "o", folds_csv=folds_csv,
                                      labels=labels, draws=5, trend_permutations=30,
                                      trend_draws=5)
    curve = rising["learning_curve"]
    assert curve["1.0"]["auroc_mean"] > curve["0.2"]["auroc_mean"]
    assert rising["power_law"]["a"] > 0.6
    assert (tmp_path / "o" / "samples.png").stat().st_size > 0
    assert run.print_samples(rising) == 0 and "power-law fit" in capsys.readouterr().out
    labels, folds_csv = make(tmp_path / "noise", seed=9)
    flat = signal_check.run_samples(tmp_path / "noise", tmp_path / "o2", folds_csv=folds_csv,
                                    labels=labels, draws=5, trend_permutations=30, trend_draws=2)
    assert not flat["rising"] and flat["trend"]["permutation"]["p"] > 0.05
    assert all(v is None for v in flat["training_patients_for"].values())
    assert rising["rising"] and rising["trend"]["permutation"]["p"] < 0.05


def test_stratified_subsets_keep_both_classes():
    """Even a 20% draw keeps at least two patients of each class."""
    rng = np.random.default_rng(10)
    y = np.array([1] * 5 + [0] * 45)
    chosen = signal_check.stratified_subset(y, np.arange(50), 0.2, rng)
    assert (y[chosen] == 1).sum() >= 2 and (y[chosen] == 0).sum() == 9


# --- Part 4: ruling a signal out ------------------------------------------------------------------

def test_delong_matches_its_pairwise_definition():
    """AUROC equals roc_auc_score and the variance equals the pairwise DeLong formula, ties
    included."""
    rng = np.random.default_rng(11)
    labels = np.array([1] * 9 + [0] * 13)
    scores = np.round(rng.normal(size=22) + 0.6 * labels, 1)
    auroc, variance = signal_check.delong(labels, scores)
    positives, negatives = scores[labels == 1], scores[labels == 0]
    above, tied = positives[:, None] > negatives[None, :], positives[:, None] == negatives[None, :]
    psi = above + 0.5 * tied
    expected = psi.mean(axis=1).var(ddof=1) / 9 + psi.mean(axis=0).var(ddof=1) / 13
    assert auroc == pytest.approx(roc_auc_score(labels, scores))
    assert variance == pytest.approx(expected)


def test_delong_and_the_bootstrap_agree():
    """The DeLong standard error is close to the spread of bootstrap AUROCs."""
    rng = np.random.default_rng(12)
    labels = (rng.random(300) < 0.4).astype(int)
    scores = rng.normal(size=300) + 0.4 * labels
    _, variance = signal_check.delong(labels, scores)
    draws = signal_check.bootstrap_aurocs(labels, scores, 2000, seed=0)
    assert draws.std() == pytest.approx(np.sqrt(variance), rel=0.15)


def test_noise_with_many_patients_rules_out_a_moderate_signal(tmp_path, capsys):
    """600 noise patients: AUROC 0.65 is ruled out at the primary C and for every C; the command
    prints each C."""
    labels, folds_csv = make(tmp_path / "emb", seed=13, patients=600)
    summary = signal_check.run_equivalence(tmp_path / "emb", tmp_path / "o", folds_csv=folds_csv,
                                           labels=labels, resamples=500)
    assert summary["primary"]["margins"]["0.65"]["ruled_out"]
    assert summary["ruled_out_for_every_c"]["0.65"]
    assert summary["smallest_margin_ruled_out"] in (0.55, 0.6, 0.65)
    table = pd.read_csv(tmp_path / "o" / "equivalence.csv")
    assert len(table) == len(signal_check.C_VALUES) * len(signal_check.MARGINS)
    assert table["primary"].sum() == len(signal_check.MARGINS)
    assert run.print_equivalence(summary) == 0
    assert "C 0.01 (primary)" in capsys.readouterr().out


def test_a_strong_signal_is_not_ruled_out(tmp_path, monkeypatch, capsys):
    """A planted signal: nothing ruled out and the lower bound is above 0.5; via the command."""
    labels, folds_csv = make(tmp_path / "emb", signal=1.5, seed=14)
    monkeypatch.setattr("training.probe.labels_from_config",
                        lambda *_, **__: (labels, folds_csv))
    code = run.main(["signal", "--part", "equivalence", "--embeddings", str(tmp_path / "emb"),
                     "--out", str(tmp_path / "o"), "--resamples", "300", "--margins", "0.6"])
    assert code == 0 and "smallest margin ruled out (primary C): None" in capsys.readouterr().out
    summary = json.loads((tmp_path / "o" / "equivalence.json").read_text())
    assert summary["primary"]["lower"] > 0.5
    assert not summary["ruled_out_for_every_c"]["0.6"]


# --- Part 2 calibration -------------------------------------------------------------------------

def test_calibration_matches_its_definitions():
    """Brier equals scikit-learn's; confident misses count predictions under 0.1 for a 1 or over
    0.9 for a 0; the reliability bins hold every patient."""
    from sklearn.metrics import brier_score_loss  # pylint: disable=import-outside-toplevel
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
    p = np.array([0.05, 0.95, 0.9, 0.1, 0.5, 0.5, 0.97, 0.02, 0.6, 0.4])
    folds = np.array(list("0011223344"))
    summary, rows = signal_check.calibration(y, folds, p)
    assert summary["brier"] == pytest.approx(brier_score_loss(y, p), abs=1e-5)
    assert summary["confident_misses"] == 2 and summary["confident"] == 4
    assert sum(r["patients"] for r in rows) == len(y) and len(rows) == 10


def test_part_two_writes_calibration_and_prints_it(tmp_path, capsys):
    """calibration.csv has ten bins per C; reliability.png is drawn; the summary prints it."""
    labels, folds_csv = make(tmp_path / "emb", signal=1.0)
    summary = signal_check.run_information(tmp_path / "emb", tmp_path / "o", folds_csv=folds_csv,
                                           labels=labels, gain_permutations=20,
                                           knn_permutations=20, resamples=100)
    table = pd.read_csv(tmp_path / "o" / "calibration.csv")
    assert len(table) == 10 * len(signal_check.C_VALUES)
    assert (tmp_path / "o" / "reliability.png").stat().st_size > 0
    assert run.print_information(summary) == 0 and "calibration, C 0.01" in capsys.readouterr().out


# --- Part 5: simulated power --------------------------------------------------------------------

def test_cohorts_keep_hospital_shares_and_every_patient():
    """Above the real size every patient appears and each stratum keeps its share; below it,
    patients are drawn without replacement."""
    strata = np.array(list("aaaaaabbbc"))
    rng = np.random.default_rng(0)
    drawn = signal_check.power_cohort(strata, 20, rng)
    assert len(drawn) == 20 and set(drawn) == set(range(10))
    assert Counter(strata[drawn]) == {"a": 12, "b": 6, "c": 2}
    small = signal_check.power_cohort(strata, 5, rng)
    assert len(set(small)) == 5


def test_copies_of_a_patient_share_a_fold():
    """grouped_folds puts every copy of a patient in one fold and spreads both classes."""
    rng = np.random.default_rng(1)
    ids = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9] * 3)
    labels = np.array([0, 1] * 15)
    folds = signal_check.grouped_folds(ids, labels, rng)
    assert all(len(set(folds[ids == q])) == 1 for q in range(10))
    assert set(folds[labels == 1]) == set(folds[labels == 0]) == set("01234")


def test_generated_patients_keep_hospital_means_and_rates():
    """draw_gaussian: each stratum's share, methylation rate and mean are kept."""
    rng = np.random.default_rng(2)
    strata = np.repeat(np.array(["a", "b"]), [60, 40])
    y = np.r_[np.ones(30, int), np.zeros(30, int), np.ones(10, int), np.zeros(30, int)]
    z = rng.normal(size=(100, 6)) + np.where(strata == "a", 2.0, -2.0)[:, None]
    points, labels, ids = signal_check.draw_gaussian(signal_check.gaussian_model(z, y, strata),
                                                     1000, rng)
    assert len(points) == len(labels) == 1000 and len(set(ids)) == 1000
    assert labels[:600].mean() == pytest.approx(0.5) and labels[600:].mean() == pytest.approx(0.25)
    assert points[:600].mean() == pytest.approx(2.0, abs=0.2)
    assert points[600:].mean() == pytest.approx(-2.0, abs=0.2)


def test_power_rises_with_effect_and_cohort_size_and_the_null_holds(tmp_path, capsys):
    """A large planted shift is found nearly always, none rarely; generated cohorts gain power with
    size; the command writes the outputs and prints a summary."""
    labels, folds_csv = make(tmp_path / "emb", seed=15, patients=120)
    summary = signal_check.run_power(tmp_path / "emb", tmp_path / "o", folds_csv=folds_csv,
                                     labels=labels, effects=(0.5, 2.0), sizes=(60, 240),
                                     directions=("pc1",), replicates=40)
    table = pd.read_csv(tmp_path / "o" / "power.csv")
    big = table[(table["effect_sd"] == 2.0) & (table["patients"] == 240)]
    assert (big["power"] >= 0.9).all()
    small = table[(table["effect_sd"] == 0.5) & (table["test"] == "classifier")]
    assert small.sort_values("patients")["power"].is_monotonic_increasing
    assert all(rate <= 0.2 for rates in summary["null_rejection_rate"].values()
               for rate in rates.values())
    assert (tmp_path / "o" / "power.png").stat().st_size > 0
    assert run.print_power(summary) == 0 and "80% power, pc1 2.0 SD" in capsys.readouterr().out


def test_power_can_ignore_hospitals(tmp_path, capsys):
    """within_strata=False: one pooled stratum, a calibrated null on hospital-confounded data, and a
    large planted shift still found; the summary and printout say hospitals were ignored."""
    labels, folds_csv = make(tmp_path / "emb", seed=18, patients=120, site_shift=2.0,
                             site_rates=[0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
    summary = signal_check.run_power(tmp_path / "emb", tmp_path / "o", folds_csv=folds_csv,
                                     labels=labels, effects=(2.0,), sizes=(60, 240),
                                     directions=("pc1",), replicates=40, within_strata=False)
    assert summary["strata"] == 1 and summary["hospital_strata"] is False
    table = pd.read_csv(tmp_path / "o" / "power.csv")
    assert (table[table["patients"] == 240]["power"] >= 0.9).all()
    assert all(rate <= 0.2 for rates in summary["null_rejection_rate"].values()
               for rate in rates.values())
    assert run.print_power(summary) == 0 and "hospitals ignored" in capsys.readouterr().out


def test_mmd_matches_its_definition():
    """The vectorised unbiased MMD squared equals the double sums written out."""
    rng = np.random.default_rng(16)
    points = rng.normal(size=(12, 3))
    y = np.array([1] * 5 + [0] * 7)
    kernel = np.exp(-((points[:, None] - points[None]) ** 2).sum(-1) / 2)
    a, b = kernel[y == 1][:, y == 1], kernel[y == 0][:, y == 0]
    expected = ((a.sum() - np.trace(a)) / (5 * 4) + (b.sum() - np.trace(b)) / (7 * 6)
                - 2 * kernel[y == 1][:, y == 0].mean())
    assert signal_check.mmd_statistics(kernel, y)[0] == pytest.approx(expected)


def test_the_gaussian_model_reproduces_the_pooled_covariance():
    """scaled.T @ scaled equals the pooled within-stratum covariance, on a wide matrix."""
    rng = np.random.default_rng(17)
    strata = np.repeat(np.array(["a", "b", "c"]), [20, 15, 10])
    z = rng.normal(size=(45, 300))
    y = (rng.random(45) < 0.4).astype(int)
    model = signal_check.gaussian_model(z, y, strata)
    residuals = z - np.array([z[strata == s].mean(axis=0) for s in strata])
    expected = residuals.T @ residuals / (45 - 3)
    assert np.allclose(model["scaled"].T @ model["scaled"], expected, atol=1e-8)
