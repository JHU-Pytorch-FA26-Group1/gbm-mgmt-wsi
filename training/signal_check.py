"""Is there any label signal in the frozen embeddings? Non-parametric tests at the patient level.

Part 1 of the signal analysis. The unit is the patient (the mean of its tile embeddings): tiles of
one patient are not independent, so tile-level tests would overstate significance. Three tests, each
with a permutation null that shuffles labels within each hospital (TCGA tissue source site; CPTAC is
one stratum), so a hospital whose methylation rate differs cannot pass for signal:

- features: each of the 1,536 features' AUROC for the label (the Mann-Whitney U statistic divided by
  n1 * n0). Per-feature permutation p-values, Benjamini-Hochberg q-values over all features, and a
  family-wise test of the largest |AUROC - 0.5| (max-statistic permutation null). The asymptotic
  Mann-Whitney p-value (no strata) is listed for reference;
- energy: the energy distance between the two groups' patients, on z-scored features and on their
  top 10 and 50 principal components (fitted on all patients, without labels). Equal distributions
  give 0; any difference in location, spread or shape gives a positive value;
- mmd: the unbiased maximum mean discrepancy (squared) with a Gaussian kernel whose bandwidth is the
  median pairwise distance, on the same views and all patients at once (not fold by fold);
- classifier: the pooled out-of-fold AUROC of L2 logistic regression on patient means with one fixed
  C (no tuning, so permuting the labels gives an exact null), over the fold map's TCGA folds, or a
  seeded stratified 5-fold split for CPTAC.

p-values are (1 + permuted values at least as extreme) / (1 + permutations). The cohort is chosen
as in probe.py: labels, fold map, optional tile list, then --source. Run it with IDH status as the
label, as a positive control: tests that cannot find IDH cannot be trusted when they find nothing
for MGMT.

The output folder holds features.csv (per feature), summary.json (every test, counts and settings),
features.png (per-feature AUROCs against the permutation band) and record.json (inputs and hashes).

Part 2 (run_information): how much label information is there? On the same cohort and permutations:
- information gain: per patient, the log loss (bits) of the training folds' prevalence minus that
  of out-of-fold logistic-regression probabilities (unweighted, so they stay calibrated), for each C
  in C_VALUES; mean with a patient-bootstrap interval and a permutation p-value. It is the
  information a linear read-out recovers on new patients (a lower bound on the mutual information);
- k-nearest-neighbour mutual information between the label and the top principal components
  (z-scored), with Ross's (2014) estimator for a continuous vector and a discrete label
  (scikit-learn's mutual_info_classif applies it to one feature at a time); kNN estimates are biased
  in several dimensions, so each comes with its permutation null, and observed minus the null mean
  is reported;
- a conversion table between bits, AUROC and Cohen's d for two normal classes with the cohort's
  prevalence (binormal_information), and the AUROC equivalent of each gain's upper bound;
- calibration of the same out-of-fold probabilities, for each C: Brier score against the prevalence
  baseline, predictions below 0.10 or above 0.90 that were wrong, and a 10-bin reliability table.
Written to information.json, conversion.csv, calibration.csv and reliability.png, with record.json.

Part 3 (run_samples): how many patients would a signal of a given size need?
- analytic, at the cohort's prevalence, for each AUROC in TARGET_AUROCS: the Hanley-McNeil sample
  size (one-sided alpha, power), and the information-theory estimate from Stein's lemma: the best
  possible test, one that knew both distributions, still needs about ln(1/beta) / I patients, where
  I is the information per patient (nats) of that AUROC (binormal_information) and
  beta = 1 - power.
  The second is optimistic by construction: real tests estimate the distributions;
- empirical learning curves: the fixed-C patient-mean classifier trained on FRACTIONS of each
  training fold (stratified draws, `draws` per fraction) and scored on the held-out fold (pooled
  AUROC per draw); an inverse power law AUROC(n) = a - b * n^(-c) fitted to the means, and the
  training size it would need for each target AUROC below its plateau a. A flat, noisy curve can
  still fit a slow rise towards a high plateau, so sizes are extrapolated only when AUROC rises with
  log(training patients) (slope > 0, p < 0.05) and only up to EXTRAPOLATION_LIMIT times the largest
  training size seen. The draws share their test folds, so the regression p over all draws is too
  small; the decision uses a permutation p instead: the slope of the mean curve against the same
  slope with labels shuffled within hospital (trend_permutations, trend_draws per fraction).
Written to sample_size.csv, learning_curve.csv, samples.json and samples.png, with record.json.

Part 4 (run_equivalence): can a signal of a given size be ruled out? For each margin d in MARGINS,
the null is "AUROC >= d" and the alternative "AUROC < d" (a one-sided equivalence test): the
signal is ruled out at d when the one-sided `level` upper bound on AUROC lies below d. The AUROC is
the pooled out-of-fold AUROC of the Part 1 classifier, for each C in C_VALUES (the given C is the
primary one, chosen before looking). Two upper bounds per C: DeLong's variance
(fast midrank form, Sun & Xu 2014) with a normal tail, and the percentile of a patient bootstrap
that keeps both class counts; a margin counts as ruled out only when both bounds lie below it.
Ruling a margin out for every C at once is an intersection-union test, so it needs no correction
for the five C values. The bounds treat the out-of-fold scores as fixed, so they cover this
classifier trained on the training folds' patients, not every model the features could support.
Written to equivalence.csv (one row per C and margin) and equivalence.json, with record.json.

Part 5 (run_power): how often would our tests find a planted effect of a given size? Each replicate
draws a cohort, labels it with no signal (keeping each hospital's methylation rate), shifts the
1s by d standard deviations along one direction (PC1 or PC5 of the z-scored patient means, fitted
without labels, or a seeded random direction), and runs the Part 1 classifier test (fixed C,
5-fold CV, folds that keep copies of a patient together) and the energy distance on the top 10
components. A replicate counts as detected when it beats the 95th percentile of unshifted cohorts
of the same size; a second set of unshifted cohorts gives the null rejection rate (near 0.05).
The AUROC along the direction, Phi(d / sqrt 2), puts d on the AUROC scale. Cohorts come from
--generator gaussian (default): new patients drawn from each hospital's mean and the pooled
within-hospital covariance of the real patients, so a larger cohort holds new patients; or
resample: real patients, reused above the cohort size, which adds no information (power then
stays flat beyond the real size). Power has a Wilson 95% Monte Carlo interval.
Written to power.csv, power.json and power.png, with record.json.
"""
# pylint: disable=too-many-lines
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from common import read_folds, sha256_file
from training import labels as label_tools, metrics, probe

PCA_SIZES = (10, 50)
CPTAC_FOLDS = 5
C_VALUES = (0.0001, 0.001, 0.01, 0.1, 1.0)
KNN_SIZES = (5, 10)
NEIGHBOURS = 3
TARGET_AUROCS = (0.52, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.84)
FRACTIONS = (0.2, 0.4, 0.6, 0.8, 1.0)
EXTRAPOLATION_LIMIT = 100
MARGINS = (0.55, 0.6, 0.65)
CALIBRATION_BINS = 10
CONFIDENT = 0.10
POWER_EFFECTS = (0.35, 0.65, 1.0)
POWER_SIZES = (149, 200, 300, 500)
POWER_DIRECTIONS = ("pc1", "pc5", "random")
ENERGY_COMPONENTS = 10


def cohort(embeddings_dir, folds_csv, labels, source, tile_lists=None):
    """(patient IDs, patient-mean features, 0/1 labels, strata, folds, facts) for one source."""
    # pylint: disable=too-many-locals
    features, tiles, tile_facts, embedding_facts = probe.load_inputs(embeddings_dir, tile_lists)
    folds = read_folds(folds_csv)
    label_tools.check_against_folds(labels, folds)
    features, tiles, not_in_folds = probe.keep_folded(features, tiles, folds)
    keep = (tiles["source"] == source).to_numpy()
    if not keep.any():
        raise ValueError(f"no {source} patient with tiles in the fold map")
    ids, means = probe.patient_means(features[keep], tiles["patient_id"].to_numpy()[keep])
    y = np.array([labels[p] for p in ids], dtype=int)
    if y.min() == y.max():
        raise ValueError(f"only one class among the {source} patients")
    fold_of = {patient: fold for (_, patient), fold in folds.items()}
    strata = np.array([probe.site_of(source, p) for p in ids])
    facts = {"tile_list": tile_facts, "embeddings": embedding_facts,
             "patients_not_in_folds": not_in_folds}
    return ids, means, y, strata, np.array([fold_of[p] for p in ids]), facts


def permutations(y, strata, count, seed, within=True):
    """`count` relabellings of y (rows), each shuffling labels within every stratum (or overall)."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)] if within \
        else [np.arange(len(y))]
    out = np.empty((count, len(y)), dtype=np.int8)
    for row in range(count):
        shuffled = y.copy()
        for index in groups:
            shuffled[index] = y[rng.permutation(index)]
        out[row] = shuffled
    return out


def p_value(observed, null):
    """(1 + null values >= observed) / (1 + len(null))."""
    return (1 + np.count_nonzero(np.asarray(null) >= observed)) / (1 + len(null))


def feature_aurocs(ranks, labels):
    """AUROC of every feature column for each 0/1 label row (rows x features), from column ranks."""
    labels = np.atleast_2d(labels).astype(float)
    positives = labels.sum(axis=1, keepdims=True)
    negatives = labels.shape[1] - positives
    u = labels @ ranks - positives * (positives + 1) / 2
    return u / (positives * negatives)


def bh_qvalues(p):
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    scaled = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(scaled[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def feature_test(means, y, null_labels):
    """(per-feature table, summary) for the per-feature rank test."""
    # pylint: disable=too-many-locals
    from scipy.stats import mannwhitneyu, rankdata  # pylint: disable=import-outside-toplevel
    ranks = rankdata(means, axis=0)
    observed = feature_aurocs(ranks, y)[0]
    null = feature_aurocs(ranks, null_labels)
    effect, null_effect = np.abs(observed - 0.5), np.abs(null - 0.5)
    p_perm = (1 + (null_effect >= effect).sum(axis=0)) / (1 + len(null))
    p_mwu = mannwhitneyu(means[y == 1], means[y == 0], axis=0).pvalue
    q = bh_qvalues(p_perm)
    table = pd.DataFrame({"feature": np.arange(means.shape[1]), "auroc": observed,
                          "p_permutation": p_perm, "q_bh": q, "p_mann_whitney": p_mwu})
    null_max = null_effect.max(axis=1)
    best = int(np.argmax(effect))
    summary = {
        "features": int(means.shape[1]),
        "q_below_0.05": int((q < 0.05).sum()), "q_below_0.10": int((q < 0.10).sum()),
        "largest_effect": {"feature": best, "auroc": round(float(observed[best]), 4),
                           "family_wise_p": p_value(effect[best], null_max)},
        "null_largest_effect_95th": round(float(np.quantile(null_max, 0.95)), 4),
        "auroc_range": [round(float(observed.min()), 4), round(float(observed.max()), 4)]}
    return table, summary, null


def energy_statistics(distances, labels):
    """Energy distance (V-statistic) between the 1s and 0s of each label row, given pairwise
    distances."""
    a = np.atleast_2d(labels).astype(float)
    b = 1 - a
    n1, n0 = a.sum(axis=1), b.sum(axis=1)
    through = a @ distances
    within_a = (through * a).sum(axis=1)
    between = (through * b).sum(axis=1)
    within_b = distances.sum() - within_a - 2 * between
    return 2 * between / (n1 * n0) - within_a / n1 ** 2 - within_b / n0 ** 2


def energy_test(means, y, null_labels):
    """{representation: {statistic, p}} for z-scored features and top principal components."""
    from scipy.spatial.distance import cdist  # pylint: disable=import-outside-toplevel
    from sklearn.decomposition import PCA  # pylint: disable=import-outside-toplevel
    spread = means.std(axis=0)
    z = (means - means.mean(axis=0)) / np.where(spread > 0, spread, 1)
    views = {"zscored_features": z}
    for size in PCA_SIZES:
        if size < min(z.shape):
            views[f"pca_{size}"] = PCA(n_components=size, random_state=0).fit_transform(z)
    result = {}
    for name, view in views.items():
        distances = cdist(view, view)
        observed = float(energy_statistics(distances, y)[0])
        null = energy_statistics(distances, null_labels)
        result[name] = {"statistic": round(observed, 5), "p": p_value(observed, null),
                        "null_95th": round(float(np.quantile(null, 0.95)), 5)}
    return result


def mmd_statistics(kernel, labels):
    """Unbiased MMD squared between the 1s and 0s of each label row, given a kernel matrix."""
    kernel = np.array(kernel, dtype=float)
    np.fill_diagonal(kernel, 0)
    a = np.atleast_2d(labels).astype(float)
    b = 1 - a
    n1, n0 = a.sum(axis=1), b.sum(axis=1)
    through = a @ kernel
    within_a = (through * a).sum(axis=1)
    between = (through * b).sum(axis=1)
    within_b = kernel.sum() - within_a - 2 * between
    return within_a / (n1 * (n1 - 1)) + within_b / (n0 * (n0 - 1)) - 2 * between / (n1 * n0)


def mmd_test(means, y, null_labels):
    """{representation: {statistic, bandwidth, p}}: unbiased MMD squared with a Gaussian kernel
    (bandwidth = median pairwise distance) on all patients at once, on the same views as
    energy_test."""
    # pylint: disable=too-many-locals
    from scipy.spatial.distance import cdist  # pylint: disable=import-outside-toplevel
    from sklearn.decomposition import PCA  # pylint: disable=import-outside-toplevel
    spread = means.std(axis=0)
    z = (means - means.mean(axis=0)) / np.where(spread > 0, spread, 1)
    views = {"zscored_features": z}
    for size in PCA_SIZES:
        if size < min(z.shape):
            views[f"pca_{size}"] = PCA(n_components=size, random_state=0).fit_transform(z)
    result = {}
    for name, view in views.items():
        distances = cdist(view, view)
        bandwidth = float(np.median(distances[np.triu_indices(len(view), 1)]))
        kernel = np.exp(-distances ** 2 / (2 * bandwidth ** 2))
        observed = float(mmd_statistics(kernel, y)[0])
        null = mmd_statistics(kernel, null_labels)
        result[name] = {"statistic": round(observed, 6), "bandwidth": round(bandwidth, 4),
                        "p": p_value(observed, null),
                        "null_95th": round(float(np.quantile(null, 0.95)), 6)}
    return result


def fold_split(y, folds, source, seed):
    """Fold of each patient: the fold map's for TCGA, a seeded stratified split for CPTAC."""
    if source == "TCGA":
        return folds
    from sklearn.model_selection import StratifiedKFold  # pylint: disable=import-outside-toplevel
    out = np.empty(len(y), dtype=object)
    split = StratifiedKFold(CPTAC_FOLDS, shuffle=True, random_state=seed)
    for number, (_, test) in enumerate(split.split(np.zeros(len(y)), y)):
        out[test] = str(number)
    return out


def cv_probabilities(means, y, folds, c_value, balanced=True):
    """Out-of-fold probabilities of standardized L2 logistic regression with a fixed C."""
    # pylint: disable=import-outside-toplevel
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    scores = np.empty(len(y))
    for fold in np.unique(folds):
        test = folds == fold
        if y[~test].min() == y[~test].max():
            raise ValueError(f"fold {fold}: training patients have one class")
        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=c_value, class_weight="balanced" if balanced else None, max_iter=5000))
        model.fit(means[~test], y[~test])
        scores[test] = model.predict_proba(means[test])[:, 1]
    return scores


def cv_auroc(means, y, folds, c_value):
    """Pooled out-of-fold AUROC of standardized L2 logistic regression with a fixed C."""
    return metrics.auroc(y, cv_probabilities(means, y, folds, c_value))


def classifier_test(means, y, folds, null_labels, c_value):
    """{auroc, p, null_95th, permutations, c} for the fixed-C classifier."""
    observed = cv_auroc(means, y, folds, c_value)
    null = np.array([cv_auroc(means, labels, folds, c_value) for labels in null_labels])
    return {"auroc": round(float(observed), 4), "p": p_value(observed, null),
            "null_95th": round(float(np.quantile(null, 0.95)), 4), "permutations": len(null),
            "c": c_value}


def feature_plot(table, null, path):
    """Histogram of the per-feature AUROCs with the permutation band of the most extreme feature."""
    import matplotlib  # pylint: disable=import-outside-toplevel
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel
    band = float(np.quantile(np.abs(null - 0.5).max(axis=1), 0.95))
    figure, axis = plt.subplots(figsize=(7, 3.5))
    axis.hist(table["auroc"], bins=60, color="#4a6fa5")
    for edge in (0.5 - band, 0.5 + band):
        axis.axvline(edge, color="#b03a2e", linestyle="--", linewidth=1)
    axis.set_xlabel("per-feature AUROC (patient means)")
    axis.set_ylabel("features")
    axis.set_title("Dashed: 95% of the largest |AUROC - 0.5| under shuffled labels", fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def entropy_bits(prevalence):
    """Entropy (bits) of a 0/1 label with the given prevalence."""
    p = np.clip(prevalence, 1e-12, 1 - 1e-12)
    return float(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)))


def binormal_information(auroc, prevalence):
    """Mutual information (bits) between a 0/1 label and a score that is N(0, 1) for 0s and N(d, 1)
    for 1s, where AUROC = Phi(d / sqrt 2)."""
    # pylint: disable=import-outside-toplevel
    from scipy.integrate import quad
    from scipy.stats import norm
    if auroc <= 0.5:
        return 0.0
    d = np.sqrt(2) * norm.ppf(auroc)

    def remaining(x):
        one, zero = prevalence * norm.pdf(x, d), (1 - prevalence) * norm.pdf(x, 0)
        return (one + zero) * entropy_bits(one / (one + zero))
    return entropy_bits(prevalence) - quad(remaining, -12, d + 12, limit=200)[0]


def auroc_for_information(bits, prevalence):
    """The AUROC whose binormal information equals `bits` (0.5 for 0 or less)."""
    from scipy.optimize import brentq  # pylint: disable=import-outside-toplevel
    if bits <= 0:
        return 0.5
    if bits >= entropy_bits(prevalence):
        return 1.0
    return brentq(lambda a: binormal_information(a, prevalence) - bits, 0.5, 1 - 1e-9)


def ross_information(points, y, neighbours=NEIGHBOURS):
    """Mutual information (nats) between continuous points (n x d) and a discrete label: Ross
    (2014), with the max-norm; not clipped at 0, so a permutation null can be compared."""
    # pylint: disable=too-many-locals
    # pylint: disable=import-outside-toplevel
    from scipy.special import digamma
    from sklearn.neighbors import KDTree, NearestNeighbors
    points = np.asarray(points, dtype=float).reshape(len(y), -1)
    radius, k_all, counts = (np.zeros(len(y)) for _ in range(3))
    for label in np.unique(y):
        mask = y == label
        counts[mask] = mask.sum()
        if mask.sum() > 1:
            k = min(neighbours, int(mask.sum()) - 1)
            found = NearestNeighbors(n_neighbors=k, metric="chebyshev").fit(points[mask])
            radius[mask] = np.nextafter(found.kneighbors()[0][:, -1], 0)
            k_all[mask] = k
    keep = counts > 1
    tree = KDTree(points[keep], metric="chebyshev")
    within = tree.query_radius(points[keep], radius[keep], count_only=True)
    return float(digamma(keep.sum()) + digamma(k_all[keep]).mean()
                 - digamma(counts[keep]).mean() - digamma(within).mean())


def per_patient_gain(y, folds, probabilities):
    """Bits saved per patient: log loss of the training folds' prevalence minus the model's."""
    base = np.empty(len(y))
    for fold in np.unique(folds):
        test = folds == fold
        base[test] = y[~test].mean()

    def loss(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return -(y * np.log2(p) + (1 - y) * np.log2(1 - p))
    return loss(base) - loss(probabilities)


def calibration(y, folds, probabilities, bins=CALIBRATION_BINS, confident=CONFIDENT):
    """({brier, brier_baseline, confident, confident_misses}, reliability rows) for out-of-fold
    probabilities; the baseline predicts each fold's training prevalence, as per_patient_gain."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    base = np.empty(len(y))
    for fold in np.unique(folds):
        test = folds == fold
        base[test] = y[~test].mean()
    sure = (p < confident) | (p > 1 - confident)
    wrong = ((p < confident) & (y == 1)) | ((p > 1 - confident) & (y == 0))
    summary = {"brier": round(float(np.mean((p - y) ** 2)), 5),
               "brier_baseline": round(float(np.mean((base - y) ** 2)), 5),
               "confident": int(sure.sum()), "confident_misses": int(wrong.sum())}
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    rows = [{"bin_low": round(float(edges[b]), 2), "bin_high": round(float(edges[b + 1]), 2),
             "patients": int((which == b).sum()),
             "mean_predicted": (round(float(p[which == b].mean()), 4)
                                if (which == b).any() else None),
             "observed_rate": (round(float(y[which == b].mean()), 4)
                               if (which == b).any() else None)}
            for b in range(bins)]
    return summary, rows


def reliability_plot(gains, path):
    """One panel per C: observed rate against mean prediction per bin, point area = patients."""
    import matplotlib  # pylint: disable=import-outside-toplevel
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel
    figure, axes = plt.subplots(1, len(gains), figsize=(3 * len(gains), 3.2), sharey=True)
    for axis, (c_value, gain) in zip(np.atleast_1d(axes), gains.items()):
        rows = [r for r in gain["reliability"] if r["patients"]]
        axis.plot([0, 1], [0, 1], color="grey", linestyle=":", linewidth=1)
        axis.scatter([r["mean_predicted"] for r in rows], [r["observed_rate"] for r in rows],
                     s=[8 + 4 * r["patients"] for r in rows], color="#4a6fa5", alpha=0.8)
        misses = gain["calibration"]["confident_misses"]
        axis.set_title(f"C {c_value}: {misses} confident misses", fontsize=9)
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_xlabel("mean predicted")
    np.atleast_1d(axes)[0].set_ylabel("observed methylated rate")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def information_gain(means, y, folds, null_labels, c_values, resamples, seed):
    """{C: gain, interval, p, null 95th, calibration, reliability} for the information a linear
    read-out recovers, and how well calibrated its probabilities are."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(y), size=(resamples, len(y)))
    out = {}
    for c_value in c_values:
        probabilities = cv_probabilities(means, y, folds, c_value, False)
        gains = per_patient_gain(y, folds, probabilities)
        calibrated, reliability = calibration(y, folds, probabilities)
        boot = gains[draws].mean(axis=1)
        null = np.array([per_patient_gain(lab, folds, cv_probabilities(
            means, lab, folds, c_value, False)).mean() for lab in null_labels])
        out[str(c_value)] = {
            "bits_per_patient": round(float(gains.mean()), 5),
            "interval": [round(float(q), 5) for q in np.quantile(boot, [0.025, 0.975])],
            "p": p_value(gains.mean(), null), "null_95th": round(float(np.quantile(null, 0.95)), 5),
            "calibration": calibrated, "reliability": reliability}
    return out


def knn_information(means, y, null_labels):
    """{view: bits, null mean, null 95th, excess over the null mean, p} on top components."""
    from sklearn.decomposition import PCA  # pylint: disable=import-outside-toplevel
    spread = means.std(axis=0)
    z = (means - means.mean(axis=0)) / np.where(spread > 0, spread, 1)
    out = {}
    for size in KNN_SIZES:
        if size >= min(z.shape):
            continue
        components = PCA(n_components=size, random_state=0).fit_transform(z)
        components /= components.std(axis=0)
        observed = ross_information(components, y) / np.log(2)
        null = np.array([ross_information(components, lab) for lab in null_labels]) / np.log(2)
        out[f"pca_{size}"] = {"bits": round(observed, 5), "null_mean": round(float(null.mean()), 5),
                              "null_95th": round(float(np.quantile(null, 0.95)), 5),
                              "excess_bits": round(observed - float(null.mean()), 5),
                              "p": p_value(observed, null)}
    return out


def conversion_table(prevalence):
    """Rows of AUROC, Cohen's d and binormal information (bits) at the cohort's prevalence."""
    from scipy.stats import norm  # pylint: disable=import-outside-toplevel
    return pd.DataFrame([{"auroc": a, "cohens_d": round(float(np.sqrt(2) * norm.ppf(a)), 3),
                          "bits": round(binormal_information(a, prevalence), 5)}
                         for a in (0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)])


def run_information(embeddings_dir, out, *, folds_csv, labels, source="TCGA", tile_lists=None,
                    gain_permutations=200, knn_permutations=1000, resamples=2000,
                    c_values=C_VALUES, seed=0, within_strata=True):
    """Part 2: information gain and kNN mutual information; write the folder, return the summary."""
    # pylint: disable=too-many-arguments,too-many-locals
    started = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    ids, means, y, strata, folds, facts = cohort(embeddings_dir, folds_csv, labels, source,
                                                 tile_lists)
    null_labels = permutations(y, strata, max(gain_permutations, knn_permutations), seed,
                               within_strata)
    split = fold_split(y, folds, source, seed)
    prevalence = float(y.mean())
    gains = information_gain(means, y, split, null_labels[:gain_permutations], c_values,
                             resamples, seed)
    for gain in gains.values():
        gain["upper_bound_auroc"] = round(auroc_for_information(gain["interval"][1], prevalence), 4)
    summary = {
        "source": source, "patients": len(ids), "positives": int(y.sum()),
        "prevalence": round(prevalence, 4),
        "label_entropy_bits": round(entropy_bits(prevalence), 5),
        "within_strata": within_strata, "information_gain": gains,
        "knn_information": knn_information(means, y, null_labels[:knn_permutations])}
    (out / "information.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    conversion_table(prevalence).to_csv(out / "conversion.csv", index=False)
    pd.DataFrame([{"c": c_value, **row} for c_value, gain in gains.items()
                  for row in gain["reliability"]]).to_csv(out / "calibration.csv", index=False)
    reliability_plot(gains, out / "reliability.png")
    (out / "record.json").write_text(json.dumps({
        "part": "information", "gain_permutations": gain_permutations,
        "knn_permutations": knn_permutations, "resamples": resamples, "c_values": list(c_values),
        "knn_sizes": list(KNN_SIZES), "neighbours": NEIGHBOURS, "seed": seed, **facts,
        "folds_csv": str(folds_csv), "folds_csv_sha256": sha256_file(folds_csv),
        "labels_sha256": probe.labels_hash(labels), "patients": list(map(str, ids)),
        "seconds": round(time.perf_counter() - started, 1),
        "finished_at_utc": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
    return summary


def auroc_variance(auroc, positives, negatives):
    """Hanley-McNeil (1982) variance of an AUROC estimate."""
    q1, q2 = auroc / (2 - auroc), 2 * auroc ** 2 / (1 + auroc)
    return (auroc * (1 - auroc) + (positives - 1) * (q1 - auroc ** 2)
            + (negatives - 1) * (q2 - auroc ** 2)) / (positives * negatives)


def detectable(auroc, positives, negatives, alpha=0.05, power=0.8):
    """Whether a one-sided test of AUROC > 0.5 reaches `power` at `alpha` (Hanley-McNeil)."""
    from scipy.stats import norm  # pylint: disable=import-outside-toplevel
    return auroc - 0.5 >= (norm.ppf(1 - alpha) * np.sqrt(auroc_variance(0.5, positives, negatives))
                           + norm.ppf(power) * np.sqrt(auroc_variance(auroc, positives, negatives)))


def hanley_mcneil_patients(auroc, prevalence, alpha=0.05, power=0.8, limit=100000):
    """The fewest patients (at `prevalence`) for which AUROC `auroc` is detectable."""
    for total in range(4, limit):
        positives = round(total * prevalence)
        negatives = total - positives
        if min(positives, negatives) >= 2 and detectable(auroc, positives, negatives, alpha, power):
            return total
    return None


def smallest_detectable(positives, negatives, alpha=0.05, power=0.8):
    """The smallest AUROC (to 0.001) detectable with these patients."""
    for thousandths in range(501, 1000):
        if detectable(thousandths / 1000, positives, negatives, alpha, power):
            return thousandths / 1000
    return None


def stein_patients(auroc, prevalence, power=0.8):
    """ln(1 / (1 - power)) / I, with I the binormal information (nats) per patient at `auroc`."""
    information = binormal_information(auroc, prevalence) * np.log(2)
    return float(np.log(1 / (1 - power)) / information) if information > 0 else None


def sample_size_table(prevalence, alpha=0.05, power=0.8):
    """Rows of AUROC, information per patient and both patient estimates."""
    rows = []
    for auroc in TARGET_AUROCS:
        stein = stein_patients(auroc, prevalence, power)
        bits = binormal_information(auroc, prevalence)
        needed = hanley_mcneil_patients(auroc, prevalence, alpha, power)
        rows.append({"auroc": auroc, "bits_per_patient": round(bits, 5),
                     "patients_hanley_mcneil": needed,
                     "patients_stein_bound": None if stein is None else int(np.ceil(stein))})
    return pd.DataFrame(rows)


def stratified_subset(y, rows, fraction, rng):
    """A random `fraction` of `rows`, taken within each class (at least 2 per class)."""
    chosen = []
    for label in (0, 1):
        members = rows[y[rows] == label]
        take = max(2, round(fraction * len(members)))
        chosen.append(rng.choice(members, size=min(take, len(members)), replace=False))
    return np.concatenate(chosen)


def learning_curve(means, y, folds, c_value, fractions, draws, seed):
    """Rows of fraction, mean training patients, draw and pooled held-out AUROC."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    # pylint: disable=import-outside-toplevel
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    rows = []
    for fraction in fractions:
        for draw in range(draws if fraction < 1 else 1):
            scores, sizes = np.empty(len(y)), []
            for fold in np.unique(folds):
                test = folds == fold
                train = stratified_subset(y, np.flatnonzero(~test), fraction, rng)
                model = make_pipeline(StandardScaler(), LogisticRegression(
                    C=c_value, class_weight="balanced", max_iter=5000))
                model.fit(means[train], y[train])
                scores[test] = model.predict_proba(means[test])[:, 1]
                sizes.append(len(train))
            rows.append({"fraction": fraction, "training_patients": float(np.mean(sizes)),
                         "draw": draw, "auroc": metrics.auroc(y, scores)})
    return pd.DataFrame(rows)


def power_law_fit(curve):
    """{a, b, c} of AUROC(n) = a - b * n^(-c) fitted to the mean AUROC per fraction, or None."""
    from scipy.optimize import curve_fit  # pylint: disable=import-outside-toplevel
    means = curve.groupby("training_patients")["auroc"].mean()
    try:
        (a, b, c), _ = curve_fit(lambda n, a, b, c: a - b * n ** (-c), means.index.to_numpy(),
                                 means.to_numpy(), p0=(0.7, 1.0, 0.5),
                                 bounds=([0.5, 0.0, 0.01], [1.0, 100.0, 2.0]), maxfev=20000)
    except (RuntimeError, ValueError):
        return None
    return {"a": round(float(a), 4), "b": round(float(b), 4), "c": round(float(c), 4)}


def trend(curve):
    """{slope, p}: least-squares slope of AUROC on ln(training patients) over every draw."""
    from scipy.stats import linregress  # pylint: disable=import-outside-toplevel
    result = linregress(np.log(curve["training_patients"]), curve["auroc"])
    return {"slope_per_ln_patients": round(float(result.slope), 5), "p": float(result.pvalue)}


def curve_slope(curve):
    """Least-squares slope of the mean AUROC per fraction on ln(mean training patients)."""
    means = curve.groupby("fraction").agg(n=("training_patients", "mean"), auroc=("auroc", "mean"))
    return float(np.polyfit(np.log(means["n"]), means["auroc"], 1)[0])


def trend_permutation(means, y, folds, null_labels, c_value, fractions, draws, seed):
    """{slope, p, permutations, draws}: the learning curve's slope (curve_slope, `draws` per
    fraction) against the same slope with shuffled labels, so the draws' shared test folds do
    not overstate significance."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    observed = curve_slope(learning_curve(means, y, folds, c_value, fractions, draws, seed))
    null = np.array([curve_slope(learning_curve(means, labels, folds, c_value, fractions, draws,
                                                seed + 1 + i))
                     for i, labels in enumerate(null_labels)])
    return {"slope_per_ln_patients": round(observed, 5), "p": float(p_value(observed, null)),
            "permutations": len(null), "draws": draws}


def patients_for(fit, target, rising, largest):
    """Training patients at which the fitted curve reaches `target`; None when the curve does not
    rise, never reaches it, or only beyond EXTRAPOLATION_LIMIT times the largest size seen."""
    if not rising or fit is None or fit["a"] <= target or fit["b"] == 0:
        return None
    patients = float((fit["b"] / (fit["a"] - target)) ** (1 / fit["c"]))
    return patients if patients <= EXTRAPOLATION_LIMIT * largest else None


def samples_plot(table, curve, fit, path):
    """Left: patients needed against AUROC (both estimates); right: the learning curve and fit."""
    import matplotlib  # pylint: disable=import-outside-toplevel
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8))
    left.plot(table["auroc"], table["patients_hanley_mcneil"], "o-", label="Hanley-McNeil")
    left.plot(table["auroc"], table["patients_stein_bound"], "s--",
              label="Stein bound (optimistic)")
    left.set_yscale("log")
    left.set_xlabel("true AUROC")
    left.set_ylabel("patients needed (80% power)")
    left.legend(fontsize=8)
    summary = curve.groupby("training_patients")["auroc"].agg(["mean", "std"]).fillna(0)
    right.errorbar(summary.index, summary["mean"], yerr=summary["std"], fmt="o", capsize=3)
    if fit is not None:
        grid = np.linspace(summary.index.min(), summary.index.max() * 3, 100)
        right.plot(grid, fit["a"] - fit["b"] * grid ** (-fit["c"]), "-", color="#b03a2e")
    right.axhline(0.5, color="grey", linestyle=":")
    right.set_xlabel("training patients")
    right.set_ylabel("held-out AUROC")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def run_samples(embeddings_dir, out, *, folds_csv, labels, source="TCGA", tile_lists=None,
                fractions=FRACTIONS, draws=30, c_value=0.01, alpha=0.05, power=0.8, seed=0,
                trend_permutations=100, trend_draws=5, within_strata=True):
    """Part 3: sample sizes and learning curves; write the folder, return the summary."""
    # pylint: disable=too-many-arguments,too-many-locals
    started = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    ids, means, y, strata, folds, facts = cohort(embeddings_dir, folds_csv, labels, source,
                                                 tile_lists)
    prevalence = float(y.mean())
    table = sample_size_table(prevalence, alpha, power)
    split = fold_split(y, folds, source, seed)
    curve = learning_curve(means, y, split, c_value, fractions, draws, seed)
    fit = power_law_fit(curve)
    slope = trend(curve)
    if trend_permutations:
        slope["permutation"] = trend_permutation(
            means, y, split, permutations(y, strata, trend_permutations, seed, within_strata),
            c_value, fractions, trend_draws, seed)
        rising = bool(slope["permutation"]["slope_per_ln_patients"] > 0
                      and slope["permutation"]["p"] < 0.05)
    else:
        rising = bool(slope["slope_per_ln_patients"] > 0 and slope["p"] < 0.05)
    largest = float(curve["training_patients"].max())
    by_fraction = curve.groupby("fraction").agg(training_patients=("training_patients", "mean"),
                                                auroc_mean=("auroc", "mean"),
                                                auroc_sd=("auroc", "std"))
    summary = {
        "source": source, "patients": len(ids), "positives": int(y.sum()),
        "prevalence": round(prevalence, 4), "alpha": alpha, "power": power,
        "smallest_detectable_auroc": smallest_detectable(int(y.sum()), int(len(y) - y.sum()),
                                                         alpha, power),
        "learning_curve": {str(f): {k: round(float(v), 4) for k, v in row.items() if pd.notna(v)}
                           for f, row in by_fraction.iterrows()},
        "trend": slope, "rising": rising, "power_law": fit,
        "training_patients_for": {str(t): (None if patients_for(fit, t, rising, largest) is None
                                           else round(patients_for(fit, t, rising, largest)))
                                  for t in (0.6, 0.7, 0.8)}}
    table.to_csv(out / "sample_size.csv", index=False)
    curve.to_csv(out / "learning_curve.csv", index=False, float_format="%.5g")
    (out / "samples.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    samples_plot(table, curve, fit, out / "samples.png")
    (out / "record.json").write_text(json.dumps({
        "part": "samples", "fractions": list(fractions), "draws": draws, "c": c_value,
        "trend_permutations": trend_permutations, "trend_draws": trend_draws,
        "seed": seed, **facts, "folds_csv": str(folds_csv),
        "folds_csv_sha256": sha256_file(folds_csv), "labels_sha256": probe.labels_hash(labels),
        "patients": list(map(str, ids)), "seconds": round(time.perf_counter() - started, 1),
        "finished_at_utc": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
    return summary


def delong(labels, scores):
    """(AUROC, DeLong variance) from midranks (Sun & Xu 2014); ties count one half."""
    from scipy.stats import rankdata  # pylint: disable=import-outside-toplevel
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    positives, negatives = scores[labels == 1], scores[labels == 0]
    m, n = len(positives), len(negatives)
    if m < 2 or n < 2:
        raise ValueError("DeLong needs two patients of each class")
    pooled = rankdata(np.concatenate([positives, negatives]))
    within_positives, within_negatives = rankdata(positives), rankdata(negatives)
    auroc = (pooled[:m].sum() - m * (m + 1) / 2) / (m * n)
    v10 = (pooled[:m] - within_positives) / n
    v01 = 1 - (pooled[m:] - within_negatives) / m
    return float(auroc), float(v10.var(ddof=1) / m + v01.var(ddof=1) / n)


def bootstrap_aurocs(labels, scores, resamples, seed):
    """AUROCs of `resamples` patient bootstraps that keep the counts of both classes."""
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    rng = np.random.default_rng(seed)
    positives, negatives = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    draws = []
    for _ in range(resamples):
        index = np.concatenate([rng.choice(positives, len(positives)),
                                rng.choice(negatives, len(negatives))])
        draws.append(delong(labels[index], scores[index])[0])
    return np.array(draws)


def equivalence(labels, scores, margins=MARGINS, level=0.95, resamples=2000, seed=0):
    """{auroc, se, lower, upper_delong, upper_bootstrap, margins: {d: {p_delong, p_bootstrap,
    ruled_out}}} for one set of scores; `level` is one-sided."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    from scipy.stats import norm  # pylint: disable=import-outside-toplevel
    auroc, variance = delong(labels, scores)
    se = float(np.sqrt(variance))
    draws = bootstrap_aurocs(labels, scores, resamples, seed)
    upper_delong = auroc + norm.ppf(level) * se
    upper_bootstrap = float(np.quantile(draws, level))
    out = {"auroc": round(auroc, 4), "se": round(se, 4),
           "lower": round(auroc - norm.ppf(level) * se, 4),
           "upper_delong": round(upper_delong, 4), "upper_bootstrap": round(upper_bootstrap, 4),
           "margins": {}}
    for margin in margins:
        p_delong = float(norm.cdf((auroc - margin) / se)) if se > 0 else float(auroc >= margin)
        p_bootstrap = (1 + np.count_nonzero(draws >= margin)) / (1 + len(draws))
        out["margins"][str(margin)] = {
            "p_delong": round(p_delong, 5), "p_bootstrap": round(float(p_bootstrap), 5),
            "ruled_out": bool(max(upper_delong, upper_bootstrap) < margin)}
    return out


def run_equivalence(embeddings_dir, out, *, folds_csv, labels, source="TCGA", tile_lists=None,
                    margins=MARGINS, level=0.95, c_value=0.01, c_values=C_VALUES,
                    resamples=2000, seed=0):
    """Part 4: upper bounds on the classifier's AUROC; write the folder, return the summary."""
    # pylint: disable=too-many-arguments,too-many-locals
    started = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    ids, means, y, _, folds, facts = cohort(embeddings_dir, folds_csv, labels, source, tile_lists)
    split = fold_split(y, folds, source, seed)
    c_values = sorted(set(c_values) | {c_value})
    results = {str(c): equivalence(y, cv_probabilities(means, y, split, c), margins, level,
                                   resamples, seed)
               for c in c_values}
    rows = [{"c": c, "primary": float(c) == c_value,
             **{k: v for k, v in result.items() if k != "margins"},
             "margin": margin, **test}
            for c, result in results.items() for margin, test in result["margins"].items()]
    primary = results[str(c_value)]
    ruled = [m for m in margins if primary["margins"][str(m)]["ruled_out"]]
    summary = {
        "source": source, "patients": len(ids), "positives": int(y.sum()), "level": level,
        "primary_c": c_value, "primary": primary,
        "smallest_margin_ruled_out": min(ruled) if ruled else None,
        "ruled_out_for_every_c": {str(m): all(r["margins"][str(m)]["ruled_out"]
                                              for r in results.values()) for m in margins},
        "by_c": results}
    pd.DataFrame(rows).to_csv(out / "equivalence.csv", index=False)
    (out / "equivalence.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "record.json").write_text(json.dumps({
        "part": "equivalence", "margins": list(margins), "level": level, "c": c_value,
        "c_values": list(c_values), "resamples": resamples, "seed": seed, **facts,
        "folds_csv": str(folds_csv), "folds_csv_sha256": sha256_file(folds_csv),
        "labels_sha256": probe.labels_hash(labels), "patients": list(map(str, ids)),
        "seconds": round(time.perf_counter() - started, 1),
        "finished_at_utc": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
    return summary


def stratum_counts(strata, size):
    """{stratum: count} summing to `size`, in proportion to each stratum's share (largest
    remainders get the leftover patients)."""
    names, sizes = np.unique(strata, return_counts=True)
    exact = size * sizes / sizes.sum()
    counts = np.floor(exact).astype(int)
    for index in np.argsort(-(exact - counts))[:size - counts.sum()]:
        counts[index] += 1
    return dict(zip(names, counts))


def power_cohort(strata, size, rng):
    """Indices of `size` real patients drawn within each stratum in proportion to its share: every
    patient once and extra copies with replacement above the cohort size, a sample without
    replacement below it."""
    drawn = []
    for name, count in stratum_counts(strata, size).items():
        group = np.flatnonzero(strata == name)
        if count <= len(group):
            drawn.append(rng.choice(group, count, replace=False))
        else:
            drawn.append(np.concatenate([group, rng.choice(group, count - len(group))]))
    return np.concatenate(drawn)


def grouped_folds(patients, labels, rng, count=CPTAC_FOLDS):
    """Fold of each row: patients dealt over `count` folds within each class in a random order, so
    copies of one patient share a fold."""
    first = {}
    for patient, label in zip(patients, labels):
        first.setdefault(patient, label)
    fold_of = {}
    for label in (0, 1):
        members = [q for q, value in first.items() if value == label]
        for position, patient in enumerate(rng.permutation(members)):
            fold_of[patient] = str(position % count)
    return np.array([fold_of[q] for q in patients])


def power_directions(z, names, seed):
    """{name: (unit direction, SD of the patients' projections)}: label-free principal components
    of the z-scored patient means, or a seeded random direction."""
    from sklearn.decomposition import PCA  # pylint: disable=import-outside-toplevel
    pca = PCA(n_components=min(5, min(z.shape) - 1), random_state=0).fit(z)
    out = {}
    for name in names:
        if name == "random":
            vector = np.random.default_rng(seed).normal(size=z.shape[1])
        else:
            vector = pca.components_[int(name[2:]) - 1]
        vector = vector / np.linalg.norm(vector)
        out[name] = (vector, float((z @ vector).std()))
    return out


def gaussian_model(z, y, strata):
    """What draw_gaussian needs: each stratum's mean and methylation rate, and the pooled
    within-stratum covariance as scaled singular vectors (rank at most patients - strata)."""
    names = np.unique(strata)
    centres = {s: z[strata == s].mean(axis=0) for s in names}
    residuals = z - np.array([centres[s] for s in strata])
    dof = max(len(z) - len(names), 1)
    residuals = residuals.astype(np.float64)
    if not np.isfinite(residuals).all():
        raise ValueError("non-finite values in the patient means")
    # Singular vectors from the small patients x patients Gram matrix: the same result as an SVD of
    # the residuals, without the LAPACK SVD that can fail to converge on wide matrices.
    eigenvalues, left = np.linalg.eigh(residuals @ residuals.T)
    keep = eigenvalues > eigenvalues.max() * 1e-12
    values = np.sqrt(eigenvalues[keep])
    vectors = (residuals.T @ left[:, keep] / values).T
    return {"strata": strata, "centres": centres,
            "rates": {s: float(y[strata == s].mean()) for s in names},
            "scaled": (values[:, None] / np.sqrt(dof)) * vectors}


def draw_gaussian(model, size, rng):
    """(points, labels, patient ids) for `size` new patients: per stratum, its mean plus normal
    noise with the pooled covariance, and its methylation rate as an exact share of labels."""
    points, labels = [], []
    for name, count in stratum_counts(model["strata"], size).items():
        noise = rng.normal(size=(count, len(model["scaled"]))) @ model["scaled"]
        points.append(model["centres"][name] + noise)
        positives = int(round(count * model["rates"][name]))
        labels.append(rng.permutation(np.r_[np.ones(positives, int),
                                            np.zeros(count - positives, int)]))
    return np.vstack(points), np.concatenate(labels), np.arange(size)


def draw_resample(z, y, strata, size, rng):
    """(points, labels, patient ids) for `size` real patients (power_cohort), labelled by shuffling
    the real labels within strata at the patient level, so copies share a label."""
    shuffled = permutations(y, strata, 1, int(rng.integers(2 ** 31)))[0]
    drawn = power_cohort(strata, size, rng)
    return z[drawn], shuffled[drawn].astype(int), drawn


def power_statistics(cohort_points, shift, basis, c_value, rng):
    """(classifier AUROC, energy distance) for one simulated cohort (points, labels, patient ids)
    with `shift` added to the 1s."""
    from scipy.spatial.distance import cdist  # pylint: disable=import-outside-toplevel
    points, labels, ids = cohort_points
    points = points + np.outer(labels, shift)
    folds = grouped_folds(ids, labels, rng)
    auroc = cv_auroc(points, labels, folds, c_value)
    projected = (points - basis["mean"]) @ basis["components"].T
    energy = float(energy_statistics(cdist(projected, projected), labels)[0])
    return auroc, energy


def wilson(successes, trials, z_value=1.96):
    """The Wilson 95% interval of a proportion."""
    if trials == 0:
        return (0.0, 1.0)
    share = successes / trials
    centre = (share + z_value ** 2 / (2 * trials)) / (1 + z_value ** 2 / trials)
    half = z_value * np.sqrt(share * (1 - share) / trials + z_value ** 2 / (4 * trials ** 2)) \
        / (1 + z_value ** 2 / trials)
    return (max(0.0, centre - half), min(1.0, centre + half))


def power_simulation(z, y, strata, *, effects, sizes, directions, replicates, c_value, seed,
                     generator="gaussian"):
    """(rows, null thresholds, null rejection rates): power of the classifier and energy tests for
    each direction, effect (SD) and cohort size, against the 95th percentile of unshifted cohorts
    of that size; the null rate comes from a second, independent set of unshifted cohorts."""
    # pylint: disable=too-many-arguments,too-many-locals
    from scipy.stats import norm  # pylint: disable=import-outside-toplevel
    from sklearn.decomposition import PCA  # pylint: disable=import-outside-toplevel
    from tqdm import tqdm  # pylint: disable=import-outside-toplevel
    rng = np.random.default_rng(seed)
    pca = PCA(n_components=min(ENERGY_COMPONENTS, min(z.shape) - 1), random_state=0).fit(z)
    basis = {"mean": pca.mean_, "components": pca.components_}
    axes = power_directions(z, directions, seed)
    model = gaussian_model(z, y, strata) if generator == "gaussian" else None

    def draw(size):
        if model is not None:
            return draw_gaussian(model, size, rng)
        return draw_resample(z, y, strata, size, rng)

    zero = np.zeros(z.shape[1])
    tests = ("classifier", "energy")
    thresholds, null_rates, rows = {}, {}, []
    with tqdm(total=len(sizes) * (2 + len(axes) * len(effects)) * replicates,
              unit="cohort") as progress:
        for size in sizes:
            null = np.array([power_statistics(draw(size), zero, basis, c_value, rng)
                             for _ in range(2 * replicates)])
            progress.update(2 * replicates)
            limits = np.quantile(null[:replicates], 0.95, axis=0)
            thresholds[size] = dict(zip(tests, (round(float(v), 5) for v in limits)))
            rates = (null[replicates:] > limits).mean(axis=0)
            null_rates[size] = dict(zip(tests, (round(float(v), 4) for v in rates)))
            for name, (vector, spread) in axes.items():
                for effect in effects:
                    found = np.array([power_statistics(draw(size), effect * spread * vector,
                                                       basis, c_value, rng)
                                      for _ in range(replicates)])
                    progress.update(replicates)
                    for column, test in enumerate(tests):
                        hits = int((found[:, column] > limits[column]).sum())
                        low, high = wilson(hits, replicates)
                        rows.append({"direction": name, "effect_sd": effect,
                                     "auroc_along_direction": round(
                                         float(norm.cdf(effect / np.sqrt(2))), 3),
                                     "patients": size, "test": test,
                                     "power": round(hits / replicates, 4),
                                     "low": round(low, 4), "high": round(high, 4),
                                     "replicates": replicates})
    return rows, thresholds, null_rates


def first_size(rows, direction, effect, test, target=0.8):
    """The smallest simulated cohort whose power reaches `target` (point estimate and lower
    bound), or None."""
    picked = sorted((r for r in rows if r["direction"] == direction and r["effect_sd"] == effect
                     and r["test"] == test), key=lambda r: r["patients"])
    point = next((r["patients"] for r in picked if r["power"] >= target), None)
    bound = next((r["patients"] for r in picked if r["low"] >= target), None)
    return {"power": point, "lower_bound": bound}


def power_plot(table, path):
    """Power against simulated patients: a row of panels per test, a column per direction, a line
    per effect size."""
    # pylint: disable=too-many-locals
    import matplotlib  # pylint: disable=import-outside-toplevel
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel
    tests, directions = list(dict.fromkeys(table["test"])), list(dict.fromkeys(table["direction"]))
    figure, axes = plt.subplots(len(tests), len(directions), squeeze=False, sharex=True,
                                sharey=True, figsize=(3.4 * len(directions), 3 * len(tests)))
    for i, test in enumerate(tests):
        for j, direction in enumerate(directions):
            axis = axes[i, j]
            part = table[(table["test"] == test) & (table["direction"] == direction)]
            for effect, rows in part.groupby("effect_sd"):
                auroc = rows["auroc_along_direction"].iloc[0]
                axis.errorbar(rows["patients"], rows["power"],
                              yerr=[rows["power"] - rows["low"], rows["high"] - rows["power"]],
                              fmt="o-", capsize=2, label=f"{effect} SD (~AUROC {auroc})")
            axis.axhline(0.8, color="grey", linestyle=":")
            axis.set_title(f"{test}, {direction}", fontsize=9)
            axis.set_ylim(0, 1)
    for axis in axes[-1]:
        axis.set_xlabel("simulated patients")
    for axis in axes[:, 0]:
        axis.set_ylabel("power")
    axes[0, 0].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def run_power(embeddings_dir, out, *, folds_csv, labels, source="TCGA", tile_lists=None,
              effects=POWER_EFFECTS, sizes=POWER_SIZES, directions=POWER_DIRECTIONS,
              replicates=200, c_value=0.01, seed=0, generator="gaussian", within_strata=True):
    """Part 5: simulated power on the real embeddings; write the folder, return the summary.

    With `within_strata` false, hospitals are ignored: generated patients come from one pooled
    mean and covariance and labels are drawn independently of hospital, so a planted shift is the
    only link between label and features (no hospital-mix association in the null or the shifts)."""
    # pylint: disable=too-many-arguments,too-many-locals
    started = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    ids, means, y, strata, _, facts = cohort(embeddings_dir, folds_csv, labels, source, tile_lists)
    if not within_strata:
        strata = np.full(len(ids), "all")
    spread = means.std(axis=0)
    z = (means - means.mean(axis=0)) / np.where(spread > 0, spread, 1)
    rows, thresholds, null_rates = power_simulation(
        z, y, strata, effects=effects, sizes=sizes, directions=directions,
        replicates=replicates, c_value=c_value, seed=seed, generator=generator)
    table = pd.DataFrame(rows)
    summary = {
        "source": source, "patients": len(ids), "positives": int(y.sum()),
        "strata": int(len(np.unique(strata))), "replicates": replicates, "c": c_value,
        "null_95th": {str(k): v for k, v in thresholds.items()},
        "null_rejection_rate": {str(k): v for k, v in null_rates.items()},
        "patients_for_80_percent": {
            f"{d} {e} SD {t}": first_size(rows, d, e, t)
            for d in directions for e in effects for t in ("classifier", "energy")},
        "generator": generator, "hospital_strata": bool(within_strata),
        "note": ("gaussian: new patients from each hospital's mean and the pooled within-hospital "
                 "covariance of the real patients" if generator == "gaussian" else
                 "resample: real patients, reused above the cohort size (copies share a fold), "
                 "so larger cohorts add no new patients")}
    table.to_csv(out / "power.csv", index=False)
    (out / "power.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    power_plot(table, out / "power.png")
    (out / "record.json").write_text(json.dumps({
        "part": "power", "generator": generator, "effects": list(effects), "sizes": list(sizes),
        "directions": list(directions), "replicates": replicates, "c": c_value, "seed": seed,
        "energy_components": ENERGY_COMPONENTS, "within_strata": bool(within_strata), **facts,
        "folds_csv": str(folds_csv),
        "folds_csv_sha256": sha256_file(folds_csv), "labels_sha256": probe.labels_hash(labels),
        "patients": list(map(str, ids)), "seconds": round(time.perf_counter() - started, 1),
        "finished_at_utc": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
    return summary


def run(embeddings_dir, out, *, folds_csv, labels, source="TCGA", tile_lists=None,
        permutations_count=10000, classifier_permutations=1000, c_value=0.01, seed=0,
        within_strata=True):
    """Run the three tests; write the output folder; return the summary."""
    # pylint: disable=too-many-arguments,too-many-locals
    started = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    ids, means, y, strata, folds, facts = cohort(embeddings_dir, folds_csv, labels, source,
                                                 tile_lists)
    null_labels = permutations(y, strata, permutations_count, seed, within_strata)
    table, feature_summary, null_aurocs = feature_test(means, y, null_labels)
    summary = {
        "source": source, "patients": len(ids), "positives": int(y.sum()),
        "negatives": int(len(y) - y.sum()), "strata": int(len(np.unique(strata))),
        "within_strata": within_strata,
        "features": feature_summary,
        "energy": energy_test(means, y, null_labels),
        "mmd": mmd_test(means, y, null_labels),
        "classifier": classifier_test(means, y, fold_split(y, folds, source, seed),
                                      null_labels[:classifier_permutations], c_value)}
    table.to_csv(out / "features.csv", index=False, float_format="%.6g")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    feature_plot(table, null_aurocs, out / "features.png")
    (out / "record.json").write_text(json.dumps({
        "permutations": permutations_count, "classifier_permutations": classifier_permutations,
        "c": c_value, "seed": seed, "pca_sizes": list(PCA_SIZES), **facts,
        "folds_csv": str(folds_csv), "folds_csv_sha256": sha256_file(folds_csv),
        "labels_sha256": probe.labels_hash(labels), "patients": list(map(str, ids)),
        "seconds": round(time.perf_counter() - started, 1),
        "finished_at_utc": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
    return summary
