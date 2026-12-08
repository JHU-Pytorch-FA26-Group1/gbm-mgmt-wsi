"""Reporting metrics over patient predictions.

The proposal (3.4, 3.5) names the metrics: AUROC with confidence intervals, balanced accuracy, F1
and recall for each class, thresholds chosen on TCGA out-of-fold predictions and frozen before
CPTAC, and paired patient-level bootstrap intervals for AUROC differences. It does not fix the
threshold rule, so that is a stub. The bootstrap settings were chosen on Dec 2: patients resampled
with replacement within each class (stratified), 2,000 resamples, 95% percentile intervals.
"""
import numpy as np


def threshold_metrics(labels, scores, threshold):
    """Balanced accuracy, F1, precision and recall per class when `score >= threshold` predicts
    methylated. `threshold` may be one number or one per patient (each run's own cutoff).
    Precision is NaN when no patient is called methylated."""
    labels = np.asarray(labels).astype(bool)
    if labels.all() or not labels.any():
        raise ValueError("recall per class needs both classes")
    predicted = np.asarray(scores) >= threshold
    true_positive = int(np.sum(predicted & labels))
    false_positive = int(np.sum(predicted & ~labels))
    false_negative = int(np.sum(~predicted & labels))
    true_negative = int(np.sum(~predicted & ~labels))
    recall_methylated = true_positive / (true_positive + false_negative)
    recall_unmethylated = true_negative / (true_negative + false_positive)
    denominator = 2 * true_positive + false_positive + false_negative
    called = true_positive + false_positive
    return {"balanced_accuracy": (recall_methylated + recall_unmethylated) / 2,
            "f1": 2 * true_positive / denominator,
            "precision": true_positive / called if called else float("nan"),
            "recall_methylated": recall_methylated, "recall_unmethylated": recall_unmethylated}


def auroc(labels, scores):
    """Area under the ROC curve, or NaN when only one class is present."""
    from sklearn.metrics import roc_auc_score  # pylint: disable=import-outside-toplevel
    labels = np.asarray(labels)
    if len(set(labels.tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def youden_cutoff(labels, scores):
    """The score that maximizes sensitivity + specificity - 1 (the highest such score on a tie).

    Calling `score >= cutoff` methylated reproduces the chosen ROC point. Returns None when no
    cutoff beats chance.
    """
    from sklearn.metrics import roc_curve  # pylint: disable=import-outside-toplevel
    false_positive, true_positive, thresholds = roc_curve(labels, scores)
    youden = true_positive - false_positive
    best = int(np.argmax(youden))
    if youden[best] <= 0 or not np.isfinite(thresholds[best]):
        return None
    return float(thresholds[best])


def choose_threshold(labels, scores):
    """The decision threshold chosen on TCGA out-of-fold predictions."""
    # TODO: the rule is not decided (the proposal only says it is chosen on out-of-fold predictions)
    raise NotImplementedError("threshold rule is not decided")


def bootstrap_interval(labels, scores, other=None, *, resamples=2000, level=0.95, seed=0):  # pylint: disable=too-many-arguments
    """(estimate, low, high) for AUROC, or for AUROC(scores) - AUROC(other) on the same patients.

    One entry per patient. Each resample draws the methylated and the unmethylated patients with
    replacement, keeping both counts, so every resample has both classes; a paired difference
    uses the same draw for both scores. The interval is the percentile interval at `level`.
    """
    from sklearn.metrics import roc_auc_score  # pylint: disable=import-outside-toplevel
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    other = None if other is None else np.asarray(other, dtype=float)
    if labels.all() or not labels.any():
        raise ValueError("an AUROC interval needs both classes")

    def value(index):
        result = roc_auc_score(labels[index], scores[index])
        return result if other is None else result - roc_auc_score(labels[index], other[index])

    rng = np.random.default_rng(seed)
    positives, negatives = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    draws = np.array([value(np.concatenate([rng.choice(positives, len(positives)),
                                            rng.choice(negatives, len(negatives))]))
                      for _ in range(resamples)])
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(draws, [tail, 100 - tail])
    return float(value(np.arange(len(labels)))), float(low), float(high)
