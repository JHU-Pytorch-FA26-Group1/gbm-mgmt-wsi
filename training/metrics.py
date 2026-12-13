"""Reporting metrics over patient predictions.

The proposal (3.4, 3.5) names the metrics: AUROC with confidence intervals, balanced accuracy, F1
and recall for each class, thresholds chosen on TCGA out-of-fold predictions and frozen before
CPTAC, and paired patient-level bootstrap intervals for AUROC differences. It does not fix the
threshold rule or the bootstrap settings: the cutoff is Youden's, and the bootstrap defaults below
are the ones used for the intervals reported in the paper.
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


def bootstrap_interval(labels, scores, other_scores=None, resamples=4000, level=0.95):
    """Percentile interval for AUROC over patient resamples, as (low, high).

    With `other_scores` (scores for the same patients from another run) it is the interval for the
    difference `scores` minus `other_scores`, both scored on the same resample. Patients are drawn
    with replacement (seeded, so the interval is reproducible); a draw with one class is redrawn.
    """
    labels, scores = np.asarray(labels), np.asarray(scores)
    if len(set(labels.tolist())) < 2:
        raise ValueError("an interval needs both classes")
    other = None if other_scores is None else np.asarray(other_scores)
    rng = np.random.default_rng(0)
    values = []
    while len(values) < resamples:
        pick = rng.integers(0, len(labels), len(labels))
        if len(set(labels[pick].tolist())) < 2:
            continue
        value = auroc(labels[pick], scores[pick])
        if other is not None:
            value -= auroc(labels[pick], other[pick])
        values.append(value)
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)
