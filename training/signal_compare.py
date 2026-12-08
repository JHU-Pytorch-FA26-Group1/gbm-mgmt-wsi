"""Two pre-specified comparisons on frozen embeddings, on signal_check.py's cohort and classifier.

Part 6 (run_paired): tumour tiles against all tissue, on the same patients. Each patient's mean is
taken twice, over all its tiles and over the tiles in --tile-list (patients with no listed tile are
left out of both arms). Both arms get the Part 1 classifier (fixed C, the same folds) and, from the
unweighted probabilities, the Brier score and information gain. The difference in AUROC (tile list
minus all tissue) has a paired patient bootstrap interval (metrics.bootstrap_interval: one draw of
patients for both arms, class counts kept). Written to paired.json and paired_predictions.csv.

Part 7 (run_external): one test across two independent cohorts. The fixed-C classifier is fitted
once on every TCGA patient and scores every CPTAC patient once: AUROC with a DeLong interval and a
one-sided permutation p (CPTAC labels shuffled; the model never sees them). The TCGA cross-validated
AUROC gets its own one-sided permutation p, labels shuffled within each hospital (classifier_test).
The two p-values are combined by Stouffer's method, each z weighted by the square root of its
cohort's patients, giving one p for "the embeddings carry MGMT signal". Written to external.json and
external_predictions.csv.
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from common import sha256_file
from training import metrics, probe
from training import signal_check as check


def both_arms(embeddings_dir, folds_csv, labels, source, tile_lists):
    """(ids, all-tissue means, listed-tile means, labels, strata, folds, facts) on the patients
    present in both arms, in the same order."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    ids_all, means_all, y_all, strata_all, folds_all, facts = check.cohort(
        embeddings_dir, folds_csv, labels, source)
    ids_list, means_list, _, _, _, list_facts = check.cohort(
        embeddings_dir, folds_csv, labels, source, tile_lists)
    where = {p: i for i, p in enumerate(ids_list)}
    keep = np.array([p in where for p in ids_all])
    order = [where[p] for p in np.asarray(ids_all)[keep]]
    facts = {**facts, "tile_list": list_facts["tile_list"],
             "patients_without_listed_tiles": sorted(map(str, np.asarray(ids_all)[~keep]))}
    return (np.asarray(ids_all)[keep], means_all[keep], means_list[order], y_all[keep],
            strata_all[keep], folds_all[keep], facts)


def arm(means, y, folds, c_value):
    """{auroc, brier, bits_per_patient} and the balanced scores of one arm."""
    scores = check.cv_probabilities(means, y, folds, c_value)
    calibrated = check.cv_probabilities(means, y, folds, c_value, balanced=False)
    fit, _ = check.calibration(y, folds, calibrated)
    return {"auroc": round(metrics.auroc(y, scores), 4), "brier": fit["brier"],
            "brier_baseline": fit["brier_baseline"],
            "bits_per_patient": round(float(check.per_patient_gain(y, folds, calibrated).mean()),
                                      5)}, scores


def run_paired(embeddings_dir, out, *, folds_csv, labels, tile_lists, source="TCGA",
               c_value=0.01, resamples=2000, seed=0):
    """Part 6: listed tiles against all tissue on the same patients; write the folder, return the
    summary."""
    # pylint: disable=too-many-arguments,too-many-locals
    if not tile_lists:
        raise ValueError("--part paired needs --tile-list")
    started = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    ids, means_all, means_list, y, _, folds, facts = both_arms(embeddings_dir, folds_csv, labels,
                                                               source, tile_lists)
    split = check.fold_split(y, folds, source, seed)
    all_tissue, scores_all = arm(means_all, y, split, c_value)
    listed, scores_list = arm(means_list, y, split, c_value)
    for result, scores in ((all_tissue, scores_all), (listed, scores_list)):
        _, low, high = metrics.bootstrap_interval(y, scores, resamples=resamples, seed=seed)
        result["interval"] = [round(low, 4), round(high, 4)]
    difference, low, high = metrics.bootstrap_interval(y, scores_list, scores_all,
                                                       resamples=resamples, seed=seed)
    summary = {"source": source, "patients": len(ids), "positives": int(y.sum()), "c": c_value,
               "all_tissue": all_tissue, "tile_list": listed,
               "auroc_difference": {"estimate": round(difference, 4),
                                    "interval": [round(low, 4), round(high, 4)]},
               "patients_without_listed_tiles": len(facts["patients_without_listed_tiles"])}
    pd.DataFrame({"patient_id": ids, "label": y, "fold": split, "score_all_tissue": scores_all,
                  "score_tile_list": scores_list}).to_csv(out / "paired_predictions.csv",
                                                          index=False, float_format="%.6g")
    (out / "paired.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "record.json").write_text(json.dumps({
        "part": "paired", "c": c_value, "resamples": resamples, "seed": seed, **facts,
        "folds_csv": str(folds_csv), "folds_csv_sha256": sha256_file(folds_csv),
        "labels_sha256": probe.labels_hash(labels), "patients": list(map(str, ids)),
        "seconds": round(time.perf_counter() - started, 1),
        "finished_at_utc": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
    return summary


def stouffer(p_values, weights):
    """One-sided combined p of independent one-sided p-values (Stouffer, weighted z)."""
    from scipy.stats import norm  # pylint: disable=import-outside-toplevel
    p_values = np.clip(np.asarray(p_values, dtype=float), 1e-12, 1 - 1e-12)
    weights = np.asarray(weights, dtype=float)
    z = norm.isf(p_values)
    combined = float((weights * z).sum() / np.sqrt((weights ** 2).sum()))
    return {"z": [round(float(v), 4) for v in z], "combined_z": round(combined, 4),
            "p": float(norm.sf(combined))}


def external_scores(means_train, y_train, means_test, c_value):
    """Scores of the test patients from one fixed-C model fitted on every training patient."""
    # pylint: disable=import-outside-toplevel
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=c_value, class_weight="balanced", max_iter=5000))
    model.fit(means_train, y_train)
    return model.predict_proba(means_test)[:, 1]


def run_external(embeddings_dir, out, *, folds_csv, labels, tile_lists=None, c_value=0.01,
                 permutations_count=10000, classifier_permutations=1000, seed=0,
                 within_strata=True):
    """Part 7: TCGA -> CPTAC once, plus TCGA cross-validation, combined; write the folder, return
    the summary."""
    # pylint: disable=too-many-arguments,too-many-locals
    from scipy.stats import norm  # pylint: disable=import-outside-toplevel
    started = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    ids_t, means_t, y_t, strata_t, folds_t, facts = check.cohort(embeddings_dir, folds_csv,
                                                                 labels, "TCGA", tile_lists)
    ids_c, means_c, y_c, strata_c, _, _ = check.cohort(embeddings_dir, folds_csv, labels, "CPTAC",
                                                       tile_lists)
    scores = external_scores(means_t, y_t, means_c, c_value)
    auroc, variance = check.delong(y_c, scores)
    null_c = check.permutations(y_c, strata_c, permutations_count, seed, within_strata)
    null_aurocs = np.array([metrics.auroc(row, scores) for row in null_c])
    half = norm.ppf(0.975) * np.sqrt(variance)
    external = {"patients": len(ids_c), "positives": int(y_c.sum()), "auroc": round(auroc, 4),
                "interval": [round(auroc - half, 4), round(auroc + half, 4)],
                "p": check.p_value(auroc, null_aurocs), "permutations": permutations_count}
    null_t = check.permutations(y_t, strata_t, classifier_permutations, seed + 1, within_strata)
    internal = {"patients": len(ids_t), "positives": int(y_t.sum()),
                **check.classifier_test(means_t, y_t, folds_t, null_t, c_value)}
    combined = stouffer([internal["p"], external["p"]], np.sqrt([len(ids_t), len(ids_c)]))
    summary = {"c": c_value, "within_strata": within_strata, "tcga_cross_validation": internal,
               "tcga_to_cptac": external,
               "stouffer": {**combined, "weights": "square root of patients",
                            "order": ["tcga_cross_validation", "tcga_to_cptac"]}}
    pd.DataFrame({"patient_id": ids_c, "label": y_c, "score": scores}).to_csv(
        out / "external_predictions.csv", index=False, float_format="%.6g")
    (out / "external.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "record.json").write_text(json.dumps({
        "part": "external", "c": c_value, "permutations": permutations_count,
        "classifier_permutations": classifier_permutations, "seed": seed, **facts,
        "folds_csv": str(folds_csv), "folds_csv_sha256": sha256_file(folds_csv),
        "labels_sha256": probe.labels_hash(labels),
        "patients": [*map(str, ids_t), *map(str, ids_c)],
        "seconds": round(time.perf_counter() - started, 1),
        "finished_at_utc": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
    return summary
