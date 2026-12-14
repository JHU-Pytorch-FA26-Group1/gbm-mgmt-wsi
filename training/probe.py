"""Linear classifiers on frozen tile embeddings (training/embed.py): every fold in minutes on a CPU.

Embeddings may come from several folders (for example AB and the IDH-mutant cohort), joined in
order: they must record the same model and input settings and share no patient. Tiles of patients
not in the fold map are dropped first (record.json lists them), so a fold map picks the cohort.
Labels default to MGMT status; labels_from_config can name another status column and its values.

Two classifiers, both L2-regularized logistic regression on standardized features:
- patient_mean: one vector per patient, the mean of its tile embeddings;
- tile: every tile carries its patient's label (up to `tile_fit_per_patient` tiles per patient
  are fitted), and a patient's score combines all its tiles, He-weighted and by the mean.
Five ways to handle the hospital (TCGA tissue source site from the barcode; CPTAC is one site):
- none;
- standardize: each feature centred and scaled within each site over all its tiles. No labels are
  used, so a test hospital is standardized with its own tiles;
- coral: in globally standardized features, each site's tiles centred and whitened with their own
  covariance (Ledoit-Wolf shrunk, as a small site has fewer tiles than features), then recoloured
  with the covariance of all tiles (Sun et al. 2016, CORAL). Like standardize, but it also aligns
  how features vary together;
- project: one linear map for every tile: the directions along which the TCGA site means differ
  (in globally standardized features) are projected out. It needs no site at scoring time, and
  CPTAC is not used to find the directions;
- balance: training weights give each class half of each site's weight, so the site cannot predict
  the label; sites with one class in training get no weight.
Every correction is fitted on tiles alone (no labels), and is affine within a site.

Each held-out fold: 20% of each class of the training patients (data.inner_validation) picks the
regularization from C_GRID by patient AUROC, the classifier is refitted on all training patients
with it, and the held-out fold is scored once. The final fit does the same on every TCGA patient
and scores CPTAC. AUROCs carry stratified patient bootstrap intervals (metrics.bootstrap_interval),
and every configuration is compared with patient_mean / none by a paired interval.

A tile list (--tile-list: text files of patch IDs, one per line, .gz allowed, or CSVs with a
patch_id column, such as the tumour-selected modeling_patches.csv) keeps only the listed tiles;
patients left with none drop out, and the record counts them.

With split="tiles" or "slides" (run_tile_split) the split ignores patients, to measure what a
patch-level (or slide-level) 6:2:2 split does: TCGA tiles (or whole slides) go at random to
training, validation and test (TILE_SPLIT), so a patient's tiles can sit on both sides. Only the
tile classifier is fitted; C is picked on the validation tiles by patient AUROC and the refit uses
training and validation tiles. results.csv gives the tile AUROC on the test tiles (no interval:
tiles of one patient are not independent) and the patient AUROC from each patient's test tiles,
over every patient and over each fold in `folds_to_run`. With `hold_out` (a fold, for example 0 of
manifests/he2024_split_folds.csv: the single-slide patients, He et al.'s test set) those patients
stay out of the split and are scored from all their tiles by the same refit: held_out_* columns.

The output folder holds predictions.csv (one row per patient and configuration), results.csv (one
row per configuration), paired.csv, site_diagnostic.json and record.json.
"""
import gzip
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from common import read_folds, sha256_file
from training import config, data, embed, evaluate, labels as label_tools, metrics

CLASSIFIERS = ("patient_mean", "tile")
SITE_OPTIONS = ("none", "standardize", "coral", "project", "balance")
DEFAULT_SITE_OPTIONS = ("none", "standardize", "balance")
C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
BASELINE = ("patient_mean", "none", "mean")
INNER_FRACTION = 0.2
TILE_SPLIT = (0.6, 0.2, 0.2)


def site_of(source, patient):
    """The hospital: the TCGA tissue source site (TCGA-<site>-...), or "CPTAC"."""
    return patient.split("-")[1] if source == "TCGA" else "CPTAC"


def power(matrix, exponent):
    """A symmetric positive definite matrix raised to `exponent`."""
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * np.clip(values, 1e-12, None) ** exponent) @ vectors.T


def covariance(block):
    """Column covariance of a float32 block, as float64."""
    centred = block - block.mean(axis=0)
    return (centred.T @ centred).astype(np.float64) / max(len(block) - 1, 1)


def site_transform(option, features, sites):
    """The site correction `option` fitted on (features, sites): a function of (features, sites)
    that applies it; a site it was not fitted on raises KeyError."""
    # pylint: disable=too-many-locals
    if option in ("none", "balance"):
        return lambda values, _: values
    names = np.unique(sites)
    if option == "standardize":
        stats = {}
        for site in names:
            block = features[sites == site]
            spread = block.std(axis=0)
            stats[site] = (block.mean(axis=0), np.where(spread > 0, spread, 1))
        return lambda values, where: by_site(values, where, lambda b, site:
                                             (b - stats[site][0]) / stats[site][1])
    centre = features.mean(axis=0)
    scale = features.std(axis=0)
    scale = np.where(scale > 0, scale, 1).astype(np.float32)
    z = ((features - centre) / scale).astype(np.float32)
    if option == "coral":
        from sklearn.covariance import ledoit_wolf  # pylint: disable=import-outside-toplevel
        target = power(covariance(z), 0.5)
        maps = {}
        for site in names:
            block = z[sites == site]
            maps[site] = (block.mean(axis=0),
                          (power(ledoit_wolf(block)[0], -0.5) @ target).astype(np.float32))
        return lambda values, where: by_site(
            ((values - centre) / scale).astype(np.float32), where,
            lambda b, site: (b - maps[site][0]) @ maps[site][1])
    if option == "project":
        tcga = [site for site in names if site != "CPTAC"]
        if len(tcga) < 2:
            raise ValueError("project needs two TCGA sites")
        means = np.stack([z[sites == site].mean(axis=0) for site in tcga]).astype(np.float64)
        _, singular, rows = np.linalg.svd(means - means.mean(axis=0), full_matrices=False)
        basis = rows[singular > 1e-8 * singular.max()].T.astype(np.float32)

        def apply(values, _):
            values = ((values - centre) / scale).astype(np.float32)
            return values - (values @ basis) @ basis.T
        return apply
    raise ValueError(f"site option {option}")


def by_site(values, sites, change):
    """`change(block, site)` applied to each site's rows."""
    out = np.empty(values.shape, dtype=np.float32)
    for site in np.unique(sites):
        rows = sites == site
        out[rows] = change(values[rows], site)
    return out


def patient_means(features, patients):
    """(sorted patient IDs, one mean feature row per patient)."""
    order = np.argsort(patients, kind="stable")
    ids, starts = np.unique(patients[order], return_index=True)
    sums = np.add.reduceat(features[order], starts, axis=0)
    counts = np.diff(np.append(starts, len(order)))[:, None]
    return ids, sums / counts


def weights(labels, sites, option):
    """Sample weights: classes balanced overall, or ("balance") within each site."""
    labels, sites = np.asarray(labels), np.asarray(sites)
    result = np.zeros(len(labels))
    if option != "balance":
        for label in (0, 1):
            chosen = labels == label
            result[chosen] = len(labels) / (2 * chosen.sum())
        return result
    for site in np.unique(sites):
        in_site = sites == site
        if len(set(labels[in_site])) < 2:
            continue
        for label in (0, 1):
            chosen = in_site & (labels == label)
            result[chosen] = in_site.sum() / (2 * chosen.sum())
    if not result.any():
        raise ValueError("no site has both classes to train on")
    return result * len(result) / result.sum()


def fit(features, labels, sample_weight, c_value):
    """Standardize, then L2 logistic regression; returns the fitted pipeline."""
    # pylint: disable=import-outside-toplevel
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    model = make_pipeline(StandardScaler(), LogisticRegression(C=c_value, max_iter=5000))
    keep = sample_weight > 0
    model.fit(features[keep], labels[keep], logisticregression__sample_weight=sample_weight[keep])
    return model


class Data:  # pylint: disable=too-few-public-methods,too-many-instance-attributes
    """The embeddings, by tile and by patient, with labels, folds and sites."""

    def __init__(self, features, tiles, labels, folds, site_option):
        self.tiles = tiles.reset_index(drop=True)
        self.sites = np.array([site_of(s, p) for s, p in zip(tiles["source"], tiles["patient_id"])])
        self.features = site_transform(site_option, features, self.sites)(features, self.sites)
        self.patients = self.tiles["patient_id"].to_numpy()
        ids, means = patient_means(self.features, self.patients)
        self.patient_ids, self.patient_features = ids, means
        self.row_of = {patient: i for i, patient in enumerate(ids)}
        first = self.tiles.drop_duplicates("patient_id").set_index("patient_id")
        self.patient_site = {p: site_of(first.loc[p, "source"], p) for p in ids}
        self.labels = labels
        self.folds = {patient: fold for (_, patient), fold in folds.items()}


def fit_patient_mean(dataset, patients, option, c_value):
    """The patient_mean classifier fitted on `patients`."""
    rows = [dataset.row_of[p] for p in patients]
    y = np.array([dataset.labels[p] for p in patients])
    w = weights(y, [dataset.patient_site[p] for p in patients], option)
    return fit(dataset.patient_features[rows], y, w, c_value)


def score_patient_mean(model, dataset, patients):
    """{patient: methylated probability}."""
    rows = [dataset.row_of[p] for p in patients]
    return dict(zip(patients, model.predict_proba(dataset.patient_features[rows])[:, 1]))


def fit_tile(dataset, patients, option, c_value, per_patient, seed):  # pylint: disable=too-many-arguments,too-many-positional-arguments
    """The tile classifier fitted on up to `per_patient` seeded tiles of each of `patients`."""
    rows = np.flatnonzero(np.isin(dataset.patients, patients))
    return fit_tile_rows(dataset, rows, option, c_value, per_patient, seed)


def fit_tile_rows(dataset, rows, option, c_value, per_patient, seed):
    """The tile classifier fitted on up to `per_patient` seeded tiles of each patient in `rows`."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments
    owners = dataset.patients[rows]
    chosen = []
    for patient in np.unique(owners):
        draw = data._rng(seed, "probe tiles", patient)  # pylint: disable=protected-access
        chosen.append(np.sort(draw.permutation(rows[owners == patient])[:per_patient]))
    rows = np.concatenate(chosen)
    y = np.array([dataset.labels[p] for p in dataset.patients[rows]])
    w = weights(y, dataset.sites[rows], option)
    return fit(dataset.features[rows], y, w, c_value)


def score_tile(model, dataset, patients):
    """{"he_weighted": {patient: score}, "mean": {patient: score}} from all a patient's tiles."""
    return score_tile_rows(model, dataset, np.flatnonzero(np.isin(dataset.patients, patients)))[0]


def score_tile_rows(model, dataset, rows):
    """({"he_weighted": {patient: score}, "mean": {...}}, tile probabilities) from `rows`."""
    probability = model.predict_proba(dataset.features[rows])[:, 1]
    scored = pd.DataFrame({"patient_id": dataset.patients[rows], "probability": probability})
    table = evaluate.patient_scores(scored, "mean").set_index("patient_id")
    return ({"he_weighted": table["score_he_weighted"].to_dict(),
             "mean": table["score_mean"].to_dict()}, probability)


def scores_for(classifier, dataset, train, test, option, c_value, settings):  # pylint: disable=too-many-arguments,too-many-positional-arguments
    """{aggregation: {patient: score}} for `test` from a classifier fitted on `train`."""
    if classifier == "patient_mean":
        return {"mean": score_patient_mean(fit_patient_mean(dataset, train, option, c_value),
                                           dataset, test)}
    model = fit_tile(dataset, train, option, c_value, settings["tile_fit_per_patient"],
                     settings["seed"])
    return score_tile(model, dataset, test)


def run_split(dataset, train_all, test, fold, settings):  # pylint: disable=too-many-arguments,too-many-locals
    """Rows (classifier, site option, aggregation, patient, score, C) for one held-out set."""
    inner = data.inner_validation(train_all, dataset.labels, INNER_FRACTION, settings["seed"], fold)
    held = set(inner)
    train = [p for p in train_all if p not in held]
    option = settings["site_option"]
    rows = []
    for classifier in settings["classifiers"]:
        tried = {c: scores_for(classifier, dataset, train, inner, option, c, settings)
                 for c in C_GRID}
        refits = {}
        for aggregation in tried[C_GRID[0]]:
            def inner_auroc(c_value, agg=aggregation):
                found = tried[c_value][agg]  # pylint: disable=cell-var-from-loop
                return metrics.auroc([dataset.labels[p] for p in inner], [found[p] for p in inner])
            best = max(C_GRID, key=lambda c, f=inner_auroc: (f(c), -c))
            if best not in refits:
                refits[best] = scores_for(classifier, dataset, train_all, test, option, best,
                                          settings)
            final = refits[best]
            rows.extend({"classifier": classifier, "site_option": option,
                         "aggregation": aggregation, "fold": fold, "patient_id": p,
                         "label": dataset.labels[p], "score": final[aggregation][p], "C": best,
                         "inner_auroc": inner_auroc(best)} for p in test)
    return rows


def site_diagnostic(features, tiles, options=SITE_OPTIONS, minimum=5, seed=0):
    """Balanced accuracy of predicting the TCGA site from patient-mean features (5-fold patient
    CV) after each site correction in `options`, with chance level; sites with < `minimum` patients
    are left out. Each correction is fitted on the training patients' tiles only: fitted with the
    held-out patient, it pulls that patient's site mean toward it and the score is meaningless."""
    # pylint: disable=import-outside-toplevel,too-many-locals
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    tcga = (tiles["source"] == "TCGA").to_numpy()
    patients = tiles["patient_id"].to_numpy()[tcga]
    site_rows = np.array([p.split("-")[1] for p in patients])
    ids, means = patient_means(features[tcga], patients)
    site = np.array([p.split("-")[1] for p in ids])
    counts = pd.Series(site).value_counts()
    kept_sites = counts[counts >= minimum].index
    keep = np.isin(site, kept_sites)
    ids, means, site = ids[keep], means[keep], site[keep]
    rows_kept = np.isin(site_rows, kept_sites)
    if len(kept_sites) < 2:
        return {"sites": int(len(kept_sites)),
                "skipped": f"fewer than 2 sites with {minimum}+ patients"}
    result = {"sites": int(len(kept_sites)), "chance": round(1 / len(kept_sites), 3),
              "patients": int(len(ids)), "balanced_accuracy": {}}
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(ids, site))
    for option in dict.fromkeys("none" if o == "balance" else o for o in ("none", *options)):
        predicted = np.empty(len(ids), dtype=object)
        for train, test in folds:
            fit_rows = rows_kept & np.isin(patients, ids[train])
            transform = site_transform(option, features[tcga][fit_rows], site_rows[fit_rows])
            model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000))
            model.fit(transform(means[train], site[train]), site[train])
            predicted[test] = model.predict(transform(means[test], site[test]))
        result["balanced_accuracy"][option] = round(float(
            balanced_accuracy_score(site, predicted)), 3)
    return result


def summarize(predictions, settings):  # pylint: disable=too-many-locals
    """(results table, paired comparison table) from all patient predictions."""
    results, paired = [], []
    keys = ["classifier", "site_option", "aggregation"]
    folds_only = predictions[predictions["fold"] != "final"].set_index(keys).sort_index()
    baseline = (folds_only.loc[BASELINE].set_index("patient_id")
                if BASELINE in folds_only.index else None)
    for key, part in predictions.groupby(keys, sort=False):
        row = dict(zip(keys, key))
        cv = part[part["fold"] != "final"]
        if len(cv) and cv["label"].nunique() == 2:
            value, low, high = metrics.bootstrap_interval(cv["label"], cv["score"],
                                                          resamples=settings["resamples"],
                                                          seed=settings["seed"])
            row.update(pooled_auroc=value, low=low, high=high, patients=len(cv))
            row.update({f"fold_{fold}": metrics.auroc(g["label"], g["score"])
                        for fold, g in cv.groupby("fold")})
            if baseline is not None:
                other = baseline.loc[cv["patient_id"], "score"].to_numpy()
                diff, d_low, d_high = metrics.bootstrap_interval(
                    cv["label"], cv["score"], other, resamples=settings["resamples"],
                    seed=settings["seed"])
                paired.append({**dict(zip(keys, key)), "minus_baseline": diff, "low": d_low,
                               "high": d_high})
        external = part[part["fold"] == "final"]
        if len(external) and external["label"].nunique() == 2:
            value, low, high = metrics.bootstrap_interval(external["label"], external["score"],
                                                          resamples=settings["resamples"],
                                                          seed=settings["seed"])
            row.update(cptac_auroc=value, cptac_low=low, cptac_high=high)
        results.append(row)
    return pd.DataFrame(results), pd.DataFrame(paired)


def read_tile_list(paths):
    """The patch IDs in the files: one per line (.gz allowed), or a CSV's patch_id column."""
    wanted = set()
    for path in paths:
        path = Path(path)
        if ".csv" in path.suffixes:
            wanted.update(pd.read_csv(path, usecols=["patch_id"], dtype=str)["patch_id"])
            continue
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as handle:
            wanted.update(line.strip() for line in handle if line.strip())
    if not wanted:
        raise ValueError("the tile list is empty")
    return wanted


def keep_tiles(features, tiles, wanted):
    """(features, tiles) cut to the listed patch IDs, and facts about what was kept."""
    keep = tiles["patch_id"].isin(wanted).to_numpy()
    if not keep.any():
        raise ValueError("no embedded tile is in the tile list")
    before = set(tiles["patient_id"])
    kept = tiles[keep].reset_index(drop=True)
    return features[keep], kept, {"tiles_before": len(tiles), "tiles_kept": int(keep.sum()),
                                  "patients_dropped": sorted(before - set(kept["patient_id"]))}


MATCHING_RECORD_KEYS = ("model", "timm", "stain", "vahadane_file", "data_config", "features",
                        "width")


def embedding_dirs(embeddings_dir):
    """A list of embedding folders from one folder or several."""
    if isinstance(embeddings_dir, (str, Path)):
        return [Path(embeddings_dir)]
    return [Path(d) for d in embeddings_dir]


def load_embeddings(embeddings_dir):
    """(features, tiles, facts) from one embedding folder or several, joined in order. Folders must
    record the same model and input settings (MATCHING_RECORD_KEYS) and share no patient."""
    parts, facts, owner, first = [], [], {}, None
    for folder in embedding_dirs(embeddings_dir):
        record = json.loads((folder / "record.json").read_text())
        settings = {key: record.get(key) for key in MATCHING_RECORD_KEYS}
        if first is None:
            first = settings
        differ = sorted(k for k in MATCHING_RECORD_KEYS if settings[k] != first[k])
        if differ:
            raise ValueError(f"{folder} was embedded differently: {differ}")
        features, tiles = embed.load(folder)
        for patient in set(tiles["patient_id"]):
            if patient in owner:
                raise ValueError(f"patient {patient} is in {owner[patient]} and {folder}")
            owner[patient] = folder
        parts.append((features, tiles))
        facts.append({"path": str(folder), "embeddings_sha256": record["embeddings_sha256"],
                      "tiles_csv_sha256": record["tiles_csv_sha256"], "tiles": len(tiles)})
    features = np.concatenate([f for f, _ in parts])
    tiles = pd.concat([t for _, t in parts], ignore_index=True)
    if tiles["patch_id"].duplicated().any():
        raise ValueError("a patch ID appears twice across the embedding folders")
    return features, tiles, facts


def keep_folded(features, tiles, folds):
    """(features, tiles) cut to patients in the fold map, and the patients left out."""
    folded = {patient for _, patient in folds}
    keep = tiles["patient_id"].isin(folded).to_numpy()
    left_out = sorted(set(tiles["patient_id"]) - folded)
    return features[keep], tiles[keep].reset_index(drop=True), left_out


def load_inputs(embeddings_dir, tile_lists):
    """(features, tiles, facts about the tile list or None, facts about the embedding folders)."""
    features, tiles, embedding_facts = load_embeddings(embeddings_dir)
    facts = None
    if tile_lists:
        features, tiles, facts = keep_tiles(features, tiles, read_tile_list(tile_lists))
        facts["tile_lists"] = {str(p): sha256_file(p) for p in tile_lists}
    return features, tiles, facts, embedding_facts


def labels_hash(labels):
    """A hash of {patient: label}, so a shuffled-label run can be told apart."""
    return hashlib.sha256(json.dumps(sorted(labels.items())).encode()).hexdigest()


def tile_parts(count, seed):
    """(training, validation, test) row indices: a seeded random TILE_SPLIT of `count` rows."""
    order = data._rng(seed, "tile split").permutation(count)  # pylint: disable=protected-access
    cut = np.cumsum([round(f * count) for f in TILE_SPLIT[:2]])
    return tuple(np.sort(part) for part in np.split(order, cut))


def slide_parts(slides, seed):
    """(training, validation, test) row indices: whole slides, a seeded random TILE_SPLIT of the
    distinct values in `slides` (one per row)."""
    names = np.unique(slides)
    draw = data._rng(seed, "slide split")  # pylint: disable=protected-access
    order = draw.permutation(len(names))
    cut = np.cumsum([round(f * len(names)) for f in TILE_SPLIT[:2]])
    return tuple(np.flatnonzero(np.isin(slides, names[part])) for part in np.split(order, cut))


def run_tile_split(embeddings_dir, out, *, folds_csv, labels, folds_to_run=None,  # pylint: disable=too-many-statements
                   site_options=DEFAULT_SITE_OPTIONS, tile_fit_per_patient=200, seed=0,
                   resamples=2000, tile_lists=None, unit="tiles", hold_out=None):
    """The patch-level split (see the module docstring); writes the output folder and returns
    the results table."""
    # pylint: disable=too-many-arguments,too-many-locals,cell-var-from-loop
    started = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    features, tiles, tile_facts, embedding_facts = load_inputs(embeddings_dir, tile_lists)
    tcga = (tiles["source"] == "TCGA").to_numpy()
    features, tiles = features[tcga], tiles[tcga].reset_index(drop=True)
    folds = read_folds(folds_csv)
    label_tools.check_against_folds(labels, folds)
    features, tiles, not_in_folds = keep_folded(features, tiles, folds)
    fold_of = {patient: fold for (_, patient), fold in folds.items()}
    folds_to_run = [str(f) for f in folds_to_run or []]
    patients = tiles["patient_id"].to_numpy()
    held = np.array([fold_of[p] == str(hold_out) for p in patients]) if hold_out is not None \
        else np.zeros(len(patients), dtype=bool)
    if hold_out is not None and not held.any():
        raise ValueError(f"no TCGA patient in fold {hold_out}")
    pool = np.flatnonzero(~held)
    if unit == "tiles":
        parts = tile_parts(len(pool), seed)
    elif unit == "slides":
        parts = slide_parts(tiles["slide_id"].to_numpy()[pool], seed)
    else:
        raise ValueError(f"split unit {unit}")
    train, validation, test = (pool[part] for part in parts)
    held_rows = np.flatnonzero(held)
    everyone = set(patients[pool])
    missing = {name: sorted(everyone - set(patients[part]))
               for name, part in (("training", train), ("validation", validation), ("test", test))}
    spanning = sorted(set(patients[test]) & set(patients[np.union1d(train, validation)]))
    tile_labels = np.array([labels[p] for p in patients])
    rows, results = [], []
    for option in site_options:
        dataset = Data(features, tiles, labels, folds, option)
        tried = {}
        for c_value in C_GRID:
            model = fit_tile_rows(dataset, train, option, c_value, tile_fit_per_patient, seed)
            tried[c_value] = score_tile_rows(model, dataset, validation)[0]
        refits = {}
        for aggregation in ("he_weighted", "mean"):
            def val_auroc(c_value, agg=aggregation):
                found = tried[c_value][agg]
                return metrics.auroc([labels[p] for p in found], list(found.values()))
            best = max(C_GRID, key=lambda c, f=val_auroc: (f(c), -c))
            if best not in refits:
                model = fit_tile_rows(dataset, np.union1d(train, validation), option, best,
                                      tile_fit_per_patient, seed)
                refits[best] = (score_tile_rows(model, dataset, test),
                                score_tile_rows(model, dataset, held_rows) if len(held_rows)
                                else None)
            (scores, probability), held_scores = refits[best]
            table = pd.DataFrame({"patient_id": list(scores[aggregation]),
                                  "score": list(scores[aggregation].values())})
            table["label"] = [labels[p] for p in table["patient_id"]]
            table["fold"] = [fold_of[p] for p in table["patient_id"]]
            table["part"] = "test"
            if held_scores is not None:
                kept = pd.DataFrame({"patient_id": list(held_scores[0][aggregation]),
                                     "score": list(held_scores[0][aggregation].values())})
                kept["label"] = [labels[p] for p in kept["patient_id"]]
                kept["fold"] = [fold_of[p] for p in kept["patient_id"]]
                kept["part"] = "held_out"
            rows.extend({"site_option": option, "aggregation": aggregation, "C": best, **r}
                        for r in table.to_dict("records"))
            row = {"site_option": option, "aggregation": aggregation, "C": best,
                   "validation_auroc": val_auroc(best),
                   "tile_auroc": metrics.auroc(tile_labels[test], probability)}
            for name, part in [("all", table)] + [(f"fold_{f}", table[table["fold"] == f])
                                                  for f in folds_to_run]:
                value, low, high = metrics.bootstrap_interval(
                    part["label"], part["score"], resamples=resamples, seed=seed)
                row.update({f"{name}_auroc": value, f"{name}_low": low, f"{name}_high": high,
                            f"{name}_patients": len(part)})
            if held_scores is not None:
                rows.extend({"site_option": option, "aggregation": aggregation, "C": best, **r}
                            for r in kept.to_dict("records"))
                value, low, high = metrics.bootstrap_interval(
                    kept["label"], kept["score"], resamples=resamples, seed=seed)
                row.update(held_out_tile_auroc=metrics.auroc(tile_labels[held_rows],
                                                             held_scores[1]),
                           held_out_auroc=value, held_out_low=low, held_out_high=high,
                           held_out_patients=len(kept))
            results.append(row)
    results = pd.DataFrame(results)
    pd.DataFrame(rows).to_csv(out / "predictions.csv", index=False)
    results.to_csv(out / "results.csv", index=False, float_format="%.4f")
    (out / "record.json").write_text(json.dumps({
        "split": unit, "hold_out": None if hold_out is None else str(hold_out),
        "held_out_tiles": len(held_rows), "tile_split": list(TILE_SPLIT),
        "site_options": list(site_options),
        "folds_reported": folds_to_run, "tile_fit_per_patient": tile_fit_per_patient,
        "seed": seed, "resamples": resamples, "c_grid": list(C_GRID),
        "tiles": {"training": len(train), "validation": len(validation), "test": len(test)},
        "patients": len(everyone), "patients_missing_from": missing,
        "patients_in_test_and_training": len(spanning),
        "embeddings": embedding_facts, "patients_not_in_folds": not_in_folds,
        "folds_csv": str(folds_csv), "folds_csv_sha256": sha256_file(folds_csv),
        "tile_list": tile_facts, "labels_sha256": labels_hash(labels),
        "seconds": round(time.perf_counter() - started, 1),
        "finished_at_utc": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
    return results


def run(embeddings_dir, out, *, folds_csv, labels, folds_to_run=None, final=True,  # pylint: disable=too-many-arguments,too-many-locals
        classifiers=CLASSIFIERS, site_options=DEFAULT_SITE_OPTIONS, tile_fit_per_patient=200,
        seed=0, resamples=2000, tile_lists=None):
    """Fit and score every configuration; write the output folder; return the results table."""
    started = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    features, tiles, tile_facts, embedding_facts = load_inputs(embeddings_dir, tile_lists)
    folds = read_folds(folds_csv)
    label_tools.check_against_folds(labels, folds)
    features, tiles, not_in_folds = keep_folded(features, tiles, folds)
    present = set(tiles["patient_id"])
    by_fold = {}
    for (source, patient), fold in folds.items():
        if patient in present:
            by_fold.setdefault(fold if source == "TCGA" else "external", []).append(patient)
    folds_to_run = sorted(f for f in by_fold if f != "external") if folds_to_run is None \
        else [str(f) for f in folds_to_run]
    settings = {"classifiers": list(classifiers), "tile_fit_per_patient": tile_fit_per_patient,
                "seed": seed, "resamples": resamples}
    rows = []
    for option in site_options:
        dataset = Data(features, tiles, labels, folds, option)
        settings["site_option"] = option
        for fold in folds_to_run:
            train_all = sorted(p for f, ps in by_fold.items() if f not in (fold, "external")
                               for p in ps)
            rows += run_split(dataset, train_all, sorted(by_fold[fold]), fold, settings)
        if final:
            tcga = sorted(p for f, ps in by_fold.items() if f != "external" for p in ps)
            rows += run_split(dataset, tcga, sorted(by_fold.get("external", [])), "final",
                              settings)
    predictions = pd.DataFrame(rows)
    predictions["site"] = [site_of("TCGA" if p.startswith("TCGA") else "CPTAC", p)
                           for p in predictions["patient_id"]]
    predictions.to_csv(out / "predictions.csv", index=False)
    results, paired = summarize(predictions, settings)
    results.to_csv(out / "results.csv", index=False, float_format="%.4f")
    paired.to_csv(out / "paired.csv", index=False, float_format="%.4f")
    diagnostic = site_diagnostic(features, tiles, site_options, seed=seed)
    (out / "site_diagnostic.json").write_text(json.dumps(diagnostic, indent=2), encoding="utf-8")
    (out / "record.json").write_text(json.dumps({
        **settings, "site_options": list(site_options), "folds_run": folds_to_run, "final": final,
        "c_grid": list(C_GRID), "inner_fraction": INNER_FRACTION,
        "embeddings": embedding_facts, "patients_not_in_folds": not_in_folds,
        "folds_csv": str(folds_csv), "folds_csv_sha256": sha256_file(folds_csv),
        "tile_list": tile_facts, "labels_sha256": labels_hash(labels),
        "seconds": round(time.perf_counter() - started, 1),
        "finished_at_utc": datetime.now(timezone.utc).isoformat()}, indent=2), encoding="utf-8")
    return results


def labels_from_config(labels_csv=None, column=None, positive=None, negative=None):
    """{patient: 1 if positive} and the default fold file, as configs/train.yaml names them.
    `labels_csv` replaces the labels file (for example a shuffled-label null); `column`, `positive`
    and `negative` replace the status column and its two values (for example idh_status, Mutant,
    Wildtype)."""
    settings, _ = config.load_config(backbone="swin_v2_t")
    for key, value in (("labels_csv", labels_csv), ("label_status_column", column),
                       ("label_methylated_value", positive),
                       ("label_unmethylated_value", negative)):
        if value is not None:
            settings[key] = str(value)
    return label_tools.read_labels(settings), config.repo_path(settings["folds_csv"])
