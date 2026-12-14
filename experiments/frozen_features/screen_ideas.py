"""Screen feature ideas on frozen tile embeddings with a family-wise permutation test.

    python experiments/frozen_features/screen_ideas.py [--dir incoming/frozen_probe]
        [--perms 1000] [--jobs 8] [--reference-only] [--tumor-only] [--tag _tumor]
        [--compare earlier/screen_results.csv] [--site-folds folds.csv]

Variants are encoder x patient summary (mean, mean + spread, hospital-centered mean). Every
variant is scored the same way: a standardized ridge classifier (strength by leave-one-out inside
the training folds), fitted on four folds and scored on the fifth, pooled out-of-fold AUROC.
There is no classifier randomness, so a variant's number does not move between runs. The same
label shuffles are applied to every variant, and the largest shuffled AUROC over the variants
gives the null for "the best of all variants looks this good by chance", which is the bar a
candidate must clear.

The protocols are the repo's patient folds ("current") and, with --site-folds, a second fold
file ("site_grouped"). The shuffles are the seeded draws the Nov 25 screen used, so the first 500
are the same ones. The bar is reported for every variant and again for the variants of that
earlier screen alone, from the same shuffles. --reference-only keeps only the tiles marked
in_reference by embed_variants.py (the earlier run's tiles) and --compare lists how far each
variant moves from an earlier screen_results.csv, which is the reproduction check. --tumor-only
keeps the tiles marked in_tumor (patients with none are left out, and the output says how many
remain); --tag is added to the output names.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
REPO = next(p for p in (HERE, *HERE.parents) if (p / "manifests" / "patient_labels.csv").exists())
ALPHAS = np.logspace(0, 6, 13)
EARLIER_ENCODERS = ("swin_norm", "swin_raw", "convnext_norm", "phikon_norm", "phikon_raw",
                    "phikonv2_norm", "phikonv2_raw")


def select_rows(meta, reference_only=False, cap=None, seed=0, tumor_only=False):
    """Row numbers of the tiles to use: the earlier run's tiles and/or the tumor tiles, at most
    `cap` per patient."""
    keep = np.ones(len(meta), bool)
    for flag, column, option in ((reference_only, "in_reference", "--reference-meta"),
                                 (tumor_only, "in_tumor", "--tumor-list")):
        if flag:
            if column not in meta:
                raise SystemExit(
                    f"this selection needs tiles_meta.csv from embed_variants.py {option}")
            keep &= meta[column].to_numpy()
    if cap:
        rng = np.random.default_rng(seed)
        for _, positions in meta.groupby("patient_id", sort=True).indices.items():
            positions = positions[keep[positions]]
            if len(positions) > cap:
                keep[rng.permutation(positions)[cap:]] = False
    return np.flatnonzero(keep)


def read_folds(patients, site_folds):
    """{protocol: fold of each patient}: the repo's folds, plus a second file if given."""
    files = {"current": REPO / "manifests" / "patient_folds.csv"}
    if site_folds:
        files["site_grouped"] = Path(site_folds)
    folds = {}
    for name, path in files.items():
        table = pd.read_csv(path)
        table = table[table.source == "TCGA"].set_index("patient_id").fold.astype(int)
        folds[name] = np.array([table[p] for p in patients])
    return folds


def read_inputs(directory, selection):
    """(patients, labels, {protocol: folds}, {encoder: memory-mapped tile matrix}, patient index of
    each used tile, used rows).

    `selection` holds reference_only, cap, seed, tumor_only and site_folds. The patients are
    those with at least one used tile, so a tumor-only selection can have fewer than all of them."""
    meta = pd.read_csv(directory / "tiles_meta.csv")
    labels = pd.read_csv(REPO / "manifests" / "patient_labels.csv")
    labels = labels.set_index("patient_id").mgmt_status
    rows = select_rows(meta, selection.get("reference_only", False), selection.get("cap"),
                       selection.get("seed", 0), selection.get("tumor_only", False))
    patients = sorted(meta.patient_id.iloc[rows].unique())
    y = np.array([int(labels[p] == "Methylated") for p in patients])
    folds = read_folds(patients, selection.get("site_folds"))
    tiles = {path.stem[len("tiles_"):]: np.load(path, mmap_mode="r")
             for path in sorted(directory.glob("tiles_*.npy"))}
    index = meta.patient_id.iloc[rows].map({p: i for i, p in enumerate(patients)}).to_numpy()
    return patients, y, folds, tiles, index, rows


def patient_means(tiles, index, count):
    """(patients, dim) mean embedding and standard deviation; tiles are grouped by patient."""
    order = np.argsort(index, kind="stable")
    if not np.array_equal(order, np.arange(len(order))):
        tiles, index = tiles[order], index[order]
    starts = np.flatnonzero(np.r_[True, np.diff(index) != 0])
    ends = np.r_[starts[1:], len(index)]
    if len(starts) != count:
        raise ValueError(f"{len(starts)} patients have tiles, expected {count}")
    mean, spread = np.zeros((count, tiles.shape[1])), np.zeros((count, tiles.shape[1]))
    for group, (a, b) in enumerate(zip(starts, ends)):
        chunk = np.asarray(tiles[a:b], dtype=np.float64)
        mean[group] = chunk.mean(0)
        spread[group] = np.sqrt(np.maximum((chunk ** 2).mean(0) - mean[group] ** 2, 0))
    return mean, spread


def build_variants(tiles, index, patients, rows):
    """{variant name: (patients, features)}: mean, mean + spread and hospital-centered mean."""
    site = np.array([p[5:7] for p in patients])
    out = {}
    for name, matrix in tiles.items():
        mean, spread = patient_means(matrix[rows], index, len(patients))
        centered = mean.copy()
        for code in set(site):
            held = site == code
            if held.sum() >= 3:
                centered[held] -= mean[held].mean(axis=0)
        out[f"{name}|mean"] = mean
        out[f"{name}|mean+spread"] = np.hstack([mean, spread])
        out[f"{name}|site_centered"] = centered
    return out


def out_of_fold_scores(features, y, folds):
    """Standardized ridge fitted on four folds, scores for the fifth."""
    scores = np.zeros(len(y))
    for k in range(5):
        test = folds == k
        train = ~test
        mu, sd = features[train].mean(0), features[train].std(0) + 1e-8
        weight = np.where(y[train] == 1, 0.5 / y[train].mean(), 0.5 / (1 - y[train].mean()))
        model = RidgeCV(alphas=ALPHAS).fit((features[train] - mu) / sd,
                                           np.where(y[train] == 1, 1.0, -1.0), sample_weight=weight)
        scores[test] = model.predict((features[test] - mu) / sd)
    return scores


def pooled_auroc(features, y, folds):
    """Pooled out-of-fold AUROC."""
    return roc_auc_score(y, out_of_fold_scores(features, y, folds))


def shuffled_row(labels, variants, folds):
    """(protocols, variants) AUROCs of every variant on one label shuffle."""
    return np.array([[pooled_auroc(x, labels, fold) for x in variants.values()]
                     for fold in folds.values()])


def summarize(names, folds, observed, null):
    """The result table, and the family-wise null report printed per protocol."""
    perms = len(null)
    earlier = np.array([n.split("|")[0] in EARLIER_ENCODERS for n in names])
    table = pd.DataFrame(observed.T, index=names, columns=list(folds))
    for p, protocol in enumerate(folds):
        every = null[:, p, :].max(1)
        only_earlier = null[:, p, earlier].max(1) if earlier.any() else every
        print(f"[{protocol}] family-wise null, all variants: median {np.median(every):.3f}, "
              f"95th {np.percentile(every, 95):.3f}, 99th {np.percentile(every, 99):.3f}; "
              f"earlier variants only: 95th {np.percentile(only_earlier, 95):.3f}")
        table[f"p_family_{protocol}"] = [(np.sum(every >= a) + 1) / (perms + 1)
                                         for a in observed[p]]
        table[f"p_own_{protocol}"] = [(np.sum(null[:, p, v] >= observed[p, v]) + 1) / (perms + 1)
                                      for v in range(len(names))]
        table[f"null_mean_{protocol}"] = null[:, p, :].mean(0)
    return table.sort_values("current", ascending=False)


def compare(table, path):
    """Print how far each variant moved from an earlier screen_results.csv."""
    before = pd.read_csv(path, index_col=0)
    shared = [n for n in before.index if n in table.index]
    columns = [c for c in ("current", "site_grouped") if c in table and c in before]
    diff = (table.loc[shared, columns] - before.loc[shared, columns]).abs()
    print(f"\nagainst {path}: {len(shared)} shared variants, largest change "
          f"{diff.to_numpy().max():.4f}")
    print(diff.sort_values("current", ascending=False).head(5).round(4).to_string())


def label_shuffles(y, perms):
    """The seeded label shuffles every variant is scored on."""
    rng = np.random.default_rng(0)
    return [rng.permutation(y) for _ in range(perms)]


def main():
    """Score every variant on each protocol and compare with the family-wise permutation null."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--dir", default="incoming/frozen_probe")
    parser.add_argument("--perms", type=int, default=1000)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--tumor-only", action="store_true")
    parser.add_argument("--tag", default="")
    parser.add_argument("--compare")
    parser.add_argument("--site-folds")
    args = parser.parse_args()
    directory = Path(args.dir)
    patients, y, folds, tiles, index, rows = read_inputs(
        directory, {"reference_only": args.reference_only, "tumor_only": args.tumor_only,
                    "site_folds": args.site_folds})
    variants = build_variants(tiles, index, patients, rows)
    names = list(variants)
    observed = np.array([[pooled_auroc(x, y, f) for x in variants.values()]
                         for f in folds.values()])
    null = np.array(Parallel(n_jobs=args.jobs)(
        delayed(shuffled_row)(s, variants, folds) for s in label_shuffles(y, args.perms)))
    print(f"{len(patients)} patients, {y.sum()} methylated, {len(rows)} tiles, "
          f"{len(variants)} variants, {args.perms} shuffles")
    table = summarize(names, folds, observed, null)
    pd.set_option("display.width", 220)
    print(table.round(3).to_string())
    table.to_csv(directory / f"screen_results{args.tag}.csv")
    np.savez_compressed(directory / f"screen_null{args.tag}.npz", null=null, observed=observed,
                        variants=np.array(names), protocols=np.array(list(folds)))
    if args.compare:
        compare(table, args.compare)


if __name__ == "__main__":
    main()
