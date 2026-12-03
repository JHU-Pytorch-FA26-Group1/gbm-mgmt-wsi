"""Tile-level and tissue-type-cluster screens on frozen embeddings, with family-wise nulls.

    python experiments/frozen_features/screen_tiles.py --encoders swin_norm,phikon_norm
        [--dir incoming/frozen_probe] [--perms 200] [--tile-cap 256] [--reference-only]
        [--tumor-only] [--tag _tumor] [--site-folds folds.csv]

tile_level: a ridge classifier trained on the tiles of the four training folds, every tile
carrying its patient's label (the He et al. recipe on frozen features), scored on the held-out
fold's tiles and averaged per patient. The ridge strength is not tuned: three fixed values are
three variants.
cluster: tiles of all patients are grouped into 8 tissue-type clusters by k-means (no labels),
and each cluster's patient mean embedding is scored on its own, to see whether any tissue type
carries signal the all-tile mean hides.
Both families use the same label shuffles for every variant, and the 95th percentile of the
largest shuffled AUROC is the threshold a variant must clear.

--tile-cap keeps at most that many tiles per patient (a seeded draw; 0 keeps them all), because
the ridge holds every tile in memory. --reference-only keeps only the earlier run's tiles (see
embed_variants.py --reference-meta), which with --tile-cap 0 reproduces the Nov 25 screen.
--tumor-only keeps the tiles marked in_tumor; --tag is added to the output name.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

import screen_ideas as si

TILE_ALPHAS = (1e3, 1e4, 1e5)
CLUSTERS = 8


class TileFolds:
    """Per outer fold: the eigendecomposition of the standardized training tiles, so any ridge
    strength and any labels are cheap."""

    def __init__(self, tiles, index, folds):
        self.parts = []
        for k in range(5):
            tile_test = (folds == k)[index]
            train, test = tiles[~tile_test], tiles[tile_test]
            mu, sd = train.mean(0), train.std(0) + 1e-8
            x_train, x_test = (train - mu) / sd, (test - mu) / sd
            values, vectors = np.linalg.eigh(x_train.T @ x_train)
            self.parts.append((~tile_test, tile_test, x_train, x_test, values, vectors))
        self.index = index
        self.folds = folds
        self.cached = (None, None)

    def label_terms(self, y):
        """Per fold, x_train.T @ centred labels. It does not depend on the ridge strength, so it
        is kept for all three."""
        key = y.tobytes()
        if self.cached[0] != key:
            terms = []
            for train_mask, _, x_train, *_ in self.parts:
                tile_y = np.where(y[self.index[train_mask]] == 1, 1.0, -1.0)
                weight = np.where(tile_y > 0, 0.5 / (tile_y > 0).mean(), 0.5 / (tile_y < 0).mean())
                centred = tile_y * weight
                terms.append(x_train.T @ (centred - centred.mean()))
            self.cached = (key, terms)
        return self.cached[1]

    def scores(self, y, alpha):
        """Out-of-fold patient scores: mean tile score for each held-out patient."""
        out = np.zeros(len(y))
        terms = self.label_terms(y)
        for k, (_, test_mask, _, x_test, values, vectors) in enumerate(self.parts):
            w = vectors @ ((vectors.T @ terms[k]) / (values + alpha))
            patients = self.index[test_mask]
            sums = np.bincount(patients, weights=x_test @ w, minlength=len(y))
            counts = np.bincount(patients, minlength=len(y))
            held = self.folds == k
            out[held] = sums[held] / counts[held]
        return out


def cluster_means(tiles, index, count, labels):
    """(clusters, patients, dim): each patient's mean over a cluster's tiles, shrunk to the
    patient's overall mean."""
    overall, _ = si.patient_means(tiles, index, count)
    out = np.zeros((CLUSTERS, count, tiles.shape[1]))
    for c in range(CLUSTERS):
        pick = labels == c
        member = sparse.csr_matrix((np.ones(pick.sum()), (index[pick], np.arange(pick.sum()))),
                                   shape=(count, pick.sum()))
        number = np.bincount(index[pick], minlength=count)
        out[c] = (member @ tiles[pick] + 5 * overall) / (number[:, None] + 5)
    return out


def cluster_family(tiles, index, count):
    """{variant name: (patients, dim) means}: k-means tissue clusters of each encoder's tiles."""
    family = {}
    for name, matrix in tiles.items():
        scaled = PCA(50, random_state=0).fit_transform(
            (matrix - matrix.mean(0)) / (matrix.std(0) + 1e-8))
        labels = KMeans(CLUSTERS, n_init=4, random_state=0).fit_predict(scaled)
        means = cluster_means(matrix, index, count, labels)
        share = np.bincount(labels, minlength=CLUSTERS) / len(labels)
        for c in range(CLUSTERS):
            family[f"{name}|cluster{c} ({share[c]:.0%} of tiles)"] = means[c]
    return family


def tile_level(protocol, fold, inputs, shuffles):
    """(protocol, family, {variant: AUROC}, threshold, null median) of the tile-level ridge.
    `inputs` is (tiles, index, y)."""
    tiles, index, y = inputs
    family = {}
    for name, matrix in tiles.items():
        handle = TileFolds(matrix, index, fold)
        for alpha in TILE_ALPHAS:
            family[f"{name}|tile_level|alpha={alpha:g}"] = (
                lambda labels, h=handle, a=alpha: roc_auc_score(labels, h.scores(labels, a)))
    null = [max(f(s) for f in family.values()) for s in shuffles]
    return (protocol, "tile_level", {key: f(y) for key, f in family.items()},
            np.percentile(null, 95), np.median(null))


def cluster_level(protocol, fold, y, shuffles, clusters):
    """The same for the tissue-cluster means."""
    null = [max(si.pooled_auroc(x, s, fold) for x in clusters.values()) for s in shuffles]
    observed = {key: si.pooled_auroc(x, y, fold) for key, x in clusters.items()}
    return protocol, "cluster", observed, np.percentile(null, 95), np.median(null)


def report(results):
    """Print the best variants of each family against its threshold."""
    for protocol, kind, observed, threshold, median in results:
        print(f"\n[{protocol}] {kind}: family-wise null median {median:.3f}, "
              f"95th percentile {threshold:.3f}")
        for key, value in sorted(observed.items(), key=lambda kv: -kv[1])[:8]:
            mark = "   <-- above the threshold" if value > threshold else ""
            print(f"   {value:.3f}  {key}{mark}")


def main():
    """Score the tile-level and cluster variants against their shuffled-label nulls."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("--dir", default="incoming/frozen_probe")
    parser.add_argument("--encoders", default="swin_norm")
    parser.add_argument("--perms", type=int, default=200)
    parser.add_argument("--tile-cap", type=int, default=256)
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--tumor-only", action="store_true")
    parser.add_argument("--tag", default="")
    parser.add_argument("--site-folds")
    args = parser.parse_args()
    directory = Path(args.dir)
    patients, y, folds, memmaps, index, rows = si.read_inputs(
        directory, {"reference_only": args.reference_only, "tumor_only": args.tumor_only,
                    "cap": args.tile_cap or None, "site_folds": args.site_folds})
    tiles = {name: np.asarray(memmaps[name][rows]) for name in args.encoders.split(",")}
    shuffles = si.label_shuffles(y, args.perms)
    clusters = cluster_family(tiles, index, len(patients))
    results = []
    for protocol, fold in folds.items():
        results.append(tile_level(protocol, fold, (tiles, index, y), shuffles))
        results.append(cluster_level(protocol, fold, y, shuffles, clusters))
    print(f"{len(patients)} patients, {y.sum()} methylated, {args.perms} shuffles, "
          f"encoders {list(tiles)}")
    report(results)
    pd.DataFrame([(p, k, key, v, threshold, median)
                  for p, k, o, threshold, median in results for key, v in o.items()],
                 columns=["protocol", "family", "variant", "auroc", "bar95", "null_median"]
                 ).to_csv(directory / f"screen_tiles_results{args.tag}.csv", index=False)


if __name__ == "__main__":
    main()
