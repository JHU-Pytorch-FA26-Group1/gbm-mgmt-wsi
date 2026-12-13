"""Vahadane stain normalization with one source stain matrix per slide.

Vahadane et al. (2016) find each image's two stain vectors by sparse, non-negative dictionary
learning on its optical densities. TIAToolbox 2.1.3's VahadaneExtractor fits scikit-learn on the
transposed problem and returns the codes rather than the dictionary, so its stain vectors can have
negative entries (its own warning cites issue #382). Here the dictionary is fitted the way
StainTools and the paper set it up: pixels as samples, two components, non-negative dictionary and
codes, L1 weight 0.1, on a seeded sample of tissue pixels (TIAToolbox's luminosity mask, 0.8).

The target is fitted once on TCGA tiles. Each slide's source matrix and 99th-percentile
concentrations are fitted once on a sample of that slide's tiles, so a tile is normalized by a
least-squares solve with its slide's matrix: the arithmetic of TIAToolbox's
StainNormalizer.transform with the source statistics taken per slide instead of per tile.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import loader
from common import sha256_file

LUMINOSITY_THRESHOLD = 0.8   # TIAToolbox VahadaneExtractor default
REGULARIZER = 0.1            # TIAToolbox VahadaneExtractor default; lambda in StainTools
PIXEL_SAMPLE = 5000          # tissue pixels the dictionary is fitted on
MAX_ITER = 100


def _rng(*parts):
    from training.data import _rng as seeded   # pylint: disable=import-outside-toplevel
    return seeded(*parts)


def optical_density(rgb):
    """(pixels, 3) optical densities, as TIAToolbox's rgb2od (zeros read as 1, floor 1e-6)."""
    from tiatoolbox.utils.transforms import rgb2od  # pylint: disable=import-outside-toplevel
    return rgb2od(np.array(rgb, dtype=np.uint8)).reshape(-1, 3)   # rgb2od edits its input


def stain_matrix(rgb, seed):
    """(2, 3) unit stain vectors, hematoxylin first, from one image (tiles stacked are fine)."""
    # pylint: disable=import-outside-toplevel
    from sklearn.decomposition import DictionaryLearning
    from tiatoolbox.tools.stainextract import get_luminosity_tissue_mask
    image = np.array(rgb, dtype=np.uint8)
    mask = get_luminosity_tissue_mask(image, threshold=LUMINOSITY_THRESHOLD).reshape(-1)
    od = optical_density(image)[mask]
    if len(od) < 100:
        raise ValueError(f"{len(od)} tissue pixels")
    rng = _rng(seed, "pixels")
    sample = od[np.sort(rng.choice(len(od), min(len(od), PIXEL_SAMPLE), replace=False))]
    learner = DictionaryLearning(n_components=2, alpha=REGULARIZER, fit_algorithm="cd",
                                 transform_algorithm="lasso_cd", positive_dict=True,
                                 positive_code=True, max_iter=MAX_ITER,
                                 random_state=int(rng.integers(2 ** 31)))
    vectors = learner.fit(sample).components_
    norms = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(vectors).all() or (norms <= 0).any():
        raise ValueError("degenerate stain vectors")
    vectors = vectors / norms[:, None]
    if vectors[0, 0] < vectors[1, 0]:   # hematoxylin absorbs more red (TIAToolbox's ordering)
        vectors = vectors[[1, 0]]
    return vectors


def concentrations(rgb, vectors):
    """(pixels, 2) stain concentrations by least squares, as StainNormalizer.get_concentrations."""
    return optical_density(rgb) @ np.linalg.pinv(vectors.T).T


def fit_stains(rgb, seed):
    """(stain vectors (2, 3), 99th-percentile concentrations (2,)) of one image."""
    vectors = stain_matrix(rgb, seed)
    max_c = np.percentile(concentrations(rgb, vectors), 99, axis=0)
    if not np.isfinite(max_c).all() or (max_c <= 0).any():
        raise ValueError(f"max concentrations {np.round(max_c, 4).tolist()}")
    return vectors, max_c


class SlideTransform:  # pylint: disable=too-few-public-methods
    """Normalizes tiles of one slide: its stain statistics in, the target's out."""

    def __init__(self, source, source_max_c, target, target_max_c):
        self.unmix = np.linalg.pinv(np.asarray(source).T).T
        self.scale = np.asarray(target_max_c) / np.asarray(source_max_c)
        self.target = np.asarray(target)

    def transform(self, rgb):
        """The tile with the target's stains, as uint8 (truncated, as TIAToolbox does)."""
        mixed = (optical_density(rgb) @ self.unmix) * self.scale
        out = np.clip(255 * np.exp(-mixed @ self.target), 0, 255)
        return out.reshape(np.shape(rgb)).astype(np.uint8)


class SlideVahadane:
    """A target and one fitted source per slide; for_slide(slide_id) gives its transform."""

    def __init__(self, target, target_max_c, slides):
        self.target = np.asarray(target)
        self.target_max_c = np.asarray(target_max_c)
        self.slides = dict(slides)
        self._made = {}

    def for_slide(self, slide_id):
        """The SlideTransform for `slide_id`; raises KeyError for a slide that was not fitted."""
        if slide_id not in self._made:
            source, max_c = self.slides[slide_id]
            self._made[slide_id] = SlideTransform(source, max_c, self.target, self.target_max_c)
        return self._made[slide_id]

    def __getstate__(self):
        return {**self.__dict__, "_made": {}}


def _sample(rows, count, *key):
    """Up to `count` rows, a seeded draw that depends only on the key."""
    order = _rng(*key).permutation(len(rows))[:count]
    return rows.iloc[np.sort(order)]


_READER = None


def _start_worker(package):
    global _READER   # pylint: disable=global-statement
    _READER = loader.TileReader(package)


def _fit_one(job):
    """(slide_id, vectors, max_c, error) for one slide's rows; tries three pixel draws."""
    slide_id, rows, seed = job
    image = np.concatenate([_READER.read(row) for _, row in rows.iterrows()], axis=0)
    error = ""
    for attempt in range(3):
        try:
            vectors, max_c = fit_stains(image, (seed, slide_id, attempt))
            return slide_id, vectors, max_c, ""
        except ValueError as failure:
            error = str(failure)
    return slide_id, None, None, error


def fit_package(tiles, package, *, seed=0, per_slide=16, target_tiles=64,  # pylint: disable=too-many-arguments,too-many-locals
                workers=0):
    """(target, target_max_c, {slide_id: (vectors, max_c)}, facts) for every slide in `tiles`.

    The target is fitted on one tile from each of up to `target_tiles` TCGA patients (a seeded,
    label-free draw); each slide's source on up to `per_slide` of its tiles. Raises if any slide
    fails three pixel draws, naming the slides.
    """
    tcga = tiles[tiles["source"] == "TCGA"].sort_values("patch_id")
    patients = sorted(tcga["patient_id"].unique())
    chosen = [patients[i] for i in np.sort(
        _rng(seed, "target patients").permutation(len(patients))[:target_tiles])]
    target_rows = [_sample(tcga[tcga["patient_id"] == patient], 1, seed, "target", patient)
                   for patient in chosen]
    with loader.TileReader(package) as reader:
        image = np.concatenate([reader.read(rows.iloc[0]) for rows in target_rows], axis=0)
    target, target_max_c = fit_stains(image, (seed, "target"))
    ordered = tiles.sort_values("patch_id")
    jobs = [(slide_id, _sample(rows, per_slide, seed, "slide", slide_id), seed)
            for slide_id, rows in ordered.groupby("slide_id", sort=True)]
    if workers:
        from training.data import worker_context  # pylint: disable=import-outside-toplevel
        import multiprocessing  # pylint: disable=import-outside-toplevel
        context = multiprocessing.get_context(worker_context(workers))
        with ProcessPoolExecutor(workers, mp_context=context, initializer=_start_worker,
                                 initargs=(package,)) as pool:
            results = list(pool.map(_fit_one, jobs, chunksize=4))
    else:
        _start_worker(package)
        results = [_fit_one(job) for job in jobs]
    failed = {slide_id: error for slide_id, _, _, error in results if error}
    if failed:
        raise RuntimeError(f"{len(failed)} slides failed: "
                           + "; ".join(f"{s} ({e})" for s, e in list(failed.items())[:5]))
    slides = {slide_id: (vectors, max_c) for slide_id, vectors, max_c, _ in results}
    facts = {"seed": seed, "per_slide": per_slide, "target_patients": len(chosen),
             "slides": len(slides), "pixel_sample": PIXEL_SAMPLE, "regularizer": REGULARIZER,
             "luminosity_threshold": LUMINOSITY_THRESHOLD}
    return target, target_max_c, slides, facts


def save(path, target, target_max_c, slides, facts):
    """Write the .npz and a .json record beside it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = sorted(slides)
    np.savez(path, target=target, target_max_c=target_max_c, slide_ids=np.array(ids, dtype=str),
             slide_vectors=np.stack([slides[s][0] for s in ids]),
             slide_max_c=np.stack([slides[s][1] for s in ids]))
    record = {**facts, "file": path.name, "sha256": sha256_file(path),
              "target": np.asarray(target).tolist(),
              "target_max_c": np.asarray(target_max_c).tolist(),
              "fitted_at_utc": datetime.now(timezone.utc).isoformat()}
    path.with_suffix(".json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def load(path, slide_ids):
    """(SlideVahadane, record) from a saved file; raises if a slide in `slide_ids` is missing."""
    path = Path(path)
    arrays = np.load(path, allow_pickle=False)
    target, target_max_c = arrays["target"], arrays["target_max_c"]
    vectors, max_c = arrays["slide_vectors"], arrays["slide_max_c"]
    ids = [str(s) for s in arrays["slide_ids"]]
    if (target.shape != (2, 3) or target_max_c.shape != (2,) or vectors.shape != (len(ids), 2, 3)
            or max_c.shape != (len(ids), 2)):
        raise ValueError(f"{path.name} is not a Vahadane file")
    missing = sorted(set(slide_ids) - set(ids))
    if missing:
        raise ValueError(f"{path.name} lacks {len(missing)} slides, e.g. {missing[:3]}")
    slides = {s: (vectors[i], max_c[i]) for i, s in enumerate(ids)}
    record = {"vahadane_file": path.name, "vahadane_sha256": sha256_file(path),
              "target": target.tolist(), "target_max_c": target_max_c.tolist()}
    return SlideVahadane(target, target_max_c, slides), record
