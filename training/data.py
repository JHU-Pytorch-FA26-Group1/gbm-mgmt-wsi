"""Patient bags and single tiles for training and evaluation: roles, pool limits, tile processing,
the bag dataset and the class-balanced tile dataset.

A pool is a patient's packaged tiles after any per-patient limit; a bag is the tiles drawn from the
pool for one patient in one epoch. A tile goes through: read and hash-check, optional JPEG round
trip, stain normalization (Macenko, or Vahadane per slide), augmentation (training only; color
jitter acts after stain normalization), then tensor normalization.
"""
import hashlib
import io
import math
import multiprocessing
import os

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset, Sampler

import loader

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def worker_context(workers):
    """The start method for loader workers: None without workers, else a forkserver.

    Workers forked from a server that already imported torch and TIAToolbox start in seconds; with
    spawn each one re-imports them, and with fork they crashed on macOS with HDF5 files open. Each
    worker keeps its math libraries to one thread, since a container reports the host's cores.
    """
    if not workers:
        return None
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    multiprocessing.set_forkserver_preload(["torch", "numpy", "pandas", "h5py", "PIL",
                                            "tiatoolbox.tools.stainnorm", "training.data"])
    return "forkserver"


def _rng(*parts):
    """A generator seeded from the parts, so a draw depends only on them."""
    key = hashlib.sha256("|".join(str(part) for part in parts).encode()).digest()
    return np.random.default_rng(int.from_bytes(key[:8], "big"))


VALIDATION_MODES = ("held_out", "inner", "none")


def inner_validation(patients, labels, fraction, seed, fold):
    """The inner validation patients: `fraction` of each class of `patients`, a seeded draw.

    Raises if a class would give no patient to validation or none to training.
    """
    chosen = []
    for label in (1, 0):
        members = sorted(patient for patient in patients if labels[patient] == label)
        take = round(fraction * len(members))
        if not 1 <= take < len(members):
            raise ValueError(f"inner validation {fraction} of {len(members)} "
                             f"{'methylated' if label else 'unmethylated'} patients")
        order = _rng(seed, "inner", fold, label).permutation(len(members))[:take]
        chosen.extend(members[index] for index in order)
    return sorted(chosen)


def split_patients(tiles, fold, smoke=False,  # pylint: disable=too-many-arguments
                   validation="held_out", *, fraction=None, labels=None, seed=0):
    """Return (tiles with `role` set, {"train", "validation", "test", "external"} patient lists).

    `fold` is 0 to 4, or "final" (every TCGA patient trains; no validation or test). The held-out
    fold is the test set. `validation` says which patients pick the epoch and the cutoff:
    "held_out" (the test patients themselves, as before), "inner" (`fraction` of each class of the
    training folds, drawn with `labels` and `seed`) or "none" (a fixed epoch count). With `smoke`,
    the validation patients also train, so the pipeline can be shown to run; its results are not
    valid.
    """
    if validation not in VALIDATION_MODES:
        raise ValueError(f"validation must be one of {VALIDATION_MODES}: {validation!r}")
    if fold == "final":
        tiles = tiles.assign(role=np.where(tiles["source"] == "CPTAC", "external", "train"))
    else:
        tiles = loader.with_roles(tiles, fold)
        tiles = tiles.assign(role=np.where(tiles["role"] == "validation", "test", tiles["role"]))
    groups = {role: sorted(tiles.loc[tiles["role"] == role, "patient_id"].unique())
              for role in ("train", "test", "external")}
    groups["validation"] = []
    if fold != "final":
        if validation == "held_out":
            groups["validation"] = groups["test"]
        elif validation == "inner":
            groups["validation"] = inner_validation(groups["train"], labels, fraction, seed, fold)
            moved = set(groups["validation"])
            groups["train"] = [patient for patient in groups["train"] if patient not in moved]
            tiles = tiles.assign(role=np.where(tiles["patient_id"].isin(moved), "validation",
                                               tiles["role"]))
    if smoke:
        if not groups["validation"]:
            raise ValueError("a smoke run trains on the validation patients; there are none")
        groups["train"] = groups["validation"]
        tiles = tiles.assign(role=np.where(tiles["patient_id"].isin(groups["validation"]),
                                           "train", tiles["role"]))
    return tiles, {role: groups[role] for role in ("train", "validation", "test", "external")}


def limit_pool(tiles, limit, seed):
    """Keep at most `limit` tiles per patient; a smaller limit gives a subset of a larger one."""
    if limit is None:
        return tiles
    keep = []
    for patient, rows in tiles.groupby("patient_id", sort=True):
        order = _rng(seed, "pool", patient).permutation(len(rows))[:limit]
        keep.extend(rows.index[order])
    return tiles.loc[sorted(keep)]


def tiles_per_patient(tiles):
    """{patient_id: number of tiles}."""
    return tiles.groupby("patient_id").size().to_dict()


def jpeg_round_trip(rgb, quality):
    """The tile as it would look stored as JPEG at `quality`; unchanged when quality is None."""
    if quality is None:
        return rgb
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="JPEG", quality=quality)
    return np.asarray(Image.open(io.BytesIO(buffer.getvalue())).convert("RGB"))


def _crop(rgb, rng, min_scale):
    """A random crop of min_scale to 1 of the tile's area, resized back to the tile's size."""
    height, width = rgb.shape[:2]
    side = math.sqrt(rng.uniform(min_scale, 1.0))
    crop_h, crop_w = max(1, round(height * side)), max(1, round(width * side))
    top = int(rng.integers(height - crop_h + 1))
    left = int(rng.integers(width - crop_w + 1))
    patch = Image.fromarray(rgb[top:top + crop_h, left:left + crop_w])
    return np.asarray(patch.resize((width, height), Image.Resampling.BILINEAR))


def _jitter(rgb, rng, strength):
    """Brightness, contrast and saturation, each scaled by a factor in 1 +- strength."""
    image = Image.fromarray(rgb)
    for enhancer in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        image = enhancer(image).enhance(rng.uniform(1 - strength, 1 + strength))
    return np.asarray(image)


def augment(rgb, rng, crop_scale=None, color_jitter=None):
    """A random flip and quarter turn, then the optional crop and color jitter.

    The flip and turn draw first, so a tile gets the same ones with the optional steps on or off.
    """
    if rng.random() < 0.5:
        rgb = rgb[:, ::-1]
    if rng.random() < 0.5:
        rgb = rgb[::-1]
    rgb = np.ascontiguousarray(np.rot90(rgb, int(rng.integers(4))))
    if crop_scale is not None:
        rgb = _crop(rgb, rng, crop_scale)
    if color_jitter is not None:
        rgb = _jitter(rgb, rng, color_jitter)
    return rgb


def to_tensor(rgb):
    """Channels-first float tensor, scaled to 0-1 and normalized with the ImageNet statistics."""
    scaled = (rgb.astype(np.float32) / 255 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(scaled.transpose(2, 0, 1)))


class TilePipeline:  # pylint: disable=too-many-instance-attributes
    """Reads and processes tiles for one process; the reader is rebuilt after a fork."""

    def __init__(self, package, settings, normalizer=None, failure_log=None):
        if normalizer is not None and failure_log is None:
            raise ValueError("a normalizer needs a failure_log, so failed tiles are recorded")
        self.package = package
        self.jpeg_quality = settings["jpeg_quality"]
        self.crop_scale = settings["crop_scale"]
        self.color_jitter = settings["color_jitter"]
        self.seed = settings["seed"]
        self.normalizer = normalizer
        self.failure_log = failure_log
        self._reader = None
        self._pid = None

    def __getstate__(self):
        """Pickle without the reader: HDF5 handles cannot be pickled, and a worker opens its own."""
        return {**self.__dict__, "_reader": None, "_pid": None}

    @property
    def reader(self):
        """A TileReader owned by the current process (HDF5 handles are not shared across forks)."""
        if self._reader is None or self._pid != os.getpid():
            self._reader = loader.TileReader(self.package)
            self._pid = os.getpid()
        return self._reader

    def tile(self, row, rng=None):
        """One processed tile tensor; `rng` turns augmentation on."""
        rgb = jpeg_round_trip(self.reader.read(row), self.jpeg_quality)
        if self.normalizer is not None:
            normalizer = (self.normalizer.for_slide(row["slide_id"])
                          if hasattr(self.normalizer, "for_slide") else self.normalizer)
            rgb = loader.normalize_tile(normalizer, rgb, row["patch_id"], self.failure_log)
        if rng is not None:
            rgb = augment(rgb, rng, self.crop_scale, self.color_jitter)
        return to_tensor(rgb)


class EpochSampler(Sampler):
    """Yields (epoch, patient index) in a seeded order that changes every epoch.

    The epoch travels with the index, so workers that outlive an epoch still draw its bags.
    """

    def __init__(self, count, seed):
        super().__init__()
        self.count = count
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        """Choose the epoch the next pass belongs to."""
        self.epoch = epoch

    def __len__(self):
        return self.count

    def __iter__(self):
        order = _rng(self.seed, "order", self.epoch).permutation(self.count)
        return iter([(self.epoch, int(index)) for index in order])


class BagDataset(Dataset):
    """One patient's bag per item, asked for as (epoch, index): (tensor [tiles, 3, H, W], label)."""

    def __init__(self, tiles, patients, labels, settings, pipeline):
        pool = tiles[tiles["patient_id"].isin(patients)]
        self.tiles = limit_pool(pool, settings["max_tiles_per_patient"], settings["seed"])
        self.patients = list(patients)
        self.labels = labels
        self.seed = settings["seed"]
        self.count = settings["tiles_per_bag"]
        self.pipeline = pipeline

    def __len__(self):
        return len(self.patients)

    def bag_rows(self, index, epoch):
        """The pool rows drawn for patient `index` in `epoch`."""
        return loader.training_sample(self.tiles, self.patients[index], epoch,
                                      seed=self.seed, count=self.count)

    def __getitem__(self, key):
        epoch, index = key
        rows = self.bag_rows(index, epoch)
        tensors = [self.pipeline.tile(row, _rng(self.seed, "augment", epoch, row["patch_id"]))
                   for _, row in rows.iterrows()]
        return torch.stack(tensors), torch.tensor(float(self.labels[self.patients[index]]))


class EvalChunks(Dataset):
    """Each patient's evaluation pool in a fixed order; item i is (patient, tensor [n, 3, H, W]).

    A loader with workers returns items in order, so scoring with workers matches scoring without.
    """

    def __init__(self, tiles, patients, settings, pipeline, batch_size=64):
        self.chunks = []
        for patient in patients:
            pool = limit_pool(tiles[tiles["patient_id"] == patient],
                              settings["max_eval_tiles_per_patient"], settings["seed"])
            self.chunks.extend((patient, chunk)
                               for chunk in loader.evaluation_batches(pool, patient, batch_size))
        self.pipeline = pipeline

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, index):
        patient, rows = self.chunks[index]
        return patient, torch.stack([self.pipeline.tile(row) for _, row in rows.iterrows()])


TILE_COLUMNS = ("source", "patient_id", "slide_id", "patch_id", "stored", "h5", "h5_index",
                "pixel_sha256", "slide_relpath", "part_dir", "x_target", "y_target")
TILE_SAMPLING = ("class", "patient")


def _take(rng, positions, count):
    """`count` of `positions`: without replacement while they last, then with replacement."""
    if count <= len(positions):
        return rng.choice(positions, count, replace=False)
    extra = rng.choice(positions, count - len(positions), replace=True)
    return np.concatenate([rng.permutation(positions), extra])


class BalancedTileSampler(Sampler):
    """Yields (epoch, draw, position): the same number of tiles from each class every epoch.

    "class" draws uniformly over a class's tiles, so a patient's share follows its tile count (as
    He et al. 2024 balanced their patches). "patient" splits a class's draws evenly over its
    patients, then draws within each. A pool smaller than its share is used whole, then drawn
    again with replacement. The draw depends only on the seed and the epoch.
    """

    def __init__(self, patients, labels, per_class, seed, mode):
        super().__init__()
        if mode not in TILE_SAMPLING:
            raise ValueError(f"tile sampling must be one of {TILE_SAMPLING}: {mode!r}")
        patients, labels = np.asarray(patients), np.asarray(labels)
        self.groups = {}
        for label in (1, 0):
            positions = np.flatnonzero(labels == label)
            if not len(positions):  # pylint: disable=use-implicit-booleaness-not-len
                name = "methylated" if label else "unmethylated"
                raise ValueError(f"no {name} tiles to train on")
            self.groups[label] = [positions[patients[positions] == patient]
                                  for patient in sorted(set(patients[positions]))]
        self.per_class = per_class
        self.seed = seed
        self.mode = mode
        self.epoch = 0

    def set_epoch(self, epoch):
        """Choose the epoch the next pass belongs to."""
        self.epoch = epoch

    def __len__(self):
        return 2 * self.per_class

    def positions(self, epoch):
        """The tile positions drawn for `epoch`, in training order."""
        rng = _rng(self.seed, "tiles", self.mode, epoch)
        chosen = []
        for label in (1, 0):
            pools = self.groups[label]
            if self.mode == "class":
                chosen.append(_take(rng, np.concatenate(pools), self.per_class))
                continue
            counts = np.full(len(pools), self.per_class // len(pools))
            counts[rng.choice(len(pools), self.per_class % len(pools), replace=False)] += 1
            chosen.extend(_take(rng, pool, int(count)) for pool, count in zip(pools, counts))
        return rng.permutation(np.concatenate(chosen))

    def __iter__(self):
        return iter([(self.epoch, draw, int(position))
                     for draw, position in enumerate(self.positions(self.epoch))])


class TileDataset(Dataset):
    """Training tiles of `patients`, each with its patient's label, asked for as (epoch, draw,
    position): (tensor [3, H, W], label). The draw number seeds the augmentation, so a tile drawn
    twice in an epoch is augmented twice."""

    def __init__(self, tiles, patients, labels, settings, pipeline):
        pool = tiles[tiles["patient_id"].isin(patients)]
        pool = limit_pool(pool, settings["max_tiles_per_patient"], settings["seed"])
        self.tiles = pool.loc[:, list(TILE_COLUMNS)].reset_index(drop=True)
        self.patients = self.tiles["patient_id"].to_numpy()
        self.labels = np.array([labels[patient] for patient in self.patients], dtype=np.int64)
        self.seed = settings["seed"]
        self.pipeline = pipeline

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, key):
        epoch, draw, position = key
        row = self.tiles.iloc[position]
        tensor = self.pipeline.tile(row, _rng(self.seed, "augment", epoch, draw))
        return tensor, torch.tensor(float(self.labels[position]))
