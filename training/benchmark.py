"""Time a tile model's two halves apart: the data loader (read, stain, augment) and the GPU step.

The slower of the two sets the pace of training; the numbers size an epoch before a long run.
"""
import tempfile
import time

import torch

from training import config, data, experiment, models, tile_run, train


def time_loader(settings, steps):  # pylint: disable=too-many-locals
    """(tiles per second through fold 0's training loader, one batch from it); the first batch is
    not timed, since the workers start then."""
    tiles, groups, labels = experiment.split_for_run(settings, 0)
    package = config.repo_path(settings["package_dir"])
    with tempfile.TemporaryDirectory() as scratch:
        plain = data.TilePipeline(package, settings)
        normalizer, record = experiment.build_normalizer(settings, 0, tiles, plain.reader, scratch)
        pipeline = data.TilePipeline(package, settings, normalizer, record["failure_log"])
        dataset = data.TileDataset(tiles, groups["train"], labels, settings, pipeline)
        sampler, batches = tile_run.build_loader(dataset, settings, "cpu")
        sampler.set_epoch(1)
        iterator = iter(batches)
        first = next(iterator)
        started, seen = time.perf_counter(), 0
        for _ in range(steps):
            images, _ = next(iterator)
            seen += len(images)
        return seen / (time.perf_counter() - started), first


def time_steps(settings, device, batch, steps, warmup=3):
    """(tiles per second, peak MB) for training steps that reuse one loader batch."""
    model = models.build_model(settings, settings["backbone"]).to(device)
    precision = train.Precision(settings["mixed_precision"], device)
    optimizer = train.make_optimizer(settings, model, settings["stages_real"][0]["learning_rate"])
    loss_fn = torch.nn.BCEWithLogitsLoss()
    size = len(batch[0])
    batch = [batch]
    for _ in range(warmup):
        train.train_tile_epoch(model, batch, optimizer, loss_fn, precision=precision)
    experiment.reset_peak_memory(device)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    for _ in range(steps):
        train.train_tile_epoch(model, batch, optimizer, loss_fn, precision=precision)
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)
    return size * steps / (time.perf_counter() - started), experiment.peak_memory_mb(device)


def run(settings, device, steps):
    """{"loader_tiles_per_second", "gpu_tiles_per_second", "peak_memory_mb", ...} for the config."""
    if settings["model_kind"] != "tile":
        raise RuntimeError("the benchmark times tile models")
    loader, batch = time_loader(settings, steps)
    gpu, memory = time_steps(settings, device, batch, steps)
    per_epoch = 2 * settings["tiles_per_class_per_epoch"]
    return {"loader_tiles_per_second": round(loader, 1), "gpu_tiles_per_second": round(gpu, 1),
            "peak_memory_mb": memory, "precision": train.Precision(
                settings["mixed_precision"], device).name,
            "num_workers": settings["num_workers"],
            "minutes_per_epoch_of_training": round(per_epoch / min(loader, gpu) / 60, 1)}
