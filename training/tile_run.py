"""One tile-model run: every tile carries its patient's label (He et al. 2024, "whole tissue").

Each epoch draws `tiles_per_class_per_epoch` tiles from each class of the training patients,
augmented with a flip and a quarter turn, in batches of `tile_batch_size`. The validation
patients pick the epoch (patient AUROC or tile loss) and, with inner validation, the cutoff
(Youden). The held-out fold is scored once at the end: every tile, then one score per patient
(`aggregation`). A run folder holds metrics.csv, predictions.csv (one row per held-out patient,
with the run's cutoff), tile_predictions.csv.gz (one row per scored tile) and run_record.json.
"""
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from training import config, data, evaluate, experiment, metrics as metric_tools, models  # pylint: disable=cyclic-import
from training import tracking, train

METRIC_FIELDS = ("stage", "epoch", "train_loss", "validation_loss", "validation_auroc",
                 "learning_rate", "train_seconds", "validation_seconds", "peak_memory_mb")
PREDICTION_FIELDS = ("patient_id", "fold", "label", "score", "score_mean", "score_he_weighted",
                     "tiles", "cutoff")
FIXED_CUTOFF = 0.5


def record_epoch(context, row):
    """Append one epoch's row to metrics.csv and send it to W&B when it is on."""
    experiment.append_row(context["run_dir"] / "metrics.csv", METRIC_FIELDS, row)
    tracking.log(context["wandb"], dict(zip(METRIC_FIELDS, row)))


def score(model, patients, context, settings):
    """(one row per tile, one row per patient) for `patients`, pools limited as `settings` says."""
    scored = evaluate.predict_tiles(
        model, context["tiles"], patients, settings, context["pipeline"],
        device=context["device"], batch_size=context["settings"]["tile_batch_size"],
        num_workers=context["settings"]["num_workers"], autocast=context["precision"].autocast)
    return scored, evaluate.patient_scores(scored, context["settings"]["aggregation"])


def validation_numbers(model, context):
    """(mean tile loss, patient AUROC, patient scores) on the validation patients."""
    labels = context["labels"]
    scored, patients = score(model, context["groups"]["validation"], context, context["capped"])
    targets = torch.tensor([float(labels[p]) for p in scored["patient_id"]])
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        torch.tensor(scored["logit"].to_numpy(), dtype=torch.float32), targets).item()
    auroc = metric_tools.auroc([labels[p] for p in patients["patient_id"]], patients["score"])
    return loss, auroc, patients


def make_schedule(settings, optimizer, stage, steps):
    """The per-step warmup and cosine schedule, or None."""
    if settings["scheduler"] != "warmup_cosine":
        return None
    return train.warmup_cosine(optimizer, stage["epochs"] * steps,
                               settings["warmup_epochs"] * steps,
                               settings["min_learning_rate"] / stage["learning_rate"])


def run_stage(model, stage, index, context):
    """Train one stage; return its best epoch (the last one when nothing validates)."""
    settings, groups = context["settings"], context["groups"]
    optimizer = train.make_optimizer(settings, model, stage["learning_rate"])
    scheduler = make_schedule(settings, optimizer, stage, len(context["loader"]))
    loss_fn = torch.nn.BCEWithLogitsLoss()
    pending = {}

    def run_epoch(epoch):
        experiment.reset_peak_memory(context["device"])
        context["sampler"].set_epoch(epoch)
        started = time.perf_counter()
        loss = train.train_tile_epoch(model, context["loader"], optimizer, loss_fn,
                                      scheduler=scheduler, precision=context["precision"],
                                      label_smoothing=settings["label_smoothing"])
        pending.update(epoch=epoch, train_loss=loss, train_seconds=time.perf_counter() - started,
                       learning_rate=optimizer.param_groups[0]["lr"])
        return loss

    def validate():
        started = time.perf_counter()
        loss, auroc, _ = validation_numbers(model, context)
        record_epoch(context, (index + 1, pending["epoch"], pending["train_loss"], loss, auroc,
                               pending["learning_rate"], round(pending["train_seconds"], 1),
                               round(time.perf_counter() - started, 1),
                               experiment.peak_memory_mb(context["device"])))
        return -auroc if settings["early_stopping_metric"] == "auroc" else loss

    if context["final"] or not groups["validation"]:
        train.fit_fixed(stage["epochs"], run_epoch, lambda epoch, loss: record_epoch(
            context, (index + 1, epoch, loss, "", "", pending["learning_rate"],
                      round(pending["train_seconds"], 1), "",
                      experiment.peak_memory_mb(context["device"]))))
        experiment.save_checkpoint(model, context["run_dir"])
        return stage["epochs"]
    _, best = train.fit_stage(model, stage["epochs"], settings["early_stopping_patience"],
                              run_epoch, validate,
                              on_best=lambda: experiment.save_checkpoint(model, context["run_dir"]))
    return best


def choose_cutoff(model, context):
    """(cutoff, rule): Youden on the inner validation patients, else 0.5."""
    if context["final"] or context["settings"]["validation_patients"] != "inner":
        return FIXED_CUTOFF, "fixed 0.5"
    _, _, patients = validation_numbers(model, context)
    labels = [context["labels"][p] for p in patients["patient_id"]]
    cutoff = metric_tools.youden_cutoff(labels, patients["score"])
    if cutoff is None:
        return FIXED_CUTOFF, "fixed 0.5 (no validation cutoff beat chance)"
    return cutoff, "youden on validation patients"


def held_out_metrics(rows, cutoff):
    """AUROC and the thresholded metrics at the run's cutoff and at 0.5, when both classes exist."""
    labels = [row["label"] for row in rows]
    scores = [row["score"] for row in rows]
    if len(set(labels)) < 2:
        return {}
    return {"auroc": metric_tools.auroc(labels, scores),
            "at_cutoff": metric_tools.threshold_metrics(labels, scores, cutoff),
            "at_0.5": metric_tools.threshold_metrics(labels, scores, FIXED_CUTOFF)}


def write_predictions(model, fold, cutoff, context):
    """Score the held-out fold (CPTAC for the final fit); return the patient rows written."""
    labels, run_dir = context["labels"], context["run_dir"]
    patients = context["groups"]["external" if fold == "final" else "test"]
    scored, scores = score(model, patients, context, context["settings"])
    scored.to_csv(run_dir / "tile_predictions.csv.gz", index=False, float_format="%.6g")
    rows = []
    for item in scores.to_dict("records"):
        row = {"patient_id": item["patient_id"], "fold": fold, "label": labels[item["patient_id"]],
               "score": item["score"], "score_mean": item["score_mean"],
               "score_he_weighted": item["score_he_weighted"], "tiles": item["tiles"],
               "cutoff": cutoff}
        experiment.append_row(run_dir / "predictions.csv", PREDICTION_FIELDS,
                              [row[field] for field in PREDICTION_FIELDS])
        rows.append(row)
    return rows


def build_loader(dataset, settings, device):
    """(sampler, loader) for one epoch of balanced draws, whole batches only."""
    sampler = data.BalancedTileSampler(dataset.patients, dataset.labels,
                                       settings["tiles_per_class_per_epoch"], settings["seed"],
                                       settings["tile_sampling"])
    if 2 * settings["tiles_per_class_per_epoch"] < settings["tile_batch_size"]:
        raise RuntimeError("an epoch draws fewer tiles than one batch")
    workers = settings["num_workers"]
    batches = DataLoader(dataset, batch_size=settings["tile_batch_size"], sampler=sampler,
                         drop_last=True, num_workers=workers, persistent_workers=workers > 0,
                         pin_memory=str(device).startswith("cuda"),
                         multiprocessing_context=data.worker_context(workers))
    return sampler, batches


def run_fold(settings, record, fold, run_dir, device="cpu"):  # pylint: disable=too-many-locals
    """Train a tile model on fold `fold` (or the final fit) and write the run folder."""
    run_dir = Path(run_dir)
    started = time.perf_counter()
    torch.manual_seed(settings["seed"])
    tiles, groups, labels = experiment.split_for_run(settings, fold)
    precision = train.Precision(settings["mixed_precision"], device)
    run_dir.mkdir(parents=True, exist_ok=False)
    package = config.repo_path(settings["package_dir"])
    plain = data.TilePipeline(package, settings)
    normalizer, normalizer_record = experiment.build_normalizer(settings, fold, tiles,
                                                                plain.reader, run_dir)
    pipeline = data.TilePipeline(package, settings, normalizer, normalizer_record["failure_log"])
    dataset = data.TileDataset(tiles, groups["train"], labels, settings, pipeline)
    sampler, batches = build_loader(dataset, settings, device)
    model = models.build_model(settings, settings["backbone"]).to(device)
    context = {"settings": settings, "tiles": tiles, "groups": groups, "labels": labels,
               "pipeline": pipeline, "sampler": sampler, "loader": batches,
               "run_dir": run_dir, "device": device, "final": fold == "final",
               "precision": precision,
               "capped": {**settings,
                          "max_eval_tiles_per_patient": settings["validation_tiles_per_patient"]}}
    context["wandb"] = tracking.start(settings, run_dir.name, fold)
    try:
        best = [run_stage(model, stage, index, context)
                for index, stage in enumerate(settings["stages_real"])]
        checkpoint = {"file": experiment.CHECKPOINT_FILE,
                      "sha256": experiment.sha256_file(run_dir / experiment.CHECKPOINT_FILE)}
        cutoff, rule = choose_cutoff(model, context)
        rows = write_predictions(model, fold, cutoff, context)
        experiment.write_record(run_dir, settings, {
            "fold": fold, "config": record, "model_kind": "tile",
            "epochs" if fold == "final" else "best_epochs": best, "checkpoint": checkpoint,
            "patients": {role: len(p) for role, p in groups.items()},
            "training_tiles": len(dataset), "steps_per_epoch": len(batches),
            "normalizer": normalizer_record, **experiment.validation_facts(settings, fold),
            "cutoff": cutoff, "cutoff_rule": rule, "precision": precision.name,
            "held_out": held_out_metrics(rows, cutoff) if fold != "final" else {},
            "seconds": round(time.perf_counter() - started, 1)})
    finally:
        tracking.finish(context["wandb"], failed=sys.exc_info()[0] is not None)
    return run_dir
