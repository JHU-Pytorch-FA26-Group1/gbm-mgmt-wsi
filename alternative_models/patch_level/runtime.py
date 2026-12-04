"""Patch-level BCE and minibatch checkpoints; no attention pooling in this trainer."""
import copy
import csv
import importlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from alternative_models.patch_level.protocol import (
    PatientScores, atomic_json, metrics, phase_signature, seed_for, sha, write_csv,
)
from alternative_models.whole_patient import finetune_parameters


def save_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    torch.save(value, temp)
    with temp.open("rb") as stream:
        os.fsync(stream.fileno())
    temp.replace(path)


def load_torch(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def random_state(device):
    return dict(cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if torch.device(device).type == "cuda" else None)


def restore_random(value, device):
    torch.set_rng_state(value["cpu"])
    if value["cuda"] is not None:
        torch.cuda.set_rng_state(value["cuda"], device)


class PatchModel(nn.Module):
    def __init__(self, backbone, length):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(length, 1)

    def forward(self, images):
        return self.head(self.backbone(images)).flatten()

    def stage(self, fine_tune):
        self.backbone.eval()
        self.backbone.requires_grad_(False)
        self.head.requires_grad_(True)
        if fine_tune:
            # Reuse the reviewed stage-selection rule without building an attention model.
            adapter = type("StageAdapter", (), {})()
            adapter.backbone, adapter.pool = self.backbone, self.head
            selected = finetune_parameters(adapter, self.backbone_name)
            for name in ("stages", "features"):
                if hasattr(self.backbone, name):
                    getattr(self.backbone, name)[-1].train()
            return selected
        return []


def build(backbone, seed, pretrained=True):
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    module = importlib.import_module("training.backbones." +
                                    ("convnext" if backbone == "convnext_v2_t" else "swin"))
    encoder, length = module.build({}, pretrained=pretrained)
    model = PatchModel(encoder, length)
    model.backbone_name = backbone
    return model


class PatchDataset(Dataset):
    def __init__(self, rows, package, normalization, labels, seed, epoch, training, log):
        self.rows = rows.reset_index(drop=True)
        self.package, self.normalization = str(package), normalization
        self.labels, self.seed, self.epoch = labels, seed, epoch
        self.training, self.log = training, str(log)
        self.pipeline = None

    def __len__(self):
        return len(self.rows)

    def __getstate__(self):
        return {**self.__dict__, "pipeline": None}

    def __getitem__(self, index):
        if self.pipeline is None:
            from alternative_models.engine import normalizer_from
            from training.data import TilePipeline
            settings = dict(jpeg_quality=None, crop_scale=None, color_jitter=None, seed=self.seed)
            self.pipeline = TilePipeline(self.package, settings,
                normalizer_from(self.normalization), self.log)
        row = self.rows.iloc[int(index)].to_dict()
        draw = np.random.default_rng(seed_for(self.seed, self.epoch, row["patch_id"])) if self.training else None
        image = self.pipeline.tile(row, draw)
        return image, float(self.labels[row["patient_id"]]), row["patient_id"], row["patch_id"]


class Batches:
    """Epoch permutation is regenerated exactly; resume starts at a saved batch."""
    def __init__(self, count, size, seed, start=0, shuffle=True):
        self.count, self.size, self.start = count, size, start
        self.order = np.random.default_rng(seed).permutation(count) if shuffle else np.arange(count)

    def __iter__(self):
        for offset in range(self.start*self.size, self.count, self.size):
            yield self.order[offset:offset+self.size].tolist()

    def __len__(self):
        return max(0, math.ceil(self.count/self.size)-self.start)


def batches(dataset, size, seed, workers, start=0, shuffle=False):
    from training.data import worker_context
    generator = torch.Generator().manual_seed(seed % (2**63))
    return DataLoader(dataset, batch_sampler=Batches(len(dataset), size, seed, start, shuffle),
        num_workers=workers, multiprocessing_context=worker_context(workers),
        generator=generator, pin_memory=False)


def evaluate(model, dataset, expected, config, out, patch_csv=None, reasons=None):
    scores = PatientScores()
    from alternative_models.he_deadline.budget import deadline_check
    model.eval()
    writer = stream = None
    if out is not None:
        Path(out).mkdir(parents=True, exist_ok=True)
    if patch_csv:
        Path(patch_csv).parent.mkdir(parents=True, exist_ok=True)
        stream = Path(str(patch_csv)+".partial").open("w", newline="")
        writer = csv.writer(stream)
        writer.writerow(["patch_id", "patient_id", "label", "probability"])
    try:
        with torch.no_grad():
            for images, labels, people, patch_ids in batches(
                    dataset, config["batch_size"], 0, config["workers"]):
                deadline_check(config)
                probability = model(images.to(config["device"])).sigmoid().cpu().tolist()
                for p, y, patient, tile in zip(probability, labels.tolist(), people, patch_ids):
                    scores.add(patient, int(y), p)
                    if writer:
                        writer.writerow([tile, patient, int(y), p])
        result = scores.rows(expected, reasons)
        report = metrics(result)
        if stream:
            stream.close()
            Path(str(patch_csv)+".partial").replace(patch_csv)
        if out is not None:
            fields = ["patient_id","label","tiles","score","mean_score","predicted_label","correct","reason"]
            write_csv(Path(out)/"patient_predictions.csv", result, fields)
            atomic_json(Path(out)/"patient_metrics.json", report)
            write_csv(Path(out)/"confusion_matrix.csv", [
                dict(true_class="Unmethylated", predicted_unmethylated=report["tn"],predicted_methylated=report["fp"]),
                dict(true_class="Methylated", predicted_unmethylated=report["fn"],predicted_methylated=report["tp"])],
                ["true_class","predicted_unmethylated","predicted_methylated"])
        return report, result
    finally:
        if stream and not stream.closed:
            stream.close()


def train_stage(model, dataset_factory, rows, labels, config, normalization,
                facts, phase, epochs, initial, out, fine_tune=False, validation=None):
    """Resume at committed minibatches; outer refit never uses validation loss."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    signature = phase_signature({**config, "phase_epochs":epochs, "initial_sha256":sha(initial)},
                                facts["evidence_sha256"], normalization, phase,
                                sorted(rows["patient_id"].unique()))
    progress = out/"progress.pt"
    completed = out/"complete.json"
    if completed.exists():
        record = json.loads(completed.read_text())
        if record["signature"] != signature:
            raise ValueError("Completed phase settings/input identity changed")
        if sha(record["best_path"]) != record["checkpoint_sha256"]:
            raise ValueError("Completed model checkpoint changed")
        return record
    model.load_state_dict(load_torch(initial)["model"])
    model.to(config["device"])
    torch.manual_seed(seed_for(config["seed"], phase, "training") % (2**63))
    encoder = model.stage(fine_tune)
    groups = [{"params": model.head.parameters(),
               "lr": config["head_lr"] if fine_tune else config["frozen_lr"]}]
    if encoder:
        groups.append({"params": encoder, "lr": config["encoder_lr"]})
    optimizer = torch.optim.Adam(groups)
    from alternative_models.he_deadline.budget import epoch_rows, deadline_check
    counts = epoch_rows(rows, labels, config, phase, 1)["patient_id"].map(labels).value_counts().to_dict()
    if set(counts) != {0, 1}:
        raise ValueError("Patch training needs both patient labels")
    # Each class contributes equally in the patch objective without dropping majority tiles.
    positive_weight = counts[0]/counts[1]
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight, device=config["device"]))
    state = dict(signature=signature, epoch=1, next_batch=0, steps=0, seen=0,
                 loss_sum=0., best=float("inf"), anchor=float("inf"), bad=0,
                 best_epoch=0, best_path=None, history=[])
    if progress.exists():
        saved = load_torch(progress)
        if saved["state"]["signature"] != signature:
            raise ValueError("Resume settings/inputs changed")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        state = saved["state"]
        restore_random(saved["rng"], config["device"])
        print(f"{phase}: resume epoch {state['epoch']}, batch {state['next_batch']}", flush=True)

    def checkpoint():
        save_torch(progress, dict(state=state, model=model.state_dict(),
            optimizer=optimizer.state_dict(), rng=random_state(config["device"])))

    first_epoch = epochs+1 if validation is not None and state["bad"] >= config["patience"] else state["epoch"]
    for epoch in range(first_epoch, epochs+1):
        model.train()
        model.stage(fine_tune)
        deadline_check(config)
        epoch_started = time.monotonic()
        selected = epoch_rows(rows, labels, config, phase, epoch)
        selection_path = out/f"epoch-{epoch:03d}-tiles.csv"
        selected[["patch_id","patient_id"]].to_csv(selection_path, index=False)
        dataset = dataset_factory(selected, epoch, True, out)
        order_seed = seed_for(config["seed"], phase, epoch, "order")
        start = state["next_batch"]
        loader = batches(dataset, config["batch_size"], order_seed,
                         config["workers"], start=start, shuffle=True)
        for ordinal, (images, targets, _, _) in enumerate(loader, start):
            try:
                deadline_check(config)
            except TimeoutError:
                checkpoint()
                raise
            optimizer.zero_grad(set_to_none=True)
            logits = model(images.to(config["device"]))
            loss = criterion(logits, targets.to(config["device"], dtype=torch.float32))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite patch loss")
            loss.backward()
            optimizer.step()
            state["steps"] += 1
            state["seen"] += len(targets)
            state["loss_sum"] += float(loss.detach())*len(targets)
            state["next_batch"] = ordinal+1
            if state["steps"] % config["checkpoint_steps"] == 0:
                checkpoint()
                print(f"{phase} epoch {epoch}: {state['seen']}/{len(selected)} patches; checkpointed", flush=True)
        training_seconds = time.monotonic()-epoch_started
        if state["seen"] != len(selected):
            raise ValueError("Epoch coverage mismatch: each declared training tile must appear once")
        history = dict(epoch=epoch, patch_loss=state["loss_sum"]/state["seen"],
                       patches=state["seen"], optimizer_steps=state["steps"],
                       patch_positive_weight=positive_weight)
        if config.get("real_per_class"):
            history.update(training_seconds=training_seconds, selected_tiles_sha256=sha(selection_path))
        evaluation_started = time.monotonic()
        stop = False
        if validation is not None:
            validation_rows, expected = validation
            report, _ = evaluate(model, dataset_factory(validation_rows, 0, False, out),
                                  expected, config, None)
            value = report["patient_log_loss"]
            history.update(patient_loss=value, auroc=report["auroc"], accuracy=report["accuracy"])
            if value < state["best"]:
                state["best"], state["best_epoch"] = value, epoch
                state["best_path"] = str((out/f"best-epoch-{epoch}.pt").resolve())
                save_torch(state["best_path"], dict(model=model.state_dict(), signature=signature))
            if value < state["anchor"]-config["min_delta"]:
                state["anchor"], state["bad"] = value, 0
            else:
                state["bad"] += 1
            stop = state["bad"] >= config["patience"]
        else:
            state["best_epoch"] = epoch
            state["best_path"] = str((out/"final.pt").resolve())
            save_torch(state["best_path"], dict(model=model.state_dict(), signature=signature))
        if config.get("real_per_class"):
            history.update(validation_seconds=time.monotonic()-evaluation_started)
        state["history"].append(history)
        write_csv(out/"epochs.csv", state["history"], list(history))
        print(f"{phase} epoch {epoch}: {json.dumps(history)}", flush=True)
        state.update(epoch=epoch+1, next_batch=0, seen=0, loss_sum=0.)
        checkpoint()
        if stop:
            break
    if state["best_path"] is None:
        raise ValueError("No trained checkpoint")
    record = dict(signature=signature, best_path=state["best_path"], best_epoch=state["best_epoch"],
                  best_loss=state["best"] if validation is not None else None,
                  epochs_completed=len(state["history"]), optimizer_steps=state["steps"],
                  stopped_for_plateau=bool(validation is not None and state["bad"] >= config["patience"]),
                  patch_positive_weight=positive_weight, checkpoint_sha256=sha(state["best_path"]))
    atomic_json(completed, record)
    return record


def fit_normalization(rows, package, seed, fold):
    import loader
    from tiatoolbox.tools.stainnorm import MacenkoNormalizer
    ordered = sorted(rows["patch_id"], key=lambda p: seed_for(seed, fold, "reference", p))
    row = rows.loc[rows["patch_id"] == ordered[0]].iloc[0].to_dict()
    with loader.TileReader(package) as reader:
        normalizer = MacenkoNormalizer()
        normalizer.fit(reader.read(row).copy())
    return dict(reference_patch_id=row["patch_id"], reference_patient=row["patient_id"],
                stain_matrix_target=np.asarray(normalizer.stain_matrix_target).tolist(),
                maxC_target=np.asarray(normalizer.maxC_target).tolist())
