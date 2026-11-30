"""Training: an epoch of weighted bag loss with patient-level steps, an epoch of tile loss with
per-batch steps, the optimizers and schedules they use, and a stage with early stop."""
import contextlib
import copy
import math

import torch


def make_loss(methylated_weight):
    """Binary cross-entropy on logits; methylated patients count `methylated_weight` times."""
    weight = None if methylated_weight is None else torch.tensor(methylated_weight)
    return torch.nn.BCEWithLogitsLoss(pos_weight=weight)


def train_epoch(model, batches, optimizer, loss_fn, patients_per_update):
    """Train on `batches` of (bags, labels); step every `patients_per_update` patients.

    Each patient's loss is divided by `patients_per_update`, so an update averages its patients.
    A final partial group still steps, with its gradients rescaled to an average over the patients
    it has. Returns the mean loss per patient.
    """
    model.train()
    device = next(model.parameters()).device
    total, seen, pending = 0.0, 0, 0
    optimizer.zero_grad()
    for bags, labels in batches:
        logits, _ = model(bags.to(device))
        loss = loss_fn(logits, labels.to(device))
        (loss * len(labels) / patients_per_update).backward()
        total += loss.item() * len(labels)
        seen += len(labels)
        pending += len(labels)
        if pending >= patients_per_update:
            optimizer.step()
            optimizer.zero_grad()
            pending = 0
    if pending:
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad *= patients_per_update / pending
        optimizer.step()
        optimizer.zero_grad()
    return total / seen


def validation_loss(rows, labels, loss_fn):
    """Mean loss per patient over `evaluate.predict` rows, given {patient_id: label}."""
    logits = torch.tensor([logit for _, logit, _ in rows])
    targets = torch.tensor([float(labels[patient]) for patient, _, _ in rows])
    return loss_fn(logits, targets).item()


def fit_stage(model, epochs, patience, run_epoch, validate,  # pylint: disable=too-many-arguments
              *, on_best=None):
    """Run up to `epochs` epochs; stop after `patience` epochs without a better validation loss.

    `run_epoch(epoch)` trains and returns the training loss, `validate()` returns the validation
    loss. The model is left at its best epoch. Returns [(epoch, train_loss, validation_loss)] and
    the best epoch (1-based). Raises if no epoch gave a validation loss to select. `on_best()`, if
    given, runs each time an epoch sets a new best, so the best weights can be saved as training
    goes.
    """
    history, best_loss, best_epoch, best_state = [], math.inf, 0, None
    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(epoch)
        loss = validate()
        history.append((epoch, train_loss, loss))
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            best_state = copy.deepcopy(model.state_dict())
            if on_best is not None:
                on_best()
        elif patience is not None and epoch - best_epoch >= patience:
            break
    if best_state is None:
        raise RuntimeError("no epoch gave a finite validation loss to select")
    model.load_state_dict(best_state)
    return history, best_epoch


def fit_fixed(epochs, run_epoch, on_epoch):
    """Run exactly `epochs` epochs with no validation; `on_epoch(epoch, loss)` follows each."""
    for epoch in range(1, epochs + 1):
        on_epoch(epoch, run_epoch(epoch))


WARMUP_START_FACTOR = 1e-3   # mmpretrain swinv2 schedule: LinearLR start_factor


def make_optimizer(settings, model, learning_rate):
    """Adam on every parameter, or AdamW with no weight decay on 1-D parameters (norms, biases,
    Swin's logit scales), as mmpretrain's Swin schedule sets it."""
    if settings["optimizer"] == "adam":
        return torch.optim.Adam(model.parameters(), lr=learning_rate)
    decay, flat = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            (flat if parameter.ndim <= 1 else decay).append(parameter)
    return torch.optim.AdamW([{"params": decay, "weight_decay": settings["weight_decay"]},
                              {"params": flat, "weight_decay": 0.0}],
                             lr=learning_rate, betas=(0.9, 0.999), eps=1e-8)


def warmup_cosine(optimizer, total_steps, warmup_steps, min_ratio):
    """Per-step schedule: linear from 1e-3 of the rate to the rate over `warmup_steps`, then cosine
    down to `min_ratio` of it at `total_steps`."""
    def factor(step):
        if step < warmup_steps:
            return WARMUP_START_FACTOR + (1 - WARMUP_START_FACTOR) * step / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


class Precision:
    """Mixed precision on CUDA: bfloat16 where the GPU has it natively, else float16 with a
    gradient scaler. Off, it changes nothing."""

    def __init__(self, enabled, device):
        self.dtype = None
        if enabled:
            if not str(device).startswith("cuda"):
                raise RuntimeError("mixed_precision needs a CUDA device")
            native = torch.cuda.is_bf16_supported(including_emulation=False)
            self.dtype = torch.bfloat16 if native else torch.float16
        self.scaler = (torch.amp.GradScaler("cuda") if self.dtype == torch.float16 else None)

    @property
    def name(self):
        """"float32", "bfloat16" or "float16"."""
        return "float32" if self.dtype is None else str(self.dtype).replace("torch.", "")

    def autocast(self):
        """A context that runs the forward pass in the chosen precision."""
        if self.dtype is None:
            return contextlib.nullcontext()
        return torch.autocast("cuda", dtype=self.dtype)


def train_tile_epoch(model, batches, optimizer, loss_fn, *,  # pylint: disable=too-many-arguments
                     scheduler=None, precision=None, label_smoothing=0.0):
    """Train on `batches` of (tiles, labels), one step per batch; the scheduler steps per batch.

    Label smoothing moves each target `label_smoothing / 2` toward 0.5. Returns the mean loss per
    tile.
    """
    precision = precision or Precision(False, "cpu")
    model.train()
    device = next(model.parameters()).device
    total, seen = torch.zeros((), device=device), 0
    for images, labels in batches:
        images = images.to(device, non_blocking=True)
        targets = labels.to(device, non_blocking=True) * (1 - label_smoothing) + label_smoothing / 2
        optimizer.zero_grad(set_to_none=True)
        with precision.autocast():
            logits = model(images)
        loss = loss_fn(logits.float(), targets)
        if precision.scaler is not None:
            precision.scaler.scale(loss).backward()
            precision.scaler.step(optimizer)
            precision.scaler.update()
        else:
            loss.backward()
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total += loss.detach() * len(labels)
        seen += len(labels)
    if not seen:
        raise RuntimeError("the epoch had no batches")
    return total.item() / seen
