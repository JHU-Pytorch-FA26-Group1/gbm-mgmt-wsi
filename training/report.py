"""Launch runs from a notebook and read their files back: curves and a one-line summary per run."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

from common import REPO_ROOT
from training import metrics as metric_tools


def launch(backbone, fold, overrides=(), device="cpu", name=None):
    """Run `python -m training.run train` and return the run folder it printed."""
    command = [sys.executable, "-m", "training.run", "train", "--backbone", backbone,
               "--fold", str(fold), "--device", device]
    if name:
        command += ["--name", name]
    for override in overrides:
        command += ["--set", override]
    done = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"train exited {done.returncode}: {done.stderr.strip()}")
    return Path(done.stdout.strip().splitlines()[-1])


def load_run(run_dir):
    """{"metrics": DataFrame, "predictions": DataFrame, "record": dict} for a finished run."""
    run_dir = Path(run_dir)
    return {"metrics": pd.read_csv(run_dir / "metrics.csv"),
            "predictions": pd.read_csv(run_dir / "predictions.csv"),
            "record": json.loads((run_dir / "run_record.json").read_text(encoding="utf-8"))}


def auroc(predictions):
    """Area under the ROC curve of `score` for `label`, or NaN when only one class is present."""
    if predictions["label"].nunique() < 2:
        return float("nan")
    return roc_auc_score(predictions["label"], predictions["score"])


def out_of_fold(run_dirs, tiles):
    """Every TCGA patient's score from the run that held them out, as one table.

    `run_dirs` is {fold 0 to 4: run folder}; `tiles` is the modeling table with the runs' folds
    (experiment.read_tiles(settings)), which fixes the patients each fold must hold. Stops on a
    missing fold, a run that is not valid for results, runs made with different fold files, or
    patients that differ from the table.
    """
    if sorted(run_dirs) != list(range(5)):
        raise ValueError(f"need one run for each of folds 0 to 4, got {sorted(run_dirs)}")
    parts, fold_files = [], set()
    for fold, run_dir in sorted(run_dirs.items()):
        record = json.loads((Path(run_dir) / "run_record.json").read_text(encoding="utf-8"))
        fold_files.add(record.get("folds_csv_sha256"))
        if len(fold_files) > 1:
            raise ValueError(f"fold {fold} run used another fold file: {run_dir}")
        predictions = pd.read_csv(Path(run_dir) / "predictions.csv")
        if not record["valid_for_results"]:
            raise ValueError(f"fold {fold} run is not valid for results: {run_dir}")
        if set(predictions["fold"]) != {fold}:
            raise ValueError(f"fold {fold} run holds predictions for folds "
                             f"{sorted(set(predictions['fold']))}")
        expected = set(tiles.loc[tiles["fold"] == str(fold), "patient_id"])
        if len(predictions) != len(expected) or set(predictions["patient_id"]) != expected:
            raise ValueError(f"fold {fold} run does not hold exactly the fold's patients: "
                             f"{run_dir}")
        parts.append(predictions)
    return pd.concat(parts, ignore_index=True)


def out_of_fold_summary(pooled, threshold=None):
    """Pooled and per-fold AUROC; with `threshold`, also the thresholded metrics on the pool."""
    summary = {"patients": len(pooled), "auroc": auroc(pooled),
               "fold_auroc": {int(fold): auroc(part) for fold, part in pooled.groupby("fold")}}
    if threshold is not None:
        summary.update(metric_tools.threshold_metrics(pooled["label"], pooled["score"], threshold))
    return summary


def cutoff_metrics(pooled):
    """Thresholded metrics on pooled predictions, each patient at its own run's `cutoff`."""
    return metric_tools.threshold_metrics(pooled["label"], pooled["score"],
                                          pooled["cutoff"].to_numpy())


def best_row(metrics, record):
    """The metrics row of the epoch the run kept: the last stage's best epoch in the record; for an
    older record, the lowest validation loss; with no validation, the last row."""
    kept = record.get("best_epochs")
    if kept:
        match = metrics[(metrics["stage"] == len(kept)) & (metrics["epoch"] == kept[-1])]
        if len(match) == 1:
            return match.iloc[0]
    losses = pd.to_numeric(metrics["validation_loss"], errors="coerce")
    return metrics.loc[losses.idxmin()] if losses.notna().any() else metrics.iloc[-1]


def summarize(runs):
    """One row per run ({name: run folder}): best validation loss and epoch, AUROC, time, memory."""
    rows = []
    for name, run_dir in runs.items():
        run = load_run(run_dir)
        metrics = run["metrics"]
        best = best_row(metrics, run["record"])
        rows.append({"run": name, "valid_for_results": run["record"]["valid_for_results"],
                     "best_validation_loss": best["validation_loss"], "best_epoch": best["epoch"],
                     "epochs_run": len(metrics), "validation_patients": len(run["predictions"]),
                     "auroc": auroc(run["predictions"]),
                     "seconds_per_epoch": (pd.to_numeric(metrics["train_seconds"])
                                           + pd.to_numeric(metrics["validation_seconds"],
                                                           errors="coerce").fillna(0)).mean(),
                     "peak_memory_mb": pd.to_numeric(metrics["peak_memory_mb"],
                                                     errors="coerce").max()})
    return pd.DataFrame(rows)


def plot_curves(runs):
    """Training and validation loss per epoch for each run; returns the matplotlib figure."""
    from matplotlib import pyplot  # pylint: disable=import-outside-toplevel
    figure, axes = pyplot.subplots(1, 2, figsize=(10, 3.5), sharex=True)
    for name, run_dir in runs.items():
        metrics = load_run(run_dir)["metrics"]
        axes[0].plot(metrics["train_loss"].to_numpy(), label=name)
        axes[1].plot(metrics["validation_loss"].to_numpy(), label=name)
    axes[0].set_title("training loss")
    axes[1].set_title("validation loss")
    for axis in axes:
        axis.set_xlabel("epoch (stages in order)")
    axes[1].legend()
    figure.tight_layout()
    return figure
