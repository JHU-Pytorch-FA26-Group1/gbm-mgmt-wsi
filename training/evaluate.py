"""Score patients. Bag model: encode each patient's whole pool in chunks, pool it once, one
prediction each. Tile model: score every tile, then combine a patient's tiles into one score."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from training import data


def predict(model, tiles, patients, settings, pipeline, *, device="cpu",  # pylint: disable=too-many-arguments
            batch_size=64, num_workers=0):
    """[(patient_id, logit, probability)] in the order of `patients`; leaves the model in eval.

    With `num_workers` above 0, workers read and normalize the chunks; the scores do not change.
    """
    if len(set(patients)) != len(patients):
        raise ValueError("a patient is listed twice; its tiles would be pooled together")
    model = model.to(device).eval()
    chunks = DataLoader(data.EvalChunks(tiles, patients, settings, pipeline, batch_size),
                        batch_size=None, num_workers=num_workers,
                        multiprocessing_context=data.worker_context(num_workers))
    embeddings = {patient: [] for patient in patients}
    with torch.no_grad():
        for patient, chunk in chunks:
            embeddings[patient].append(model.encode(chunk.to(device)).cpu())
        rows = []
        for patient in patients:
            if not embeddings[patient]:
                raise RuntimeError(f"patient {patient} has no tiles to score")
            logit, _ = model.pool(torch.cat(embeddings[patient])[None].to(device))
            rows.append((patient, logit.item(), torch.sigmoid(logit).item()))
    return rows


AGGREGATIONS = ("he_weighted", "mean")


def predict_tiles(model, tiles, patients, settings, pipeline, *,  # pylint: disable=too-many-arguments,too-many-locals
                  device="cpu", batch_size=64, num_workers=0, autocast=None):
    """One row per scored tile (patient_id, slide_id, patch_id, logit, probability), patients in
    order; leaves the model in eval. `autocast` is a context manager factory for mixed precision."""
    if len(set(patients)) != len(patients):
        raise ValueError("a patient is listed twice")
    model = model.to(device).eval()
    dataset = data.EvalChunks(tiles, patients, settings, pipeline, batch_size)
    chunks = DataLoader(dataset, batch_size=None, num_workers=num_workers,
                        multiprocessing_context=data.worker_context(num_workers))
    parts = []
    with torch.no_grad():
        for index, (patient, chunk) in enumerate(chunks):
            if autocast is None:
                logits = model(chunk.to(device))
            else:
                with autocast():
                    logits = model(chunk.to(device))
            logits = logits.float().cpu().numpy()
            rows = dataset.chunks[index][1]
            if rows["patient_id"].iloc[0] != patient:
                raise RuntimeError(f"chunk {index} came back out of order")
            parts.append(pd.DataFrame({
                "patient_id": patient, "slide_id": rows["slide_id"].to_numpy(),
                "patch_id": rows["patch_id"].to_numpy(), "logit": logits,
                "probability": 1 / (1 + np.exp(-logits))}))
    scored = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["patient_id", "slide_id", "patch_id", "logit", "probability"])
    missing = sorted(set(patients) - set(scored["patient_id"]))
    if missing:
        raise RuntimeError(f"patients with no tiles to score: {missing[:3]}")
    return scored


def he_weighted(probabilities):
    """He et al. 2024: tile probabilities averaged with weights |p - 0.5| / sum |p - 0.5|.

    All tiles at exactly 0.5 carry no weight, so the plain mean (0.5) is returned.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    weights = np.abs(probabilities - 0.5)
    if weights.sum() == 0:
        return float(probabilities.mean())
    return float((weights * probabilities).sum() / weights.sum())


def patient_scores(scored, method):
    """One row per patient (patient_id, score, score_mean, score_he_weighted, tiles), in order of
    first appearance; `score` is the `method` column."""
    if method not in AGGREGATIONS:
        raise ValueError(f"aggregation must be one of {AGGREGATIONS}: {method!r}")
    rows = []
    for patient, part in scored.groupby("patient_id", sort=False):
        probabilities = part["probability"].to_numpy()
        values = {"mean": float(probabilities.mean()), "he_weighted": he_weighted(probabilities)}
        rows.append({"patient_id": patient, "score": values[method],
                     "score_mean": values["mean"], "score_he_weighted": values["he_weighted"],
                     "tiles": len(part)})
    return pd.DataFrame(rows)
