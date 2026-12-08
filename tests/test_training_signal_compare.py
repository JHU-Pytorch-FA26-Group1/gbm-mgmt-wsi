"""Tests for training/signal_compare.py: tumour tiles against all tissue, and TCGA -> CPTAC."""
# pylint: disable=duplicate-code
import json

import numpy as np
import pandas as pd
import pytest

from training import run, signal_compare
from training.probe import sha256_file

WIDTH = 16


def make(folder, *, signal=0.0, tcga=100, cptac=60, seed=0):
    """Embeddings for `tcga` TCGA patients over 5 hospitals and `cptac` CPTAC patients, 6 tiles
    each: tiles 0-2 are "tumour" and carry `signal` on features 0-2, tiles 3-5 carry none.
    Returns (labels, fold file, tumour tile list); the first patient has no listed tile."""
    # pylint: disable=too-many-locals
    rng = np.random.default_rng(seed)
    rows, vectors, labels, folds, tumour = [], [], {}, [], []
    patients = [("TCGA", f"TCGA-{10 + n % 5:02d}-{n:04d}", str(n % 5)) for n in range(tcga)]
    patients += [("CPTAC", f"C3L-{n:05d}", "external") for n in range(cptac)]
    for source, patient, fold in patients:
        label = int(rng.random() < 0.45)
        labels[patient] = label
        folds.append(f"{source},{patient},{fold}")
        centre = rng.normal(size=WIDTH)
        for tile in range(6):
            vector = centre + 0.5 * rng.normal(size=WIDTH)
            if tile < 3:
                vector[:3] += signal * label
                tumour.append(f"{patient}-{tile}")
            vectors.append(vector)
            rows.append({"source": source, "patient_id": patient, "slide_id": f"{patient}-s",
                         "patch_id": f"{patient}-{tile}"})
    folder.mkdir(parents=True)
    np.save(folder / "embeddings.npy", np.array(vectors, dtype=np.float16))
    pd.DataFrame(rows).to_csv(folder / "tiles.csv", index=False)
    (folder / "record.json").write_text(json.dumps({
        "embeddings_sha256": sha256_file(folder / "embeddings.npy"),
        "tiles_csv_sha256": sha256_file(folder / "tiles.csv")}))
    folds_csv = folder.parent / "folds.csv"
    folds_csv.write_text("source,patient_id,fold\n" + "\n".join(folds) + "\n")
    tile_list = folder.parent / "tumour.txt"
    tile_list.write_text("\n".join(tumour[3:]) + "\n")
    return labels, folds_csv, tile_list


def test_tumour_tiles_beat_all_tissue_when_only_they_carry_signal(tmp_path, capsys):
    """Signal in tumour tiles only: the listed arm scores higher, the paired difference interval is
    above 0, and the patient with no listed tile is left out of both arms."""
    labels, folds_csv, tile_list = make(tmp_path / "emb", signal=0.8)
    summary = signal_compare.run_paired(tmp_path / "emb", tmp_path / "o", folds_csv=folds_csv,
                                        labels=labels, tile_lists=[tile_list], resamples=300)
    assert summary["patients"] == 99 and summary["patients_without_listed_tiles"] == 1
    assert summary["tile_list"]["auroc"] > summary["all_tissue"]["auroc"] > 0.6
    assert summary["auroc_difference"]["interval"][0] > 0
    predictions = pd.read_csv(tmp_path / "o" / "paired_predictions.csv")
    assert len(predictions) == 99
    assert run.print_paired(summary) == 0
    assert "tile list minus all tissue" in capsys.readouterr().out


def test_paired_needs_a_tile_list(tmp_path):
    """Without --tile-list there is nothing to compare."""
    labels, folds_csv, _ = make(tmp_path / "emb")
    with pytest.raises(ValueError, match="tile-list"):
        signal_compare.run_paired(tmp_path / "emb", tmp_path / "o", folds_csv=folds_csv,
                                  labels=labels, tile_lists=None)


def test_stouffer_combines_like_the_formula():
    """Equal weights: z = (z1 + z2) / sqrt 2; two p of 0.5 stay 0.5."""
    from scipy.stats import norm  # pylint: disable=import-outside-toplevel
    result = signal_compare.stouffer([0.05, 0.10], [1, 1])
    expected = (norm.isf(0.05) + norm.isf(0.10)) / np.sqrt(2)
    assert result["combined_z"] == pytest.approx(expected, abs=1e-4)
    assert result["p"] == pytest.approx(norm.sf(expected))
    assert signal_compare.stouffer([0.5, 0.5], [3, 1])["p"] == pytest.approx(0.5)


def test_external_finds_signal_that_transfers_and_not_noise(tmp_path, monkeypatch, capsys):
    """Shared signal: TCGA -> CPTAC AUROC high with small p and a small combined p; noise: none.
    The command runs end to end."""
    labels, folds_csv, _ = make(tmp_path / "emb", signal=2.0)
    found = signal_compare.run_external(tmp_path / "emb", tmp_path / "o", folds_csv=folds_csv,
                                        labels=labels, permutations_count=500,
                                        classifier_permutations=100)
    assert found["tcga_to_cptac"]["auroc"] > 0.7 and found["tcga_to_cptac"]["p"] < 0.01
    assert found["stouffer"]["p"] < 0.01
    labels, folds_csv, _ = make(tmp_path / "noise", seed=3)
    monkeypatch.setattr("training.probe.labels_from_config", lambda *_, **__: (labels, folds_csv))
    code = run.main(["signal", "--part", "external", "--embeddings", str(tmp_path / "noise"),
                     "--out", str(tmp_path / "o2"), "--permutations", "500",
                     "--classifier-permutations", "100"])
    assert code == 0 and "Stouffer" in capsys.readouterr().out
    quiet = json.loads((tmp_path / "o2" / "external.json").read_text())
    assert quiet["stouffer"]["p"] > 0.05
