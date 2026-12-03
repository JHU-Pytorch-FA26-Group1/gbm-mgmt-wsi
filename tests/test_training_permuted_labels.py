"""Regression tests for the label shuffle behind the null runs."""
import csv
import importlib.util
from collections import Counter
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "make_permuted_labels.py"
SPEC = importlib.util.spec_from_file_location("make_permuted_labels", SCRIPT)
shuffle = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(shuffle)

# Different class counts in each fold, so a shuffle that mixes folds changes a count.
FOLD_COUNTS = {"0": (4, 8), "1": (6, 6), "2": (3, 9)}
ROWS = [{"source": "TCGA", "patient_id": f"T{fold}-{i}",
         "mgmt_status": "Methylated" if i < methylated else "Unmethylated"}
        for fold, (methylated, unmethylated) in FOLD_COUNTS.items()
        for i in range(methylated + unmethylated)]
ROWS += [{"source": "CPTAC", "patient_id": f"C{i}",
          "mgmt_status": "Methylated" if i % 2 else "Unmethylated"} for i in range(4)]
FOLD_OF = {row["patient_id"]: row["patient_id"][1] for row in ROWS if row["source"] == "TCGA"}


def class_counts_by_fold(status):
    """(fold, status) counts over the TCGA rows."""
    return Counter((FOLD_OF[row["patient_id"]], value) for row, value in zip(ROWS, status)
                   if row["source"] == "TCGA")


def test_every_fold_keeps_its_class_counts_and_the_labels_do_move():
    """Folds stay as balanced as the real ones, and a shuffle that changes nothing is no null."""
    original = [row["mgmt_status"] for row in ROWS]
    moved = False
    for seed in range(1, 6):
        status = shuffle.shuffled_status(ROWS, FOLD_OF, seed)
        assert class_counts_by_fold(status) == class_counts_by_fold(original)
        moved = moved or status != original
    assert moved


def test_cptac_statuses_are_never_shuffled():
    """CPTAC is outside the five folds, so its labels must stay the real ones."""
    status = shuffle.shuffled_status(ROWS, FOLD_OF, 1)
    for row, value in zip(ROWS, status):
        if row["source"] == "CPTAC":
            assert value == row["mgmt_status"]


def test_a_seed_reproduces_its_shuffle_and_another_seed_gives_a_different_one():
    """A reported null can be regenerated from its seed, and seeds give separate nulls."""
    first = shuffle.shuffled_status(ROWS, FOLD_OF, 1)
    assert shuffle.shuffled_status(ROWS, FOLD_OF, 1) == first
    assert shuffle.shuffled_status(ROWS, FOLD_OF, 2) != first


def test_the_written_file_keeps_every_patient_in_its_original_order(tmp_path):
    """A misaligned write would attach shuffled labels to the wrong patients."""
    manifests = tmp_path / "manifests"
    manifests.mkdir()
    with open(manifests / "patient_labels.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source", "patient_id", "mgmt_status"])
        writer.writeheader()
        writer.writerows(ROWS)
    with open(manifests / "patient_folds.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source", "patient_id", "fold"])
        writer.writerows(("TCGA", patient, FOLD_OF[patient]) for patient in FOLD_OF)
    assert shuffle.main(["x", str(manifests), str(tmp_path / "out"), "7"]) == 0
    with open(tmp_path / "out" / "labels_perm7.csv", encoding="utf-8", newline="") as handle:
        written = list(csv.DictReader(handle))
    assert [(r["source"], r["patient_id"]) for r in written] == [
        (r["source"], r["patient_id"]) for r in ROWS]
    assert [r["mgmt_status"] for r in written] == shuffle.shuffled_status(ROWS, FOLD_OF, 7)
