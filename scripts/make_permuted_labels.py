"""Shuffle the MGMT labels among the TCGA patients of each fold, for a null training run.

    python scripts/make_permuted_labels.py manifests OUT_DIR [SEED ...]

Writes OUT_DIR/labels_perm<SEED>.csv (default seeds 1 to 3). Each fold keeps its methylated and
unmethylated counts, so the folds are as balanced as the real ones; CPTAC rows are copied
unchanged because they are not in folds 0 to 4. Point a run at a file with
`--set labels_csv=OUT_DIR/labels_perm1.csv`: whatever AUROC it reaches is what the pipeline
produces with no signal to find.
"""
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path


def read_rows(path):
    """Every row of a CSV file as a dict."""
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def shuffled_status(rows, fold_of, seed):
    """The status column of `rows` with TCGA statuses shuffled inside each fold, using `seed`."""
    rng = random.Random(seed)
    by_fold = defaultdict(list)
    for index, row in enumerate(rows):
        if row["source"] == "TCGA":
            by_fold[fold_of[row["patient_id"]]].append(index)
    status = [row["mgmt_status"] for row in rows]
    for members in by_fold.values():
        moved = [rows[i]["mgmt_status"] for i in members]
        rng.shuffle(moved)
        for i, value in zip(members, moved):
            status[i] = value
    return status


def write_labels(path, rows, status):
    """Write the label file with the shuffled statuses."""
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source", "patient_id", "mgmt_status"])
        writer.writeheader()
        for row, value in zip(rows, status):
            writer.writerow({"source": row["source"], "patient_id": row["patient_id"],
                             "mgmt_status": value})


def main(argv):
    """Write one shuffled label file per seed; return the exit code."""
    if len(argv) < 3:
        print(__doc__)
        return 2
    manifests, out_dir = Path(argv[1]), Path(argv[2])
    seeds = [int(seed) for seed in argv[3:]] or [1, 2, 3]
    fold_of = {row["patient_id"]: row["fold"] for row in read_rows(manifests / "patient_folds.csv")}
    rows = read_rows(manifests / "patient_labels.csv")
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        write_labels(out_dir / f"labels_perm{seed}.csv", rows, shuffled_status(rows, fold_of, seed))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
