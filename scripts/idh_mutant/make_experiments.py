"""Matched labels and fold files for the probe experiments with the IDH-mutant cohort.

    python scripts/idh_mutant/make_experiments.py

The probe needs a labels file and a fold map that list exactly the same patients, so each experiment
gets a pair, written to manifests/idh_mutant/:

  MGMT, IDH-wildtype + IDH-mutant (the 18 IDH-mutant patients with slides and an MGMT call):
    mgmt_labels.csv    patient_labels.csv + the 18 (MGMT from Ceccarelli et al. 2016)
    mgmt_cv_folds.csv  patient_folds.csv + the 18 over folds 0-4, methylated then unmethylated
    mgmt_he_folds.csv  he2024_split_folds.csv + the 18 by He et al.'s rule: single-slide
                       patients in fold 0, the others over folds 1-4
  IDH status, TCGA only (positive control; CPTAC is all IDH-wildtype, so it is left out):
    idh_labels.csv     the TCGA patients of patient_labels.csv as Wildtype + the 23 IDH-mutant
                       patients with slides as Mutant (column idh_status)
    idh_cv_folds.csv   the TCGA rows of patient_folds.csv + the 23 over folds 0-4 in turn

Inputs: manifests/idh_mutant/tcga_gbm_idh_mutant.csv (IDH and MGMT status, from cBioPortal's
copies of Ceccarelli et al. 2016 and Brennan et al. 2013) and
manifests/collection_manifest_idh_mutant.json (who has slides, and how many).
"""
import csv
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = REPO_ROOT / "manifests"
OUT = MANIFESTS / "idh_mutant"
STATUS = MANIFESTS / "idh_mutant" / "tcga_gbm_idh_mutant.csv"
SLIDES = MANIFESTS / "collection_manifest_idh_mutant.json"


def read(path):
    """Rows of a CSV file."""
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write(path, fields, rows):
    """Write rows (LF line endings)."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def in_turn(patients, folds, start=0):
    """{patient: fold}, sorted patients dealt over `folds` in turn from position `start`."""
    return {p: folds[(start + i) % len(folds)] for i, p in enumerate(sorted(patients))}


def experiments(base_labels, base_folds, he_folds, status, slide_counts):
    """{file name: (fields, rows)} for every experiment file."""
    # pylint: disable=too-many-locals
    with_slides = sorted(slide_counts)
    mgmt = {r["patient_id"]: r["mgmt_status"] for r in status
            if r["patient_id"] in slide_counts and r["mgmt_status"]}
    taken = {r["patient_id"] for r in base_labels}
    clash = sorted(taken & set(with_slides))
    if clash:
        raise ValueError(f"IDH-mutant patients already labelled: {clash}")
    folds = ["0", "1", "2", "3", "4"]
    methylated = [p for p in mgmt if mgmt[p] == "Methylated"]
    cv = in_turn(methylated, folds)
    cv.update(in_turn([p for p in mgmt if p not in cv], folds, start=len(methylated)))
    single = [p for p in mgmt if slide_counts[p] == 1]
    he_rule = {p: "0" for p in single}
    he_rule.update(in_turn([p for p in mgmt if p not in he_rule], folds[1:]))
    tcga_labels = [r for r in base_labels if r["source"] == "TCGA"]
    tcga_folds = [r for r in base_folds if r["source"] == "TCGA"]
    fold_fields = ["source", "patient_id", "fold"]
    return {
        "mgmt_labels.csv": (["source", "patient_id", "mgmt_status"], [
            *({k: r[k] for k in ("source", "patient_id", "mgmt_status")} for r in base_labels),
            *({"source": "TCGA", "patient_id": p, "mgmt_status": mgmt[p]} for p in sorted(mgmt))]),
        "mgmt_cv_folds.csv": (fold_fields, [*base_folds, *(
            {"source": "TCGA", "patient_id": p, "fold": cv[p]} for p in sorted(mgmt))]),
        "mgmt_he_folds.csv": (fold_fields, [*he_folds, *(
            {"source": "TCGA", "patient_id": p, "fold": he_rule[p]} for p in sorted(mgmt))]),
        "idh_labels.csv": (["source", "patient_id", "idh_status"], [
            *({"source": "TCGA", "patient_id": r["patient_id"], "idh_status": "Wildtype"}
              for r in tcga_labels),
            *({"source": "TCGA", "patient_id": p, "idh_status": "Mutant"} for p in with_slides)]),
        "idh_cv_folds.csv": (fold_fields, [*tcga_folds, *(
            {"source": "TCGA", "patient_id": p, "fold": f}
            for p, f in in_turn(with_slides, folds).items())]),
    }


def main():
    """Write the experiment files and print their sizes."""
    counts = {}
    for row in json.loads(SLIDES.read_text())["files"]:
        counts[row["patient_id"]] = counts.get(row["patient_id"], 0) + 1
    files = experiments(read(MANIFESTS / "patient_labels.csv"),
                        read(MANIFESTS / "patient_folds.csv"),
                        read(MANIFESTS / "he2024_split_folds.csv"), read(STATUS), counts)
    OUT.mkdir(exist_ok=True)
    for name, (fields, rows) in files.items():
        write(OUT / name, fields, rows)
        print(f"{name}: {len(rows)} patients")


if __name__ == "__main__":
    main()
