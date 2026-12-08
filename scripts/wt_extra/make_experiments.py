"""Matched labels and fold files for experiments with the extra IDH-wildtype patients.

    python scripts/wt_extra/make_experiments.py

Every TCGA MGMT label here comes from one source, Ceccarelli et al. 2016 (manifests/wt_extra/
ceccarelli_gbm.csv: cBioPortal datahub study lgggbm_tcga_pub, GBM rows), instead of the team table
behind patient_labels.csv. All 151 TCGA patients of patient_labels.csv have a Ceccarelli MGMT call
(7 differ from the team table); TCGA-19-1787 has no Ceccarelli IDH call and stays in as
IDH-wildtype, as the team table has it. CPTAC labels and folds are unchanged. The probe needs a
labels file and a fold map that list exactly the same patients, so each experiment gets a pair, in
manifests/wt_extra/:

  main: 151 + the extra patients (TCGA, Ceccarelli), CPTAC unchanged
    mgmt_labels.csv          labels
    mgmt_cv_folds.csv        patient_folds.csv + the extra patients over folds 0-4, methylated then
                             unmethylated in turn (existing patients keep their folds)
    mgmt_he_folds.csv        he2024_split_folds.csv + the extra patients by He et al.'s rule
                             (single-slide in fold 0, the others over folds 1-4)
  with the 18 IDH-mutant patients (folds as in manifests/idh_mutant/):
    mgmt_labels_with_idh.csv, mgmt_cv_folds_with_idh.csv, mgmt_he_folds_with_idh.csv
  label-source check, the 151 only, one fold map for both label files:
    team_labels_151.csv      patient_labels.csv (the team table)
    ceccarelli_labels_151.csv  the same patients, Ceccarelli's calls
    cv_folds_151.csv         patient_folds.csv

Inputs: manifests/wt_extra/ceccarelli_gbm.csv, manifests/collection_manifest_wt_extra.json (who has
slides, and how many), and the IDH-mutant experiment files in manifests/idh_mutant/.

EXCLUDED patients have slides in the batch but get no label, decided before any result: they stay in
the package and are left out of every experiment file.
"""
import csv
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFESTS = REPO_ROOT / "manifests"
OUT = MANIFESTS / "wt_extra"
STATUS = OUT / "ceccarelli_gbm.csv"
SLIDES = MANIFESTS / "collection_manifest_wt_extra.json"
IDH = MANIFESTS / "idh_mutant"
CALLS = ("Methylated", "Unmethylated")
FOLDS = ["0", "1", "2", "3", "4"]
FOLD_FIELDS = ["source", "patient_id", "fold"]
EXCLUDED = {"TCGA-26-5133": "G-CIMP in Brennan et al. 2013 (an IDH-mutant-like methylation "
                            "pattern), although Ceccarelli et al. 2016 call it IDH-wildtype"}
LABEL_FIELDS = ["source", "patient_id", "mgmt_status"]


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


def relabel(base_labels, status):
    """The base labels with every TCGA MGMT label replaced by Ceccarelli's; CPTAC rows unchanged."""
    calls = {r["patient_id"]: r["mgmt_status"] for r in status if r["mgmt_status"] in CALLS}
    missing = sorted(r["patient_id"] for r in base_labels
                     if r["source"] == "TCGA" and r["patient_id"] not in calls)
    if missing:
        raise ValueError(f"no Ceccarelli MGMT call: {missing}")
    return [{**{k: r[k] for k in LABEL_FIELDS},
             **({"mgmt_status": calls[r["patient_id"]]} if r["source"] == "TCGA" else {})}
            for r in base_labels]


def added_patients(status, slide_counts, base_labels, excluded=None):
    """{patient: MGMT call} for the patients with slides, all IDH-wildtype in Ceccarelli, minus
    `excluded`."""
    wildtype = {r["patient_id"]: r["mgmt_status"] for r in status
                if r["idh_status"] == "WT" and r["mgmt_status"] in CALLS}
    unknown = sorted(set(slide_counts) - set(wildtype))
    if unknown:
        raise ValueError(f"not IDH-wildtype with an MGMT call in Ceccarelli: {unknown}")
    clash = sorted(set(slide_counts) & {r["patient_id"] for r in base_labels})
    if clash:
        raise ValueError(f"already labelled: {clash}")
    excluded = EXCLUDED if excluded is None else excluded
    return {p: wildtype[p] for p in sorted(slide_counts) if p not in excluded}


def experiments(base_labels, base_folds, he_folds, status, slide_counts, idh):
    """{file name: (fields, rows)} for every experiment file; `idh` holds the IDH-mutant files."""
    # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    labels = relabel(base_labels, status)
    added = added_patients(status, slide_counts, base_labels)
    methylated = [p for p in added if added[p] == "Methylated"]
    cv = in_turn(methylated, FOLDS)
    cv.update(in_turn([p for p in added if p not in cv], FOLDS, start=len(methylated)))
    he_rule = {p: "0" for p in added if slide_counts[p] == 1}
    he_rule.update(in_turn([p for p in added if p not in he_rule], FOLDS[1:]))
    new_labels = [{"source": "TCGA", "patient_id": p, "mgmt_status": added[p]} for p in added]
    main_labels = [*labels, *new_labels]
    main_cv = [*base_folds, *({"source": "TCGA", "patient_id": p, "fold": cv[p]} for p in added)]
    main_he = [*he_folds, *({"source": "TCGA", "patient_id": p, "fold": he_rule[p]} for p in added)]
    idh_ids = ({r["patient_id"] for r in idh["mgmt_labels.csv"]}
               - {r["patient_id"] for r in base_labels})

    def idh_rows(name):
        return [r for r in idh[name] if r["patient_id"] in idh_ids]

    tcga = {r["patient_id"] for r in base_labels if r["source"] == "TCGA"}
    return {
        "mgmt_labels.csv": (LABEL_FIELDS, main_labels),
        "mgmt_cv_folds.csv": (FOLD_FIELDS, main_cv),
        "mgmt_he_folds.csv": (FOLD_FIELDS, main_he),
        "mgmt_labels_with_idh.csv": (LABEL_FIELDS, [*main_labels, *idh_rows("mgmt_labels.csv")]),
        "mgmt_cv_folds_with_idh.csv": (FOLD_FIELDS, [*main_cv, *idh_rows("mgmt_cv_folds.csv")]),
        "mgmt_he_folds_with_idh.csv": (FOLD_FIELDS, [*main_he, *idh_rows("mgmt_he_folds.csv")]),
        "team_labels_151.csv": (LABEL_FIELDS, [{k: r[k] for k in LABEL_FIELDS} for r in base_labels
                                               if r["source"] == "TCGA"]),
        "ceccarelli_labels_151.csv": (LABEL_FIELDS, [r for r in labels if r["source"] == "TCGA"]),
        "cv_folds_151.csv": (FOLD_FIELDS, [r for r in base_folds if r["patient_id"] in tcga]),
    }


def main():
    """Write the experiment files and print their sizes."""
    for patient, reason in EXCLUDED.items():
        print(f"excluded {patient}: {reason}")
    counts = {}
    for row in json.loads(SLIDES.read_text())["files"]:
        counts[row["patient_id"]] = counts.get(row["patient_id"], 0) + 1
    idh = {name: read(IDH / name) for name in ("mgmt_labels.csv", "mgmt_cv_folds.csv",
                                               "mgmt_he_folds.csv")}
    files = experiments(read(MANIFESTS / "patient_labels.csv"),
                        read(MANIFESTS / "patient_folds.csv"),
                        read(MANIFESTS / "he2024_split_folds.csv"), read(STATUS), counts, idh)
    OUT.mkdir(exist_ok=True)
    for name, (fields, rows) in files.items():
        write(OUT / name, fields, rows)
        tcga = [r for r in rows if r["source"] == "TCGA"]
        methylated = sum(r.get("mgmt_status") == "Methylated" for r in tcga)
        extra = f", {methylated} methylated" if "mgmt_status" in fields else ""
        print(f"{name}: {len(rows)} patients ({len(tcga)} TCGA{extra})")


if __name__ == "__main__":
    main()
