"""Build the extra IDH-wildtype TCGA-GBM slide manifest and fold file from the GDC slide list.

    python scripts/wt_extra/make_manifest.py \
        --slides ~/Coding/WSI/wt_extra/TCGA_wt_extra_slide_list.csv

The extra patients are the TCGA-GBM patients that Ceccarelli et al. 2016 call IDH-wildtype with an
MGMT call and that have a diagnostic slide in GDC, but that are not in our cohort
(patient_labels.csv): 43 patients, found with slide_check/count_gdc_cohort.py. The slide list
(patient_id, file_id, file_name, file_size, md5sum) comes from the GDC files endpoint
(find_slides.py). Writes, in manifests/:
  collection_manifest_wt_extra.json  one record per slide, in the frozen manifest's format (GDC
                                     URL, size, MD5), so data_prep can download and verify them
  wt_extra_folds.csv                 every row of patient_folds.csv, then the extra patients by He
                                     et al.'s rule: single-slide patients in fold 0, the others
                                     spread over folds 1 to 4 in patient order
The fold file only satisfies qc.py and export.py (patients and QC calibration patients must be in a
fold map); experiments read their own fold files (make_experiments.py). The output is byte-for-byte
reproducible from the slide list; run.py pins the manifest's SHA-256.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = REPO_ROOT / "manifests" / "collection_manifest_wt_extra.json"
FOLDS = REPO_ROOT / "manifests" / "wt_extra_folds.csv"
BASE_FOLDS = REPO_ROOT / "manifests" / "patient_folds.csv"


def read_slides(path):
    """Rows of the GDC slide list, checked: .svs diagnostic slides, unique IDs, sizes and MD5s."""
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or len({r["file_id"] for r in rows}) != len(rows):
        raise ValueError(f"empty slide list or duplicate file IDs: {path}")
    for row in rows:
        if (not row["file_name"].lower().endswith(".svs") or "-DX" not in row["file_name"].upper()
                or not row["patient_id"].startswith("TCGA-") or int(row["file_size"]) <= 0
                or len(row["md5sum"]) != 32):
            raise ValueError(f"bad slide row: {row}")
    return rows


def manifest_for(rows, slides_sha256):
    """The manifest dict: the frozen manifest's record fields, sorted by patient and file name."""
    files = [{"source": "TCGA", "patient_id": r["patient_id"], "slide_id": r["file_id"],
              "file_name": r["file_name"], "url": f"https://api.gdc.cancer.gov/data/{r['file_id']}",
              "size_bytes": int(r["file_size"]), "md5": r["md5sum"], "etag": "",
              "last_modified": "", "accept_ranges": "",
              "metadata_url": f"https://api.gdc.cancer.gov/files/{r['file_id']}"}
             for r in sorted(rows, key=lambda r: (r["patient_id"], r["file_name"]))]
    return {"schema_version": 1,
            "cohort": "TCGA-GBM IDH-wildtype not in patient_labels.csv (Ceccarelli et al. 2016)",
            "input_sha256": {"TCGA_wt_extra_slide_list.csv": slides_sha256}, "files": files}


def fold_rows(rows, base_rows):
    """The base fold map's rows, then each extra patient: fold 0 if single-slide, else 1-4."""
    counts = {}
    for row in rows:
        counts[row["patient_id"]] = counts.get(row["patient_id"], 0) + 1
    taken = {(r["source"], r["patient_id"]) for r in base_rows}
    clash = sorted(p for p in counts if ("TCGA", p) in taken)
    if clash:
        raise ValueError(f"already in the fold map: {clash}")
    multi = [p for p in sorted(counts) if counts[p] > 1]
    added = [{"source": "TCGA", "patient_id": p,
              "fold": "0" if counts[p] == 1 else str(1 + multi.index(p) % 4)}
             for p in sorted(counts)]
    return [*base_rows, *added]


def main(argv=None):
    """Write the manifest and the fold file; print the manifest's SHA-256."""
    parser = argparse.ArgumentParser(
        description="Extra IDH-wildtype manifest and fold file from a GDC slide list.")
    parser.add_argument("--slides", type=Path, required=True, help="TCGA_wt_extra_slide_list.csv")
    args = parser.parse_args(argv)
    slides_path = args.slides.expanduser()
    rows = read_slides(slides_path)
    slides_sha = hashlib.sha256(slides_path.read_bytes()).hexdigest()
    text = json.dumps(manifest_for(rows, slides_sha), indent=2) + "\n"
    MANIFEST.write_text(text, encoding="utf-8")
    with open(BASE_FOLDS, newline="", encoding="utf-8") as handle:
        base = list(csv.DictReader(handle))
    with open(FOLDS, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source", "patient_id", "fold"],
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(fold_rows(rows, base))
    patients = len({r["patient_id"] for r in rows})
    print(f"{MANIFEST.name}: {len(rows)} slides, {patients} patients, "
          f"sha256 {hashlib.sha256(text.encode()).hexdigest()}")
    print(f"{FOLDS.name}: {len(base)} existing rows + {patients} extra patients")


if __name__ == "__main__":
    main()
