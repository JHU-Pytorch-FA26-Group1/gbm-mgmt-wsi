bash <<'BASH'set -euo pipefail
BASE=/workspace/persist/crivas4-microscopy
EXP="$BASE/experiments/alternative-models"
ROOT="$EXP/convnext-paired-fivefold-v1"
REPO="$EXP/checkouts/paired-cv-c574a18fd9e64e196f525c87c9cbed8f744e6b04"
OUT=$(mktemp -d "$EXP/paired-fivefold-analysis.XXXXXXXX")
printf 'Analysis output: %s\n' "$OUT"

CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
PYTHONPATH="$REPO:$REPO/data_prep" \
"$BASE/alternative-models-training-env/bin/python" -u - "$ROOT" "$REPO" "$OUT" <<'PY'
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import loader
from alternative_models.roi_pool import select_roi

root, repo, out = map(Path, sys.argv[1:])
base = root.parent.parent.parent

def read(path):
    return json.loads(path.read_text())

def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))

folds = {r["patient_id"]: int(r["fold"])
         for r in rows(repo / "manifests/patient_folds.csv") if r["source"] == "TCGA"}
label_path = repo / "manifests/patient_labels.csv"
label_hash = hashlib.sha256(label_path.read_bytes()).hexdigest()
labels = {r["patient_id"]: {"Unmethylated": 0, "Methylated": 1}[r["mgmt_status"]]
          for r in rows(label_path) if r["source"] == "TCGA"}

corrected = root.parent / "direct-wsi-roi-fold3-v1"
if "COMPLETE: 1438870 tiles, 0 unscored." not in (corrected / "run.log").read_text():
    raise SystemExit("Corrected ROI completion record is missing")

table = loader.load_modeling(base / "packages/AB_qc-v5")
selections = {}
for name in ("direct-wsi-roi-v1", "direct-wsi-roi-fold3-v1"):
    selected, evidence, coverage = select_roi(table, root.parent / name)
    selections[name] = selected, coverage
    (out / f"{name}.sha256.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(f"{name}: {len(selected):,} verified tumor tile IDs")
del table

audit = []
held_out = set()
for fold in range(5):
    directory = root / f"fold-{fold}/qc_source/cache"
    meta = read(directory / "cache.json")
    plan = read(Path(meta["plan"]))
    train, valid = set(plan["pools"]["real"]), set(plan["validation"])
    ids = sorted(meta["patients"])
    if (meta["complete"] is not True or plan["labels_sha256"] != label_hash
            or train & valid or train | valid != set(ids)
            or valid != {p for p in ids if folds[p] == fold}
            or held_out & valid):
        raise SystemExit(f"Cache or canonical roles failed verification: fold {fold}")
    reference = meta["normalization"]["reference_patient"]
    if reference not in train:
        raise SystemExit(f"Embedding stain reference outside training: fold {fold}")
    held_out.update(valid)

    source = "direct-wsi-roi-fold3-v1" if fold == 3 else "direct-wsi-roi-v1"
    selected, coverage = selections[source]
    roi_reference = "TCGA-06-0133" if fold == 3 else "TCGA-02-0024"
    if folds[roi_reference] == fold:
        raise SystemExit(f"ROI stain reference in held-out fold {fold}")

    vectors, tumor_vectors, tile_counts, tumor_counts = [], [], [], []
    for patient in ids:
        record = meta["patients"][patient]
        with np.load(directory / record["file"], allow_pickle=False) as archive:
            tiles = archive["tile_ids"]
            x = archive["embeddings"]
            if (x.shape != (int(record["tiles"]), 768) or len(tiles) != len(x)
                    or len(np.unique(tiles)) != len(tiles) or not np.isfinite(x).all()):
                raise SystemExit(f"Invalid cache archive: fold {fold}, {patient}")
            keep = np.fromiter((tile in selected for tile in tiles), bool, count=len(tiles))
            n_tumor = int(keep.sum())
            if n_tumor != coverage[patient]:
                raise SystemExit(f"ROI-to-cache tile mismatch: fold {fold}, {patient}")
            vectors.append(x.mean(axis=0, dtype=np.float64))
            tumor_vectors.append(x[keep].mean(axis=0, dtype=np.float64)
                                 if n_tumor else np.full(768, np.nan))
            tile_counts.append(len(x))
            tumor_counts.append(n_tumor)

    np.savez_compressed(
        out / f"fold-{fold}-patients.npz",
        patient_id=np.asarray(ids), label=np.asarray([labels[p] for p in ids]),
        held_out=np.asarray([p in valid for p in ids]),
        qc_source=np.stack(vectors), tumor_roi=np.stack(tumor_vectors),
        qc_tiles=tile_counts, tumor_tiles=tumor_counts,
    )
    missing = [p for p, n in zip(ids, tumor_counts) if not n]
    audit.append(dict(fold=fold, patients=len(ids), held_out=len(valid),
                      tumor_tiles=sum(tumor_counts), zero_tumor_patients=missing,
                      roi_source=source, roi_reference=roi_reference,
                      embedding_reference=reference))
    print(f"Fold {fold}: {len(valid)} held out | {sum(tumor_counts):,} tumor tiles | "
          f"{len(missing)} patients with no tumor tiles")

(out / "coverage.json").write_text(json.dumps(audit, indent=2) + "\n")
print(f"Verified unique held-out patients: {len(held_out)}")
print(f"Paired inputs: {out}")
PY
BASH
