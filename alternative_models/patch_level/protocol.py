"""Patient splits, strict ROI joins, and He's probability-weighted aggregation."""
import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                    separators=(",", ":")).encode()).hexdigest()


def seed_for(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    with temp.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


class PatientScores:
    """Streaming normalized |p-.5| weights over ALL patches of each patient."""
    def __init__(self):
        self.values = {}

    def add(self, patient, label, probability):
        p = float(probability)
        if label not in (0, 1) or not math.isfinite(p) or not 0 <= p <= 1:
            raise ValueError("Invalid patch label/probability")
        mine = self.values.setdefault(patient, [label, 0, 0., 0., 0.])
        if mine[0] != label:
            raise ValueError("Mixed labels within one patient")
        weight = abs(p - 0.5)
        mine[1] += 1
        mine[2] += weight * p
        mine[3] += weight
        mine[4] += p

    def rows(self, expected, no_tile_reason=None):
        if set(self.values) - set(expected):
            raise ValueError("Unexpected scored patient")
        result = []
        for patient, label in sorted(expected.items()):
            mine = self.values.get(patient)
            if mine is None:
                result.append(dict(patient_id=patient, label=label, tiles=0, score=None,
                    mean_score=None, predicted_label=None, correct=None,
                    reason=(no_tile_reason or {}).get(patient, "no_tile_meets_tumor_threshold")))
                continue
            if mine[0] != label:
                raise ValueError("Canonical and scored labels differ")
            score = mine[2] / mine[3] if mine[3] > 0 else 0.5
            predicted = int(score >= 0.5)
            result.append(dict(patient_id=patient, label=label, tiles=mine[1], score=score,
                mean_score=mine[4]/mine[1], predicted_label=predicted,
                correct=predicted == label, reason=""))
        return result


def metrics(rows):
    from alternative_models.patient_metrics import summarize
    scored = [dict(r) for r in rows if r["score"] is not None]
    if not scored:
        return dict(expected_patients=len(rows), patients=0, scoring_coverage=0.,
                    unscored_patients=[r["patient_id"] for r in rows], tn=0,fp=0,fn=0,tp=0,
                    accuracy=None,balanced_accuracy=None,precision=None,sensitivity=None,
                    specificity=None,f1=None,auroc=None,patient_log_loss=None)
    result = summarize(scored)
    result["expected_patients"] = len(rows)
    result["unscored_patients"] = [r["patient_id"] for r in rows if r["score"] is None]
    result["scoring_coverage"] = len(scored)/len(rows)
    labels, scores = [r["label"] for r in scored], [r["score"] for r in scored]
    if len(set(labels)) == 2:
        from sklearn.metrics import roc_auc_score
        result["auroc"] = float(roc_auc_score(labels, scores))
    else:
        result["auroc"] = None
    result["patient_log_loss"] = sum(
        -y*math.log(max(1e-7, p))-(1-y)*math.log(max(1e-7, 1-p))
        for y, p in zip(labels, scores))/len(scored)
    return result


def split_inner(available, labels, fold, seed, fraction=0.2):
    """Use only outer-training patient identities; no tile-level split."""
    from sklearn.model_selection import train_test_split
    people = sorted(available)
    if set(people) - set(labels):
        raise ValueError("Patient without canonical label")
    if min(Counter(labels[p] for p in people).values(), default=0) < 2:
        raise ValueError("At least two available outer-training patients per class are needed")
    train, development = train_test_split(
        people, test_size=fraction, stratify=[labels[p] for p in people],
        random_state=seed_for(seed, fold, "inner") % (2**32))
    if {labels[p] for p in train} != {0, 1} or {labels[p] for p in development} != {0, 1}:
        raise ValueError("Inner train/development partitions both need two classes")
    return sorted(train), sorted(development)


def roi_join(table, folder, threshold):
    """Complete one-to-one join; explicit unscored ROI rows are exclusions, not tumor."""
    if not 0 < threshold <= 1 or table["patch_id"].duplicated().any():
        raise ValueError("Unique real patch IDs and tumor fraction in (0,1] required")
    keep, evidence, reasons = set(), {}, Counter()
    for (half, slide), group in table.groupby(["part", "slide_id"], sort=True):
        if half not in ("A", "B") or set(group["source"]) != {"TCGA"}:
            raise ValueError("ROI join accepts real TCGA A/B metadata only")
        path = Path(folder) / f"{half}-{slide}.csv"
        evidence[str(path.resolve())] = sha(path)
        expected = {r.patch_id: (r.patient_id, str(r.fold), int(r.x_target), int(r.y_target))
                    for r in group.itertuples()}
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                identity = (row["patient_id"], str(row["fold"]),
                            int(row["x_target"]), int(row["y_target"]))
                if (expected.pop(row["patch_id"], None) != identity
                    or row["half"] != half or row["slide_id"] != slide
                    or row["source"] != "TCGA"):
                    raise ValueError(f"Missing/duplicate/wrong-patient ROI match: {path}")
                if row["reason"]:
                    if row["tumor_fraction"] != "":
                        raise ValueError("Unscored ROI row also claims a tumor fraction")
                    reasons[row["reason"]] += 1
                    continue
                fraction = float(row["tumor_fraction"])
                if not math.isfinite(fraction) or not 0 <= fraction <= 1:
                    raise ValueError("Nonfinite/out-of-range tumor fraction")
                if fraction >= threshold:
                    keep.add(row["patch_id"])
        if expected:
            raise ValueError(f"Incomplete ROI score file: {path}; missing {len(expected)} patches")
    return keep, evidence, dict(reasons)


def inventory(package, roi_scores, repo, threshold=0.5):
    """Read all metadata; no CPTAC image read or GPU allocation."""
    import loader
    package, repo = Path(package).resolve(), Path(repo).resolve()
    settings = json.loads((package/"combined_settings.json").read_text())
    if not settings.get("complete") or set(settings.get("parts", {})) != {"A", "B"}:
        raise ValueError("Complete combined A+B package required")
    evidence = {str(package/"combined_settings.json"): sha(package/"combined_settings.json")}
    roots = set()
    for half, part in settings["parts"].items():
        root = (package/part["path"]).resolve()
        manifest = root/"package_manifest.json"
        if root in roots or json.loads(manifest.read_text())["subset"] != half:
            raise ValueError("A/B ownership is duplicated or mislabeled")
        roots.add(root)
        evidence[str(manifest)] = sha(manifest)
    for path in [package/"modeling_patches.csv", package/"patient_index.csv",
                 repo/"manifests/patient_folds.csv", repo/"manifests/patient_labels.csv"]:
        evidence[str(path)] = sha(path)
    with (repo/"manifests/patient_folds.csv").open(newline="") as stream:
        fold_rows = list(csv.DictReader(stream))
    with (repo/"manifests/patient_labels.csv").open(newline="") as stream:
        label_rows = list(csv.DictReader(stream))
    folds = {r["patient_id"]: (r["source"], str(r["fold"])) for r in fold_rows}
    labels = {r["patient_id"]: int(r["mgmt_status"] == "Methylated") for r in label_rows}
    if (len(folds) != len(fold_rows) or len(labels) != len(label_rows)
        or set(folds) != set(labels)
        or any(r["mgmt_status"] not in ("Methylated", "Unmethylated") for r in label_rows)
        or any(r["source"] != folds[r["patient_id"]][0] for r in label_rows)):
        raise ValueError("Invalid canonical labels/folds")
    with (package/"patient_index.csv").open(newline="") as stream:
        index = list(csv.DictReader(stream))
    if len({r["patient_id"] for r in index}) != len(index) or {r["patient_id"] for r in index} != set(folds):
        raise ValueError("Combined patient index must account for every canonical patient exactly once")
    table = loader.load_modeling(package)
    if table["patch_id"].duplicated().any():
        raise ValueError("Duplicate real tile identity")
    for r in table[["source", "fold", "patient_id"]].drop_duplicates().itertuples(index=False):
        if folds.get(r.patient_id) != (r.source, str(r.fold)):
            raise ValueError("Package source/fold differs from canonical manifests")
    table = table.loc[table["source"] == "TCGA"].copy()
    if set(table["part"]) != {"A", "B"}:
        raise ValueError("Both A+B must contribute real TCGA tiles")
    qc_counts = table.groupby("patient_id").size().to_dict()
    keep, roi_evidence, reasons = roi_join(table, roi_scores, threshold)
    evidence.update(roi_evidence)
    selected = table.loc[table["patch_id"].isin(keep)].sort_values(
        ["patient_id", "slide_id", "y_target", "x_target", "patch_id"]).reset_index(drop=True)
    roi_counts = selected.groupby("patient_id").size().to_dict()
    people = [dict(patient_id=p, fold=f, label=labels[p],
                   qc_tiles=int(qc_counts.get(p, 0)), roi_tiles=int(roi_counts.get(p, 0)))
              for p, (source, f) in sorted(folds.items()) if source == "TCGA"]
    facts = dict(package=str(package), canonical_tcga_patients=len(people),
                 qc_tcga_tiles=len(table), tumor_selected_tiles=len(selected),
                 threshold=threshold, patients=people, roi_unscored_reasons=reasons,
                 evidence=evidence, evidence_sha256=fingerprint(evidence))
    return selected, labels, facts


def phase_signature(configuration, evidence, normalization, phase, patients):
    return fingerprint(dict(configuration=configuration, evidence=evidence,
                            normalization=normalization, phase=phase, patients=sorted(patients)))


def verify_evidence(facts):
    for filename, expected in facts["evidence"].items():
        if sha(filename) != expected:
            raise ValueError(f"Recorded input changed: {filename}")
