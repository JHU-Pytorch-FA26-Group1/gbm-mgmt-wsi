"""Conditional MMD power follow-up on frozen patient embeddings; CPU only.

This is a new, explicit analysis, not a reproduction of an unavailable simulator.
Run: python mgmt_power_followup.py --archive INPUT.zip --out OUTPUT STAGE
Stages: prepare, null, power, refine, sensitivity, summarize.
"""
from __future__ import annotations

import os
for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
import csv
import hashlib
import io
import json
import math
import multiprocessing as mp
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, norm

ARMS = ("qc_source", "tumor_roi")
MODES = ("empirical", "site_balanced", "bootstrap_refit")
SETTINGS = {
    "version": "frozen-convnext-mmd-followup-v2.0",
    "base_seed": 20261214,
    "alpha_per_arm": 0.025,
    "familywise_alpha_for_two_arms": 0.05,
    "power_target": 0.80,
    "permutations": 999,
    "power_replicates": 2000,
    "null_replicates": 5000,
    "initial_patient_counts": [149, 200, 300, 500],
    "extension_patient_counts": [750, 1000, 1500, 2000, 3000, 4000],
    "refinement_resolution_patients": 25,
    "pcs": [1, 5],
    "effect_multipliers": [0.35, 0.65, 1.0],
    "kernel": "exp(-squared_euclidean_distance / h); h=median positive training-pair squared distance",
    "statistic": "unbiased MMD^2 per held-out fold, combined with held-out-size weights",
    "baseline": "both classes independently sampled from the same label-pooled training-patient distribution within each fold",
    "shift": "one class translated by delta * training_sample_score_sd * training_pc_loading",
    "pvalue": "(1 + count(permuted_statistic >= observed_statistic - 1e-12)) / (permutations + 1)",
    "pca": "training-only, centered, unscaled, full SVD, sample SD ddof=1; largest-absolute loading positive",
    "allocation": "largest-remainder fold sizes; per-fold class proportions rounded from observed held-out counts",
    "ci": "pointwise two-sided 95% Wilson intervals on Monte Carlo rejection proportions",
    "threshold_rule": "first tested N with pointwise lower Wilson bound >= .80; brackets are grid-resolution ranges, not confidence intervals for biological sample size",
    "normalization": "the supplied five fold-specific embedding representations remain fixed",
    "sensitivity": "site_balanced changes donor sampling probabilities only; bootstrap_refit resamples original donor population and refits PCA and bandwidth, not the neural encoder or image normalization",
    "original_simulator_recovered": False,
    "neural_network_training": False,
    "new_image_encoding": False,
    "gpu_required": False,
}
DATA = None
TEMPLATES = None


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".temporary")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def load_data(archive):
    data, audit = [], {}
    with zipfile.ZipFile(archive) as z:
        receipt = json.loads(z.read("export_receipt.json"))
        for record in receipt["files"]:
            raw = z.read(record["archive_path"])
            if len(raw) != record["bytes"] or sha256(raw) != record["sha256"]:
                raise ValueError("Input receipt mismatch: " + record["archive_path"])
        canonical = None
        held_ids = []
        for fold in range(5):
            with np.load(io.BytesIO(z.read(f"inputs/fold-{fold}-patients.npz")), allow_pickle=False) as a:
                d = {key: a[key] for key in a.files}
            order = np.argsort(d["patient_id"])
            d = {key: value[order] for key, value in d.items()}
            if len(set(d["patient_id"])) != 149 or set(d["label"]) != {0, 1}:
                raise ValueError("Invalid patient coverage or labels")
            if canonical is None:
                canonical = (d["patient_id"].copy(), d["label"].copy())
            elif not all(np.array_equal(x, y) for x, y in zip(canonical, (d["patient_id"], d["label"]))):
                raise ValueError("Patient identities or labels differ across folds")
            for arm in ARMS:
                if d[arm].shape != (149, 768) or not np.isfinite(d[arm]).all():
                    raise ValueError("Invalid embedding array: " + arm)
            held_ids.extend(d["patient_id"][d["held_out"]].tolist())
            data.append(d)
        if len(held_ids) != 149 or len(set(held_ids)) != 149:
            raise ValueError("Held-out folds are not a disjoint partition")
        audit = {"files_verified": len(receipt["files"]), "patients": 149,
                 "class_counts_unmethylated_methylated": np.bincount(canonical[1]).tolist(),
                 "held_out_counts": [int(d["held_out"].sum()) for d in data],
                 "training_counts": [int((~d["held_out"]).sum()) for d in data],
                 "cohorts": [str(x) for x in sorted(set(p.split("-")[0] for p in canonical[0]))],
                 "original_source_candidates_in_export": receipt.get("source_candidates", []),
                 "fold_coverage": json.loads(z.read("inputs/coverage.json"))}
    return data, audit


def squared_distances(x):
    norm2 = np.einsum("ij,ij->i", x, x)
    distance = np.maximum(norm2[:, None] + norm2[None, :] - 2 * x @ x.T, 0)
    np.fill_diagonal(distance, 0)
    return distance


def template(d, arm, frequency=None):
    x = np.asarray(d[arm], dtype=np.float64)
    original_train = np.flatnonzero(~d["held_out"])
    train = original_train if frequency is None else np.repeat(original_train, frequency[original_train])
    if len(train) < 6 or len(set(train)) < 6:
        raise ValueError("Insufficient bootstrap training support")
    mean = x[train].mean(axis=0)
    _, _, vt = np.linalg.svd(x[train] - mean, full_matrices=False)
    axes = vt[[0, 4]].copy()
    for axis in axes:
        if axis[np.argmax(np.abs(axis))] < 0:
            axis *= -1
    scores = (x - mean) @ axes.T
    sd = scores[train].std(axis=0, ddof=1)
    distance = squared_distances(x)
    pairs = distance[np.ix_(train, train)][np.triu_indices(len(train), 1)]
    bandwidth = float(np.median(pairs[pairs > 0]))
    sites = np.array(["-".join(str(p).split("-")[:2]) for p in d["patient_id"]])
    _, inv, counts = np.unique(sites[original_train], return_inverse=True, return_counts=True)
    site_probability = 1 / counts[inv].astype(float)
    site_probability /= site_probability.sum()
    empirical_probability = None if frequency is None else frequency[original_train] / frequency[original_train].sum()
    if not (np.isfinite(bandwidth) and bandwidth > 0 and (sd > 0).all()):
        raise ValueError("Degenerate covariance or kernel scale")
    return {"distance": distance, "scores": scores, "sd": sd, "bandwidth": bandwidth,
            "train": original_train, "site_probability": site_probability,
            "probability": empirical_probability, "sites": len(counts),
            "sd_all_149": scores.std(axis=0, ddof=1)}


def initialize(archive):
    global DATA, TEMPLATES
    DATA, _ = load_data(archive)
    TEMPLATES = {arm: [template(d, arm) for d in DATA] for arm in ARMS}


def allocations(n):
    counts = np.array([d["held_out"].sum() for d in DATA], dtype=float)
    ideal = counts / counts.sum() * n
    sizes = np.floor(ideal).astype(int)
    sizes[np.argsort(-(ideal - sizes), kind="stable")[:n - sizes.sum()]] += 1
    positives = np.array([round(size * d["label"][d["held_out"]].mean()) for size, d in zip(sizes, DATA)], dtype=int)
    if sizes.sum() != n or (positives < 2).any() or (sizes - positives < 2).any():
        raise ValueError("Invalid simulated cohort allocation")
    return sizes, positives


def mmd_statistics(kernel, groups):
    """Unbiased MMD^2 for binary row memberships; diagonal of kernel is zero."""
    m = groups.sum(axis=1)
    n = kernel.shape[0] - m
    within = np.einsum("ij,ij->i", groups @ kernel, groups)
    subtotal = groups @ kernel.sum(axis=1)
    return (within / (m * (m - 1))
            + (kernel.sum() - 2 * subtotal + within) / (n * (n - 1))
            - 2 * (subtotal - within) / (m * n))


def memberships(rng, permutations, size, positive):
    index = np.argpartition(rng.random((permutations, size)), positive - 1, axis=1)[:, :positive]
    groups = np.zeros((permutations + 1, size))
    groups[0, :positive] = 1
    np.put_along_axis(groups[1:], index, 1, axis=1)
    return groups


def compressed_mmd_statistics(kernel, total_counts, positive_counts):
    """Exact duplicate-point compression; subtract observation diagonals, not type diagonals."""
    m = positive_counts.sum(axis=1)
    n = total_counts.sum() - m
    aa = np.einsum("ij,ij->i", positive_counts @ kernel, positive_counts)
    subtotal = positive_counts @ (kernel @ total_counts)
    total = total_counts @ kernel @ total_counts
    return ((aa - m) / (m * (m - 1))
            + (total - 2 * subtotal + aa - n) / (n * (n - 1))
            - 2 * (subtotal - aa) / (m * n))


def compressed_statistics(t, donor, pc_index, labels, amount, positive, rng):
    # A shifted and an unshifted copy of a donor are distinct points. A null copy is not.
    point_ids = donor + (149 * labels.astype(int) if amount else 0)
    unique, inverse = np.unique(point_ids, return_inverse=True)
    origins = unique % 149
    shifted = (unique // 149).astype(float)
    distance = translated_distances(t["distance"][np.ix_(origins, origins)],
                                    t["scores"][origins, pc_index], shifted, amount)
    kernel = np.exp(-distance / t["bandwidth"])
    selected = np.argpartition(rng.random((SETTINGS["permutations"], len(donor))),
                               positive - 1, axis=1)[:, :positive]
    types = len(unique)
    counts = np.empty((SETTINGS["permutations"] + 1, types))
    counts[0] = np.bincount(inverse[:positive], minlength=types)
    flat = inverse[selected] + types * np.arange(len(selected))[:, None]
    counts[1:] = np.bincount(flat.ravel(), minlength=len(selected) * types).reshape(len(selected), types)
    total_counts = np.bincount(inverse, minlength=types)
    return compressed_mmd_statistics(kernel, total_counts, counts)


def translated_distances(distance, scores, labels, amount):
    group_difference = labels[:, None] - labels[None, :]
    changed = (distance + 2 * amount * group_difference * (scores[:, None] - scores[None, :])
               + amount * amount * group_difference * group_difference)
    changed = np.maximum(changed, 0)
    np.fill_diagonal(changed, 0)
    return changed


def seed_for(job, replicate):
    return np.random.SeedSequence([SETTINGS["base_seed"], MODES.index(job["mode"]),
                                  ARMS.index(job["arm"]), job["pc"],
                                  round(job["shift"] * 100), job["patients"], replicate])


def one_replicate(job, replicate):
    rng = np.random.default_rng(seed_for(job, replicate))
    sizes, positives = allocations(job["patients"])
    statistic = np.zeros(SETTINGS["permutations"] + 1)
    summaries = np.zeros((5, 8))
    frequency = rng.multinomial(149, np.full(149, 1 / 149)) if job["mode"] == "bootstrap_refit" else None
    pc_index = 0 if job["pc"] in (0, 1) else 1
    for fold, (size, positive) in enumerate(zip(sizes, positives)):
        t = TEMPLATES[job["arm"]][fold] if frequency is None else template(DATA[fold], job["arm"], frequency)
        probability = t["site_probability"] if job["mode"] == "site_balanced" else t["probability"]
        donor = rng.choice(t["train"], size=size, replace=True, p=probability)
        scores = t["scores"][donor, pc_index]
        labels = np.zeros(size)
        labels[:positive] = 1
        amount = job["shift"] * t["sd"][pc_index]
        if size > 300:
            fold_statistic = compressed_statistics(t, donor, pc_index, labels, amount, positive, rng)
        else:
            changed = translated_distances(t["distance"][np.ix_(donor, donor)], scores, labels, amount)
            kernel = np.exp(-changed / t["bandwidth"])
            np.fill_diagonal(kernel, 0)
            groups = memberships(rng, SETTINGS["permutations"], size, positive)
            fold_statistic = mmd_statistics(kernel, groups)
        statistic += size / job["patients"] * fold_statistic
        after = scores + amount * labels
        summaries[fold] = [t["sd"][pc_index], scores.std(ddof=1), after.std(ddof=1),
                           scores[:positive].std(ddof=1), after[:positive].std(ddof=1),
                           (scores[:positive].mean() - scores[positive:].mean()) / t["sd"][pc_index],
                           (after[:positive].mean() - after[positive:].mean()) / t["sd"][pc_index],
                           t["bandwidth"]]
    p = (1 + np.count_nonzero(statistic[1:] >= statistic[0] - 1e-12)) / len(statistic)
    return p, statistic[0], summaries


def wilson(k, n, confidence=0.95):
    z = norm.ppf((1 + confidence) / 2)
    fraction = k / n
    denom = 1 + z * z / n
    mid = (fraction + z * z / (2 * n)) / denom
    half = z * math.sqrt(fraction * (1 - fraction) / n + z * z / (4 * n * n)) / denom
    return float(max(0, mid - half)), float(min(1, mid + half))


def key(job):
    return f"{job['mode']}_{job['arm']}_pc{job['pc']}_d{round(job['shift'] * 100):03d}_n{job['patients']}"


def summary(job, pvalues, statistics, seconds):
    count = len(pvalues)
    detected = int(np.count_nonzero(pvalues <= SETTINGS["alpha_per_arm"]))
    low, high = wilson(detected, count)
    return {**{k: job[k] for k in ("mode", "arm", "pc", "shift", "patients")},
            "detections": detected, "replicates": count, "power": detected / count,
            "mc_lower": low, "mc_upper": high, "mc_standard_error": math.sqrt(detected / count * (1 - detected / count) / count),
            "median_p": float(np.median(pvalues)), "median_mmd2": float(np.median(statistics)),
            "seconds": seconds, "target_met": low >= SETTINGS["power_target"]}


def run_job(job):
    path = Path(job["out"]) / "replicates" / (key(job) + ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    pvalues, statistics, summaries = [], [], []
    seconds = 0.
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            if str(old["signature"]) != job["signature"]:
                raise ValueError("Checkpoint signature mismatch")
            pvalues = old["pvalues"].tolist()
            statistics = old["mmd2"].tolist()
            summaries = list(old["fold_summaries"])
            seconds = float(old["seconds"])
    start = time.perf_counter()
    for replicate in range(len(pvalues), job["replicates"]):
        if time.time() > job["stop_at"]:
            break
        p, stat, details = one_replicate(job, replicate)
        pvalues.append(p)
        statistics.append(stat)
        summaries.append(details)
        if (replicate + 1) % 100 == 0 or replicate + 1 == job["replicates"]:
            save_checkpoint(path, job, pvalues, statistics, summaries, seconds + time.perf_counter() - start)
    elapsed = seconds + time.perf_counter() - start
    if not pvalues:
        return None
    save_checkpoint(path, job, pvalues, statistics, summaries, elapsed)
    result = summary(job, np.asarray(pvalues), np.asarray(statistics), elapsed)
    atomic_json(path.with_suffix(".json"), result)
    return result


def save_checkpoint(path, job, pvalues, statistics, summaries, seconds):
    temporary = path.with_name(path.name + ".temporary")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, pvalues=pvalues, mmd2=statistics, fold_summaries=summaries,
                            seconds=seconds, signature=job["signature"],
                            settings=json.dumps(SETTINGS, sort_keys=True),
                            job=json.dumps({k: v for k, v in job.items() if k != "stop_at"}, sort_keys=True))
    temporary.replace(path)


def read_results(out):
    return [json.loads(p.read_text()) for p in sorted((Path(out) / "replicates").glob("*.json"))]


def csv_write(path, records):
    if not records:
        return
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def calibration(out):
    records = [r.copy() for r in read_results(out) if r["shift"] == 0]
    if not records:
        return []
    for row in records:
        row["inflation_p"] = float(binomtest(row["detections"], row["replicates"], SETTINGS["alpha_per_arm"], alternative="greater").pvalue)
    order = np.argsort([r["inflation_p"] for r in records])
    running = 0.
    for rank, i in enumerate(order):
        running = max(running, (len(records) - rank) * records[i]["inflation_p"])
        records[i]["inflation_p_holm"] = min(1., running)
        records[i]["inflation_flag"] = records[i]["inflation_p_holm"] < .05
    csv_write(Path(out) / "calibration.csv", records)
    return records


def make_job(mode, arm, pc, shift, patients, args, manifest, replicates=None):
    return {"mode": mode, "arm": arm, "pc": pc, "shift": shift, "patients": int(patients),
            "replicates": replicates or (SETTINGS["null_replicates"] if shift == 0 else SETTINGS["power_replicates"]),
            "out": str(args.out.resolve()), "signature": manifest["signature"],
            "stop_at": time.time() + args.budget_seconds}


def missing_jobs(jobs):
    result = []
    for job in jobs:
        path = Path(job["out"]) / "replicates" / (key(job) + ".json")
        if not path.exists() or json.loads(path.read_text())["replicates"] < job["replicates"]:
            result.append(job)
    return result


def execute(jobs, args):
    pending = missing_jobs(jobs)
    print(f"Running {len(pending)} remaining conditions with {args.workers} CPU workers; no GPU.", flush=True)
    if not pending:
        return
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn"),
                             initializer=initialize, initargs=(str(args.archive.resolve()),)) as pool:
        futures = {pool.submit(run_job, job): job for job in pending}
        for future in as_completed(futures):
            r = future.result()
            if r is not None:
                print(f"{key(r)}: {r['detections']}/{r['replicates']} = {r['power']:.4f} [{r['mc_lower']:.4f}, {r['mc_upper']:.4f}]; {r['seconds']:.1f}s", flush=True)
            csv_write(args.out / "power_results.csv", read_results(args.out))
            calibration(args.out)


def prepare(args):
    args.out.mkdir(parents=True, exist_ok=True)
    initialize(args.archive)
    _, audit = load_data(args.archive)
    source = Path(__file__).read_bytes()
    identity = {"settings": SETTINGS, "input_sha256": sha256(args.archive.read_bytes()), "runner_sha256": sha256(source)}
    signature = sha256(json.dumps(identity, sort_keys=True).encode())
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["signature"] != signature:
            raise ValueError("A different input, runner, or protocol already uses this output directory")
    else:
        manifest = {**identity, "signature": signature, "created_utc": datetime.now(timezone.utc).isoformat(),
                    "archive": str(args.archive.resolve()), "audit": audit,
                    "fold_summary_columns": ["training_score_sd", "simulated_pooled_sd_before", "simulated_pooled_sd_after", "shifted_class_sd_before", "shifted_class_sd_after", "realized_standardized_gap_before", "realized_standardized_gap_after", "training_kernel_h"],
                    "replicate_reconstruction": "seed_for(job, replicate_index), PCG64 NumPy default_rng; all software versions pinned in environment.json",
                    "interpretation": "Conditional empirical-distribution scenarios; not independent patients, not classifier AUROC power, and not a biological recruitment guarantee."}
        atomic_json(manifest_path, manifest)
        import platform, scipy
        atomic_json(args.out / "environment.json", {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "workers": args.workers, "blas_threads_per_worker": 1})
    originals = []
    for arm in ARMS:
        for fold, (d, t) in enumerate(zip(DATA, TEMPLATES[arm])):
            for pi, pc in enumerate((1, 5)):
                test = d["held_out"]
                score = t["scores"][:, pi]
                gap = score[test & (d["label"] == 1)].mean() - score[test & (d["label"] == 0)].mean()
                originals.append({"arm": arm, "fold": fold, "pc": pc, "n_train": len(t["train"]), "n_held": int(test.sum()), "sd_all_149": float(t["sd_all_149"][pi]), "sd_train": float(t["sd"][pi]), "observed_held_out_gap_sd": float(gap / t["sd"][pi]), "training_kernel_h": t["bandwidth"], "training_sites": t["sites"]})
    csv_write(args.out / "original_sample_statistics.csv", originals)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--budget-seconds", type=int, default=7200)
    parser.add_argument("stage", choices=("prepare", "null", "power", "refine", "sensitivity", "summarize"))
    args = parser.parse_args()
    manifest = prepare(args)
    if args.stage == "prepare":
        print(json.dumps(manifest["audit"], indent=2)); return
    if args.stage == "null":
        jobs = [make_job("empirical", arm, 0, 0., n, args, manifest) for n in [149, 200, 300, 500, 1000] for arm in ARMS]
        execute(jobs, args)
    elif args.stage == "power":
        records = calibration(args.out)
        if len(records) < 10 or any(r["inflation_flag"] or r["replicates"] < SETTINGS["null_replicates"] for r in records):
            raise ValueError("Complete null calibration must pass before power estimation")
        jobs = [make_job("empirical", arm, pc, delta, n, args, manifest) for n in SETTINGS["initial_patient_counts"] for arm in ARMS for pc in SETTINGS["pcs"] for delta in SETTINGS["effect_multipliers"]]
        execute(jobs, args)
    elif args.stage == "refine":
        # Deterministic grid extension, then bracket refinement to 25 patients.
        for iteration in range(12):
            records = read_results(args.out)
            jobs = []
            for arm in ARMS:
                for pc in SETTINGS["pcs"]:
                    for delta in SETTINGS["effect_multipliers"]:
                        curve = sorted((r for r in records if r["mode"] == "empirical" and r["arm"] == arm and r["pc"] == pc and r["shift"] == delta), key=lambda r:r["patients"])
                        passing = [r for r in curve if r["target_met"]]
                        if not passing:
                            todo = next((n for n in SETTINGS["extension_patient_counts"] if n > max(r["patients"] for r in curve)), None)
                        else:
                            upper = passing[0]["patients"]
                            lower = max((r["patients"] for r in curve if r["patients"] < upper and not r["target_met"]), default=None)
                            todo = None if lower is None or upper-lower <= SETTINGS["refinement_resolution_patients"] else int(25 * round((lower+upper)/50))
                        if todo is not None:
                            jobs.append(make_job("empirical", arm, pc, delta, todo, args, manifest))
            if not jobs: break
            execute(jobs, args)
            if any(time.time()>j["stop_at"] for j in jobs): break
    elif args.stage == "sensitivity":
        records = read_results(args.out)
        jobs=[]
        for mode in ("site_balanced", "bootstrap_refit"):
            for arm in ARMS:
                for pc in SETTINGS["pcs"]:
                    for delta in SETTINGS["effect_multipliers"]:
                        curve=sorted((r for r in records if r["mode"]=="empirical" and r["arm"]==arm and r["pc"]==pc and r["shift"]==delta),key=lambda r:r["patients"])
                        passing=[r for r in curve if r["target_met"]]
                        upper=passing[0]["patients"] if passing else curve[-1]["patients"]
                        lower=max((r["patients"] for r in curve if r["patients"]<upper and not r["target_met"]),default=upper)
                        # Check both ends of each primary bracket and a 25% larger cohort.
                        ns=sorted({lower,upper,int(25*math.ceil(1.25*upper/25))})
                        for n in ns: jobs.append(make_job(mode,arm,pc,delta,n,args,manifest))
        execute(jobs,args)
        # Nulls matched to the selected sensitivity cohort sizes.
        nulls={(j["mode"],j["arm"],j["patients"]) for j in jobs}
        execute([make_job(mode,arm,0,0.,n,args,manifest,replicates=2000) for mode,arm,n in sorted(nulls)],args)
    csv_write(args.out / "power_results.csv", read_results(args.out))
    calibration(args.out)


if __name__ == "__main__":
    main()
