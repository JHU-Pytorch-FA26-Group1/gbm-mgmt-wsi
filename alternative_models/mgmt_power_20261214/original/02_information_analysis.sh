bash <<'BASH'set -euo pipefail
BASE=/workspace/persist/crivas4-microscopy
INPUT="$BASE/experiments/alternative-models/paired-fivefold-analysis.vF64647i"
OUT=$(mktemp -d "$INPUT/results.XXXXXXXX")
printf 'Results directory: %s\n' "$OUT"

CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
"$BASE/alternative-models-training-env/bin/python" -u - "$INPUT" "$OUT" <<'PY'
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

source, out = map(Path, sys.argv[1:])
arms = ("qc_source", "tumor_roi")
pcs = (1, 5)
folds = []
for f in range(5):
    with np.load(source / f"fold-{f}-patients.npz", allow_pickle=False) as z:
        folds.append({key: z[key] for key in z.files})
held_ids = np.concatenate([d["patient_id"][d["held_out"]] for d in folds])
if len(held_ids) != 149 or len(np.unique(held_ids)) != 149:
    raise SystemExit("Expected exactly one held-out observation per patient")
if any(set(d["patient_id"]) != set(held_ids) for d in folds):
    raise SystemExit("Fold patient inventories differ")
if any(not np.isfinite(d[arm]).all() for d in folds for arm in arms):
    raise SystemExit("Nonfinite vectors or incomplete paired coverage")

held_counts = np.array([d["held_out"].sum() for d in folds])
class_counts = np.array([d["label"][d["held_out"]].sum() for d in folds])
weights = held_counts / held_counts.sum()
ln2 = np.log(2)

def save_csv(name, records):
    with (out / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

def memberships(y, permutations, rng):
    groups = np.empty((permutations + 1, len(y)))
    groups[0] = y
    for i in range(1, len(groups)):
        groups[i] = rng.permutation(y)
    return groups

def mmd(x, groups):
    d2 = cdist(x, x, metric="sqeuclidean")
    positive = d2[np.triu_indices(len(x), 1)]
    positive = positive[positive > 0]
    if not len(positive):
        raise ValueError("Cannot fit an RBF bandwidth to identical vectors")
    kernel = np.exp(-d2 / np.median(positive))
    np.fill_diagonal(kernel, 0)
    projected = groups @ kernel
    within1 = (projected * groups).sum(axis=1)
    cross = projected.sum(axis=1) - within1
    within0 = kernel.sum() - within1 - 2 * cross
    n1 = groups.sum(axis=1)
    n0 = len(x) - n1
    return within1/(n1*(n1-1)) + within0/(n0*(n0-1)) - 2*cross/(n1*n0)

def pvalue(statistics):
    return float((1 + np.count_nonzero(statistics[1:] >= statistics[0] - 1e-12))
                 / len(statistics))

# Fit PCA on training patients only, then keep the axes fixed during testing.
geometry = {}
rng = np.random.default_rng(42)
mmd_groups, mi_groups = [], []
for f, d in enumerate(folds):
    test = d["held_out"]
    y = d["label"][test]
    if min(y.sum(), len(y) - y.sum()) < 2:
        raise SystemExit(f"Insufficient held-out class coverage in fold {f}")
    mmd_groups.append(memberships(y, 4999, rng))
    mi_groups.append(memberships(y, 999, rng).astype(int))
    for arm in arms:
        center = d[arm][~test].mean(axis=0)
        train = d[arm][~test] - center
        _, _, basis = np.linalg.svd(train, full_matrices=False)
        geometry[arm, f] = train, d[arm][test] - center, basis

signal_rows, mi_rows = [], []
for arm in arms:
    stats = np.stack([mmd(geometry[arm, f][1], mmd_groups[f]) for f in range(5)])
    combined = weights @ stats
    p = pvalue(combined)
    for f, s in enumerate(stats):
        signal_rows.append(dict(arm=arm, fold=f, n=int(held_counts[f]),
                                mmd2=s[0], p=pvalue(s), adjusted_p=""))
    signal_rows.append(dict(arm=arm, fold="combined", n=149, mmd2=combined[0],
                            p=p, adjusted_p=min(1, 2*p)))
    print(f"{arm}: combined MMD²={combined[0]:.6g}, adjusted p={min(1, 2*p):.4g}")

def mi_test(task):
    arm, pc = task
    stats = []
    for f in range(5):
        _, valid, basis = geometry[arm, f]
        score = (valid @ basis[pc - 1]).reshape(-1, 1)
        stats.append(np.array([
            mutual_info_classif(score, y, discrete_features=False,
                                 n_neighbors=5, random_state=42)[0] / ln2
            for y in mi_groups[f]
        ]))
    return arm, pc, np.stack(stats)

with ThreadPoolExecutor(max_workers=4) as pool:
    for arm, pc, stats in pool.map(mi_test, product(arms, pcs)):
        combined = weights @ stats
        p = pvalue(combined)
        for f, s in enumerate(stats):
            mi_rows.append(dict(arm=arm, pc=pc, fold=f, n=int(held_counts[f]),
                                bits=s[0], null_median_bits=np.median(s[1:]),
                                p=pvalue(s), adjusted_p=""))
        mi_rows.append(dict(arm=arm, pc=pc, fold="combined", n=149,
                            bits=combined[0], null_median_bits=np.median(combined[1:]),
                            p=p, adjusted_p=min(1, 4*p)))
        print(f"{arm} PC{pc}: mean held-out MI={combined[0]:.6g} bits, "
              f"adjusted p={min(1, 4*p):.4g}")

save_csv("mmd.csv", signal_rows)
save_csv("mutual_information.csv", mi_rows)

# Match the subset and the held-out patients between arms at every fit.
probe_rows, prediction_rows = [], []
for f, d in enumerate(folds):
    test, y = d["held_out"], d["label"]
    rng = np.random.default_rng(500 + f)
    groups = [rng.permutation(np.flatnonzero(~test & (y == c))) for c in (0, 1)]
    for fraction in (.2, .4, .6, .8, 1.):
        train = np.concatenate([g[:max(1, round(fraction * len(g)))] for g in groups])
        baseline = np.full(test.sum(), y[train].mean())
        baseline_loss = log_loss(y[test], baseline, labels=[0, 1]) / ln2
        for arm in arms:
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            model.fit(d[arm][train], y[train])
            score = model.predict_proba(d[arm][test])[:, 1]
            gain = baseline_loss - log_loss(y[test], score, labels=[0, 1]) / ln2
            probe_rows.append(dict(fold=f, arm=arm, train_fraction=fraction,
                                   train_n=len(train), held_out_n=int(test.sum()),
                                   auroc=roc_auc_score(y[test], score),
                                   gain_bits_per_patient=gain))
            if fraction == 1:
                for patient, label, probability, prior in zip(
                        d["patient_id"][test], y[test], score, baseline):
                    prediction_rows.append(dict(fold=f, arm=arm, patient_id=patient,
                                                label=int(label),
                                                probability=probability, prior=prior))
save_csv("paired_learning_curves.csv", probe_rows)
save_csv("out_of_fold_predictions.csv", prediction_rows)
for arm in arms:
    full = [r for r in probe_rows if r["arm"] == arm and r["train_fraction"] == 1]
    print(f"{arm}: mean fold AUROC={np.mean([r['auroc'] for r in full]):.4f}, "
          f"held-out gain={weights @ [r['gain_bits_per_patient'] for r in full]:+.4f} bits/patient")

# Simulate the same combined MMD statistic with fold sizes and class ratios
# scaled to the target N. Draw independently from each fold's training vectors.
def allocate(n):
    raw = n * weights
    counts = np.floor(raw).astype(int)
    counts[np.argsort(-(raw-counts))[:n-counts.sum()]] += 1
    return counts

reps, perms = 200, 199
effects = [(0, 0.), *product(pcs, (.35, .65, 1.))]
grid = list(product(arms, (149, 200, 300, 500), effects))

def power(task):
    index, (arm, n, (pc, effect)) = task
    rng = np.random.default_rng(20261206 + index)
    counts = allocate(n)
    n1s = np.rint(counts * class_counts / held_counts).astype(int)
    detected = 0
    for _ in range(reps):
        statistic = np.zeros(perms + 1)
        for f, (count, n1) in enumerate(zip(counts, n1s)):
            train, _, basis = geometry[arm, f]
            x = train[rng.integers(len(train), size=count)].copy()
            if pc:
                direction = basis[pc - 1]
                x[:n1] += effect * (train @ direction).std(ddof=1) * direction
            y = np.arange(count) < n1
            statistic += (count / n) * mmd(x, memberships(y, perms, rng))
        detected += pvalue(statistic) <= .025
    rate = detected / reps
    z = 1.96
    den = 1 + z*z/reps
    center = (rate + z*z/(2*reps))/den
    radius = z*np.sqrt(rate*(1-rate)/reps + z*z/(4*reps*reps))/den
    return dict(arm=arm, patients=n, pc=pc, shift_sd=effect, detections=detected,
                replicates=reps, power=rate, mc_lower=center-radius, mc_upper=center+radius)

print("Running 56 five-fold power scenarios with four CPU workers", flush=True)
power_rows = []
with ThreadPoolExecutor(max_workers=4) as pool:
    for i, row in enumerate(pool.map(power, enumerate(grid)), 1):
        power_rows.append(row)
        if i % 7 == 0:
            print(f"Power scenarios complete: {i}/{len(grid)}", flush=True)
save_csv("mmd_power.csv", power_rows)

for arm in arms:
    for pc, effect in effects[1:]:
        eligible = [r["patients"] for r in power_rows
                    if r["arm"] == arm and r["pc"] == pc and r["shift_sd"] == effect
                    and r["mc_lower"] >= .80]
        print(f"{arm} PC{pc} {effect:.2f} SD: "
              f"{min(eligible) if eligible else 'not established through 500'} "
              "patients for >=80% power by the Monte Carlo lower bound")
print(f"COMPLETE: {out}")
PY
BASH
