"""Create five-fold TCGA figures and paired uncertainty summaries on CPU.

Usage: python mgmt_fivefold_figures.py ANALYSIS_DIR RESULTS_DIR NEW_OUTPUT_DIR
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ARMS = ("qc_source", "tumor_roi")
NAMES = ("All QC-passing tissue", "Tumor-selected tissue")
COLORS = ("#245884", "#b65032")


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, output, name):
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"{name}.{suffix}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def write(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def loss_bits(y, p):
    correct = np.where(y == 1, p, 1 - p)
    return -np.log2(np.clip(correct, np.finfo(float).eps, 1))


def metrics(y, p, prior):
    return np.array([roc_auc_score(y, p), (loss_bits(y, prior) - loss_bits(y, p)).mean(),
                     np.mean((y - p)**2), np.mean(((p >= .5) == y))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "results", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if args.repeats < 2 or args.bootstrap < 2:
        parser.error("Use at least two repeats and bootstrap draws.")
    args.output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(20261207)
    coverage = json.loads((args.inputs / "coverage.json").read_text())
    if sorted(row["fold"] for row in coverage) != list(range(5)):
        raise ValueError("Expected one coverage record per fold")
    raw = read(args.results / "out_of_fold_predictions.csv")
    groups = []
    seen = set()
    for fold in range(5):
        lookup = {}
        for row in raw:
            if int(row["fold"]) == fold:
                key = row["arm"], row["patient_id"]
                if key in lookup:
                    raise ValueError("Duplicate prediction")
                lookup[key] = row
        ids = sorted(p for arm, p in lookup if arm == ARMS[0])
        if set(lookup) != set(product_pairs(ids)) or seen.intersection(ids):
            raise ValueError("Predictions are not paired and unique across folds")
        seen.update(ids)
        rows = [[lookup[arm, p] for p in ids] for arm in ARMS]
        y = np.array([int(r["label"]) for r in rows[0]])
        if len(ids) != coverage[fold]["held_out"] or set(y) != {0, 1}:
            raise ValueError("Held-out prediction coverage differs from the audit")
        if any(int(r["label"]) != label for r, label in zip(rows[1], y)):
            raise ValueError("Paired labels disagree")
        probabilities = np.array([[float(r["probability"]) for r in arm] for arm in rows])
        prior = np.array([[float(r["prior"]) for r in arm] for arm in rows])
        if (not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1))
                or not np.array_equal(prior[0], prior[1]) or np.any((prior <= 0) | (prior >= 1))):
            raise ValueError("Invalid prediction or inconsistent priors")
        groups.append((ids, y, probabilities, prior[0]))

    weights = np.array([len(g[1]) for g in groups], dtype=float)
    weights /= weights.sum()
    by_fold = np.array([[metrics(y, p, prior) for p in probabilities]
                        for _, y, probabilities, prior in groups])
    point = combine(by_fold, weights)
    boot = []
    for _ in range(args.bootstrap):
        resampled = []
        for _, y, probabilities, prior in groups:
            strata = [np.flatnonzero(y == c) for c in (0, 1)]
            idx = np.concatenate([rng.choice(s, len(s), replace=True) for s in strata])
            resampled.append([metrics(y[idx], p[idx], prior[idx]) for p in probabilities])
        boot.append(combine(np.array(resampled), weights))
    boot = np.stack(boot)
    names = ("mean_fold_auroc", "gain_bits_per_patient", "brier", "accuracy")
    summary = []
    for metric, name in enumerate(names):
        for column, arm in enumerate((*ARMS, "tumor_minus_all")):
            value = point[column, metric] if column < 2 else point[1, metric] - point[0, metric]
            draws = boot[:, column, metric] if column < 2 else boot[:, 1, metric] - boot[:, 0, metric]
            lo, hi = np.quantile(draws, [.025, .975])
            summary.append(dict(metric=name, group=arm, estimate=value,
                                conditional_lower=lo, conditional_upper=hi))
    write(args.output / "paired_metrics.csv", summary)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.9))
    for i, (name, color) in enumerate(zip(NAMES, COLORS)):
        ax.plot(range(5), by_fold[:, i, 0], "o-", label=name, color=color)
        bx.plot(range(5), by_fold[:, i, 1], "o-", color=color)
    ax.axhline(.5, color="gray", linestyle="--")
    bx.axhline(0, color="gray", linestyle="--")
    for axis in (ax, bx):
        axis.set(xlabel="Held-out fold", xticks=range(5))
    ax.set(ylabel="AUROC", ylim=(0, 1))
    bx.set(ylabel="Gain over prevalence (bits/patient)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, args.output, "01_held_out_performance")

    y = np.concatenate([g[1] for g in groups])
    p = np.concatenate([g[2] for g in groups], axis=1)
    audit = []
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.9))
    edges = np.linspace(0, 1, 6)
    for i, (name, color) in enumerate(zip(NAMES, COLORS)):
        bins = np.minimum(np.searchsorted(edges, p[i], side="right") - 1, 4)
        pairs = [(p[i][bins == b].mean(), y[bins == b].mean(), int((bins == b).sum()))
                 for b in range(5) if (bins == b).any()]
        for mean_p, observed, n in pairs:
            audit.append(dict(arm=ARMS[i], kind="reliability_bin", count=n,
                              predicted=mean_p, observed=observed))
        wrong = ((p[i] >= .9) & (y == 0)) | ((p[i] <= .1) & (y == 1))
        audit.append(dict(arm=ARMS[i], kind="confidently_wrong", count=int(wrong.sum()),
                          predicted="", observed=""))
        xp, yp, sizes = np.array(pairs).T
        ax.plot(xp, yp, color=color, label=name)
        ax.scatter(xp, yp, s=12+sizes, color=color)
        bx.hist(p[i], bins=np.linspace(0, 1, 21), histtype="step", color=color, linewidth=2)
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability",
           ylabel="Observed methylation fraction")
    ax.legend(frameon=False, fontsize=8)
    bx.set(xlabel="Predicted methylation probability", ylabel="Patients")
    write(args.output / "calibration_audit.csv", audit)
    save(fig, args.output, "02_calibration")

    curve = []
    fractions = (.2, .4, .6, .8, 1.)
    for f, (ids, observed, _, _) in enumerate(groups):
        with np.load(args.inputs / f"fold-{f}-patients.npz", allow_pickle=False) as archive:
            d = {key: archive[key] for key in archive.files}
        y, test = d["label"], d["held_out"]
        validation = dict(zip(d["patient_id"][test], y[test]))
        if validation != dict(zip(ids, observed)):
            raise ValueError("Embedding and prediction validation sets differ")
        strata = [np.flatnonzero(~test & (y == c)) for c in (0, 1)]
        for repeat in range(args.repeats):
            ordering = [rng.permutation(g) for g in strata]
            for fraction in fractions:
                idx = np.concatenate([g[:max(1, round(fraction * len(g)))] for g in ordering])
                prior = np.full(test.sum(), y[idx].mean())
                for arm in ARMS:
                    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
                    model.fit(d[arm][idx], y[idx])
                    score = model.predict_proba(d[arm][test])[:, 1]
                    auc, gain, _, _ = metrics(y[test], score, prior)
                    curve.append(dict(fold=f, repeat=repeat, arm=arm, fraction=fraction,
                                      train_n=len(idx), auroc=auc, gain=gain))
    write(args.output / "repeated_learning_curves.csv", curve)

    indexed = {(r["fold"], r["repeat"], r["arm"], r["fraction"]): r for r in curve}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    for arm, name, color in zip(ARMS, NAMES, COLORS):
        for ax, metric, baseline in zip(axes, ("auroc", "gain"), (.5, 0)):
            series = np.array([
                [weights @ [indexed[f, rep, arm, frac][metric] for f in range(5)]
                 for frac in fractions] for rep in range(args.repeats)
            ])
            low, high = np.quantile(series, [.1, .9], axis=0)
            ax.plot(fractions, series.mean(axis=0), "o-", label=name, color=color)
            ax.fill_between(fractions, low, high, color=color, alpha=.15)
            ax.axhline(baseline, color="gray", linestyle="--")
            ax.set(xlabel="Fraction of training patients")
    axes[0].set(ylabel="Patient-weighted fold AUROC")
    axes[1].set(ylabel="Gain over prevalence (bits/patient)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Shading shows training-subset variability (10th–90th percentile)")
    save(fig, args.output, "03_learning_curves")

    power = read(args.results / "mmd_power.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.8), sharex=True, sharey=True)
    for i, arm in enumerate(ARMS):
        for j, pc in enumerate((1, 5)):
            ax = axes[i, j]
            for effect in (.35, .65, 1.):
                subset = sorted((r for r in power if r["arm"] == arm and int(r["pc"]) == pc
                                 and float(r["shift_sd"]) == effect),
                                key=lambda r: int(r["patients"]))
                n = [int(r["patients"]) for r in subset]
                probability = [float(r["power"]) for r in subset]
                ax.plot(n, probability, "o-", label=f"{effect:g} SD shift")
                ax.fill_between(n, [float(r["mc_lower"]) for r in subset],
                                [float(r["mc_upper"]) for r in subset], alpha=.12)
            ax.axhline(.8, color="gray", linestyle="--")
            ax.set(title=f"{NAMES[i]} · PC{pc}", ylim=(0, 1.04))
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.supxlabel("Total simulated patients")
    fig.supylabel("Detection probability")
    save(fig, args.output, "04_mmd_power")
    null = [dict(r, includes_nominal=float(r["mc_lower"]) <= .025 <= float(r["mc_upper"]))
            for r in power if float(r["shift_sd"]) == 0]
    write(args.output / "power_null_check.csv", null)

    mi = [r for r in read(args.results / "mutual_information.csv") if r["fold"] == "combined"]
    mmd = [r for r in read(args.results / "mmd.csv") if r["fold"] != "combined"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.9))
    for i, (arm, name, color) in enumerate(zip(ARMS, NAMES, COLORS)):
        r = sorted((r for r in mmd if r["arm"] == arm), key=lambda r: int(r["fold"]))
        ax.plot([int(row["fold"]) for row in r], [float(row["mmd2"]) for row in r],
                "o-", color=color, label=name)
        r = sorted((r for r in mi if r["arm"] == arm), key=lambda r: int(r["pc"]))
        positions = np.arange(len(r)) + (i - .5)*.28
        observed = [float(row["bits"]) for row in r]
        medians = [float(row["null_median_bits"]) for row in r]
        bx.bar(positions, observed, width=.26, color=color)
        bx.scatter(positions, medians, marker="_", s=120, color="black")
    ax.axhline(0, color="gray", linestyle="--")
    ax.set(xlabel="Held-out fold", xticks=range(5), ylabel="Unbiased MMD²")
    ax.legend(frameon=False, fontsize=8)
    bx.set(xticks=[0, 1], xticklabels=["PC1", "PC5"],
           ylabel="Mean held-out MI (bits)", title="Black marks show permutation-null medians")
    save(fig, args.output, "05_signal_and_information")
    print(f"Created five figures and supporting CSVs in {args.output}")


def product_pairs(ids):
    return [(arm, patient) for arm in ARMS for patient in ids]


def combine(values, weights):
    result = np.einsum("f,fam->am", weights, values)
    result[:, 0] = values[:, :, 0].mean(axis=0)
    return result


if __name__ == "__main__":
    main()
