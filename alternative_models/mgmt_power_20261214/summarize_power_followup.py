"""Make publication figures and a numerical Overleaf table from completed conditions."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import mgmt_power_followup as study

LABELS = {"qc_source": "Source tissue", "tumor_roi": "Tumor-selected tissue"}
MODE_LABELS = {"empirical": "Empirical training pools", "site_balanced": "Balanced hospital sampling",
               "bootstrap_refit": "Resampled training pools; PCA refitted"}
COLORS = {0.35: "#277da8", 0.65: "#c45c2b", 1.0: "#487c44"}


def save(figure, root, name):
    figure.savefig(root / (name + ".png"), dpi=220, bbox_inches="tight")
    figure.savefig(root / (name + ".pdf"), bbox_inches="tight")
    plt.close(figure)


def ranges(records):
    result = []
    for mode in study.MODES:
        for arm in study.ARMS:
            for pc in (1, 5):
                for effect in (.35, .65, 1.):
                    rows = sorted((r for r in records if r["mode"] == mode and r["arm"] == arm
                                   and r["pc"] == pc and r["shift"] == effect), key=lambda r:r["patients"])
                    if not rows:
                        continue
                    passing = [r for r in rows if r["target_met"]]
                    upper = passing[0]["patients"] if passing else None
                    lower = max((r["patients"] for r in rows if upper is not None
                                 and r["patients"] < upper and not r["target_met"]), default=None)
                    if upper is None:
                        display = f">{rows[-1]['patients']} tested; criterion not met"
                    elif lower is not None:
                        display = f"({lower}, {upper}]"
                    elif upper == 149:
                        display = "<=149; smaller cohorts not tested"
                    else:
                        display = f"met at {upper}; lower crossing not bracketed"
                    selected = passing[0] if passing else rows[-1]
                    result.append({"mode": mode, "arm": arm, "pc": pc, "shift_sd": effect,
                                   "largest_failing_below_first_pass": lower,
                                   "first_tested_lower_bound_pass": upper,
                                   "minimum_tested_N": rows[0]["patients"],
                                   "maximum_tested_N": rows[-1]["patients"],
                                   "grid_bracket": display,
                                   "selected_N": selected["patients"], "selected_power": selected["power"],
                                   "selected_mc_lower": selected["mc_lower"], "selected_mc_upper": selected["mc_upper"],
                                   "replicates": selected["replicates"]})
    return result


def plot_power(records, root, extended, name=None, title=None):
    fig, axes = plt.subplots(2, 2, figsize=(7, 5.6), sharey=True, layout="constrained")
    maximum_n = max(r["patients"] for r in records if r["mode"] == "empirical" and r["shift"] > 0)
    for row, arm in enumerate(study.ARMS):
        for col, pc in enumerate((1, 5)):
            ax = axes[row, col]
            for effect in (.35, .65, 1.):
                rows = sorted((r for r in records if r["mode"] == "empirical" and r["arm"] == arm
                               and r["pc"] == pc and r["shift"] == effect
                               and (extended or r["patients"] in (149, 200, 300, 500))), key=lambda r:r["patients"])
                n = [r["patients"] for r in rows]
                ax.plot(n, [r["power"] for r in rows], "o-", lw=1.6, ms=3.8,
                        label=f"{effect:g} SD", color=COLORS[effect])
                ax.fill_between(n, [r["mc_lower"] for r in rows], [r["mc_upper"] for r in rows],
                                color=COLORS[effect], alpha=.14)
            ax.axhline(.8, ls="--", color=".45", lw=1)
            ax.set(title=f"{LABELS[arm]} · PC{pc}", ylim=(0, 1.03))
            if extended:
                ax.set_xscale("log")
                ticks = [n for n in (149, 300, 500, 1000, 2000, 4000) if n <= maximum_n]
                ax.set_xticks(ticks, [f"{n:,}" for n in ticks])
                ax.set_xlim(140, maximum_n * 1.07)
                ax.tick_params(axis="x", labelsize=8)
                ax.minorticks_off()
            else:
                ax.set_xticks([149, 200, 300, 500])
            ax.grid(axis="y", alpha=.15)
    axes[0, 0].legend(frameon=False, title="Injected effect", fontsize=8)
    fig.supxlabel("Total simulated patients across five evaluation folds")
    fig.supylabel("MMD detection probability")
    fig.suptitle(title or "Conditional MMD power; per-arm α = 0.025", fontsize=11)
    save(fig, root, name or ("MGMT_calibrated_power_extended" if extended else "MGMT_calibrated_power_149_500"))


def plot_calibration(records, root):
    modes = [mode for mode in study.MODES if any(r["mode"] == mode and r["shift"] == 0 for r in records)]
    fig, axes = plt.subplots(len(modes), 1, figsize=(6.5, 2.5 * len(modes)), squeeze=False, layout="constrained")
    ymax = max(.06, 1.05 * max(r["mc_upper"] for r in records if r["shift"] == 0))
    for mode, ax in zip(modes, axes[:, 0]):
        for arm, color, marker in zip(study.ARMS, ("#277da8", "#c45c2b"), ("o", "s")):
            rows = sorted((r for r in records if r["mode"] == mode and r["arm"] == arm and r["shift"] == 0), key=lambda r:r["patients"])
            if not rows:
                continue
            x = np.array([r["patients"] for r in rows], dtype=float)
            x *= .985 if arm == "qc_source" else 1.015
            p = np.array([r["power"] for r in rows])
            ax.errorbar(x, p, yerr=np.array([p - [r["mc_lower"] for r in rows],
                                           [r["mc_upper"] for r in rows] - p]),
                        fmt=marker, ms=4, capsize=2, color=color, label=LABELS[arm])
        ax.axhline(.025, color=".3", ls="--", lw=1, label="Nominal 2.5%")
        ax.set(xscale="log", ylim=(0, ymax), xlabel="Total simulated patients", title=MODE_LABELS[mode])
        ax.set_ylabel("Zero-effect rejection rate")
        ax.grid(axis="y", alpha=.15)
    axes[0, 0].legend(frameon=False, fontsize=8)
    save(fig, root, "MGMT_null_calibration")


def plot_sensitivity(records, root):
    fig, axes = plt.subplots(2, 2, figsize=(7, 5.6), sharey=True, layout="constrained")
    for row, arm in enumerate(study.ARMS):
        for col, pc in enumerate((1, 5)):
            ax = axes[row, col]
            for mode, color, marker in zip(study.MODES, ("#277da8", "#c45c2b", "#487c44"), ("o", "s", "^")):
                rows = sorted((r for r in records if r["mode"] == mode and r["arm"] == arm and r["pc"] == pc and r["shift"] == .65), key=lambda r:r["patients"])
                if rows:
                    ax.plot([r["patients"] for r in rows], [r["power"] for r in rows], marker+"-",
                            color=color, label=MODE_LABELS[mode], ms=4)
                    ax.fill_between([r["patients"] for r in rows], [r["mc_lower"] for r in rows],
                                    [r["mc_upper"] for r in rows], color=color, alpha=.12)
            ax.axhline(.8, color=".4", ls="--", lw=1)
            ax.set(title=f"{LABELS[arm]} · PC{pc}", ylim=(0, 1.03))
            ax.grid(axis="y", alpha=.15)
    axes[0, 0].legend(frameon=False, fontsize=7.5)
    fig.supxlabel("Total simulated patients")
    fig.supylabel("MMD detection probability")
    fig.suptitle("0.65-SD effect: sensitivity to donor-population assumptions", fontsize=11)
    save(fig, root, "MGMT_power_sensitivity_065")


def write_tex_table(range_rows, root):
    lines = [r"\begin{table}[!htbp]", r"\centering", r"\small",
             r"\caption{Conditional sample-size brackets for 80\% MMD power in the empirical training-pool scenario. Each condition uses 2,000 simulated cohorts and 999 within-fold label permutations; the per-arm significance threshold is 0.025. The criterion requires the lower pointwise 95\% Monte Carlo Wilson bound to reach 0.80.}",
             r"\label{tab:calibrated-power-ranges}", r"\begin{tabular}{llcrcc}", r"\toprule",
             r"Tissue & PC & Shift (SD) & Tested $N$ bracket & Power at upper $N$ & 95\% MC interval \\", r"\midrule"]
    rows = [r for r in range_rows if r["mode"] == "empirical"]
    for r in rows:
        low, high = r["largest_failing_below_first_pass"], r["first_tested_lower_bound_pass"]
        if high is None:
            bracket = f"$>{r['maximum_tested_N']}$"
        elif low is None:
            bracket = f"$\\leq {high}$"
        else:
            bracket = f"$({low}, {high}]$"
        lines.append(f"{LABELS[r['arm']]} & PC{r['pc']} & {r['shift_sd']:.2f} & {bracket} & {r['selected_power']:.3f} & $[{r['selected_mc_lower']:.3f},\\,{r['selected_mc_upper']:.3f}]$ "+r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip", r"\begin{minipage}{\linewidth}\footnotesize",
              r"Brackets identify tested grid points, not confidence intervals for a biological recruitment requirement. A bracket $(L,U]$ means the criterion was not met at $L$ and was met at $U$. Values $\leq149$ mean the criterion was already met at the smallest tested cohort. Effects were injected along fold-specific training PCA axes into one of two classes sampled from the same empirical training distribution. All image preprocessing and neural embeddings remained fixed.",
              r"\end{minipage}", r"\end{table}"]
    (root / "MGMT_power_ranges_overleaf.tex").write_text("\n".join(lines) + "\n")


def confirmed_results(root, range_rows):
    records = [json.loads(p.read_text()) for phase in ("confirmation", "sensitivity_confirmation")
               for p in sorted((root / phase).glob("*.json"))]
    result = []
    for row in range_rows:
        passed = sorted((r for r in records if r["mode"] == row["mode"]
                         and r["arm"] == row["arm"] and r["pc"] == row["pc"]
                         and r["shift"] == row["shift_sd"] and r["confirmed_sufficient"]), key=lambda r:r["round"])
        r = passed[0] if passed else None
        result.append({"mode": row["mode"], "arm": row["arm"], "pc": row["pc"], "shift_sd": row["shift_sd"],
                       "discovery_grid_bracket": row["grid_bracket"],
                       "confirmed_sufficient_N": r["patients"] if r else None,
                       "confirmation_replicates": r["replicates"] if r else None,
                       "confirmation_power": r["power"] if r else None,
                       "confirmation_pointwise_mc_lower": r["mc_lower"] if r else None,
                       "confirmation_pointwise_mc_upper": r["mc_upper"] if r else None,
                       "protected_mc_lower": r.get("simultaneous_mc_lower", r.get("protected_mc_lower")) if r else None,
                       "confirmation_round": r["round"] if r else None})
    study.csv_write(root / "confirmed_sample_sizes.csv", result)
    if not records:
        return result
    lines = [r"\begin{table}[!htbp]", r"\centering", r"\small",
             r"\caption{Independently confirmed sufficient cohort sizes for conditional 80\% MMD power. Each candidate was checked using 5,000 fresh simulated cohorts and 999 within-fold label permutations, with a per-arm significance threshold of 0.025.}",
             r"\label{tab:confirmed-power-sizes}", r"\begin{tabular}{llcrcc}", r"\toprule",
             r"Tissue & PC & Shift (SD) & Confirmed $N$ & Power & Protected MC lower bound \\", r"\midrule"]
    for r in result:
        if r["mode"] != "empirical":
            continue
        if r["confirmed_sufficient_N"] is None:
            n, power, bound = "---", "---", "---"
        else:
            n, power, bound = str(r["confirmed_sufficient_N"]), f"{r['confirmation_power']:.3f}", f"{r['protected_mc_lower']:.3f}"
        lines.append(f"{LABELS[r['arm']]} & PC{r['pc']} & {r['shift_sd']:.2f} & {n} & {power} & {bound} "+r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip", r"\begin{minipage}{\linewidth}\footnotesize",
              r"The exact one-sided binomial lower bounds use an error-spending rule that limits the combined probability of Monte Carlo overstatement to 0.05 across the 12 primary and 24 sensitivity recommendations, including repeated confirmation attempts. These bounds concern simulation uncertainty under the specified generators, not uncertainty about the true biological MGMT effect. A confirmed $N$ is a sufficient tested size, not a proven minimum; sizes below 149 were not examined. All results concern injected effects in frozen embeddings and do not specify the number of patients needed to train a classifier.",
              r"\end{minipage}", r"\end{table}"]
    (root / "MGMT_confirmed_sample_sizes_overleaf.tex").write_text("\n".join(lines) + "\n")
    write_sensitivity_table(result, root)
    return result


def write_sensitivity_table(confirmed, root):
    lines = [r"\begin{table}[!htbp]", r"\centering", r"\small",
             r"\caption{Confirmed sufficient cohort sizes under three donor-population assumptions for 80\% conditional MMD power. $N$ is the total simulated evaluation cohort across five folds.}",
             r"\label{tab:power-population-sensitivity}", r"\begin{tabular}{llcrrr}",
             r"\toprule", r"Tissue & PC & Shift (SD) & Empirical & Site-balanced & PCA-refitted \\", r"\midrule"]
    condensed = []
    for arm in study.ARMS:
        for pc in (1, 5):
            for delta in (.35, .65, 1.):
                found = [next((r for r in confirmed if r["mode"] == mode and r["arm"] == arm
                               and r["pc"] == pc and r["shift_sd"] == delta), None) for mode in study.MODES]
                ns = [r["confirmed_sufficient_N"] if r else None for r in found]
                display = [str(n) if n is not None else "---" for n in ns]
                lines.append(f"{LABELS[arm]} & PC{pc} & {delta:.2f} & " + " & ".join(display) + r" \\")
                condensed.append({"arm": arm, "pc": pc, "shift_sd": delta,
                                  **{mode + "_confirmed_N": n for mode, n in zip(study.MODES, ns)},
                                  "scenario_min_N": min(ns) if all(n is not None for n in ns) else None,
                                  "scenario_max_N": max(ns) if all(n is not None for n in ns) else None})
    lines += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
              r"\begin{minipage}{\linewidth}\footnotesize",
              r"Each size was confirmed with 5,000 fresh simulated cohorts, 999 within-fold label permutations, and a one-sided exact Monte Carlo lower bound of at least 0.80. The per-arm test threshold is 0.025. Primary and sensitivity confirmations share a total Monte Carlo error budget of 0.05, including failed attempts. Site-balanced sampling gives equal weight to each available TCGA tissue-source site while fixing the original PCA, SD scale, and bandwidth. PCA-refitted sampling bootstraps the original donor population and refits PCA, SD, and bandwidth; image normalization and neural embeddings remain fixed. These are sufficient tested sizes, not proven minima, biological recruitment confidence intervals, or classifier-training requirements. The spread across scenarios is a sensitivity range. Sizes below 149 were not tested.",
              r"\end{minipage}", r"\end{table}"]
    (root / "MGMT_population_sensitivity_overleaf.tex").write_text("\n".join(lines) + "\n")
    study.csv_write(root / "confirmed_scenario_ranges.csv", condensed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    records = study.read_results(args.results)
    range_rows = ranges(records)
    study.csv_write(args.results / "sample_size_ranges.csv", range_rows)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False})
    plot_power(records, args.results, extended=False)
    plot_power(records, args.results, extended=True)
    original_path=args.results/'original_replay/replay_comparison.csv'
    if original_path.exists():
        original=[]
        with original_path.open() as stream:
            for r in csv.DictReader(stream):
                original.append({'mode':'empirical','arm':r['arm'],'patients':int(r['patients']),
                                 'pc':int(r['pc']),'shift':float(r['shift_sd']),
                                 'power':float(r['power']),'mc_lower':float(r['mc_lower']),
                                 'mc_upper':float(r['mc_upper'])})
        plot_power(original,args.results,extended=False,name='MGMT_original_power_reproduced',
                   title='Recovered original study · 200 cohorts; 199 permutations')
    plot_calibration(records, args.results)
    if any(r["mode"] != "empirical" and r["shift"] > 0 for r in records):
        plot_sensitivity(records, args.results)
    write_tex_table(range_rows, args.results)
    confirmed = confirmed_results(args.results, range_rows)
    nulls = study.calibration(args.results)
    study.csv_write(args.results / "power_results.csv", records)
    confirmations = [json.loads(p.read_text()) for phase in ("confirmation", "sensitivity_confirmation")
                     for p in sorted((args.results / phase).glob("*.json"))]
    study.atomic_json(args.results / "summary.json", {
        "conditions": len(records), "simulated_cohorts": sum(r["replicates"] for r in records),
        "null_conditions": len(nulls), "null_cohorts": sum(r["replicates"] for r in nulls),
        "null_inflation_flags": sum(r["inflation_flag"] for r in nulls),
        "fresh_confirmation_attempts": len(confirmations),
        "fresh_confirmation_cohorts": sum(r["replicates"] for r in confirmations),
        "confirmed_scenarios": sum(r["confirmed_sufficient_N"] is not None for r in confirmed),
        "monte_carlo_error_spent": sum(r["mc_error_spent"] for r in confirmations),
        "range_rows": range_rows,
        "independent_confirmation": confirmed,
        "caution": "All power and sample-size results are conditional on injected effects and donor distributions, not an estimate of the actual MGMT effect or required classifier-training size.",
    })
    for r in range_rows:
        print(r["mode"], r["arm"], r["pc"], r["shift_sd"], r["grid_bracket"])


if __name__ == "__main__":
    main()
