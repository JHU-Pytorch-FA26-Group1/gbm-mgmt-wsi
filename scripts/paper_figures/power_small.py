"""Figure 17: detection power for a 0.1 or 0.2 SD MGMT shift along PC1, by simulated cohort size.

Reads the hospital-free power runs (`python -m training.run signal --part power --no-strata
--effects 0.1 0.2 0.35 --sizes 149 500 1000 2000 4000 --directions pc1`), whose power.csv files
are copied to logs/power/. Solid lines: energy test; dashed: classifier.

python scripts/paper_figures/power_small.py --out power_01_02_sd.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
ENCODERS = (("H0-mini", "h0", "#1f6fae"), ("Swin V2-T", "swin", "#d2742a"),
            ("ConvNeXt V2-T", "convnext", "#3a8f5c"))
SIZES = (149, 500, 1000, 2000, 4000)
LABELS = ("149", "500", "1k", "2k", "4k")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--logs", default=str(REPO / "logs" / "power"),
                        help="folder with <encoder>_power_nostrata.csv")
    parser.add_argument("--out", required=True, help="figure to write (.png or .pdf)")
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for axis, effect, letter in zip(axes, (0.1, 0.2), "ab"):
        for name, prefix, colour in ENCODERS:
            table = pd.read_csv(Path(args.logs) / f"{prefix}_power_nostrata.csv")
            part = table[(table["direction"] == "pc1") & (table["effect_sd"] == effect)]
            for test, style in (("energy", "-"), ("classifier", "--")):
                rows = part[part["test"] == test].sort_values("patients")
                axis.plot(rows["patients"], rows["power"], style, marker="o", markersize=3,
                          color=colour, linewidth=1.5, label=name if test == "energy" else None)
        axis.axhline(0.8, color="grey", linestyle=":", linewidth=1)
        axis.text(450, 0.82, "80% power", color="grey", ha="center", fontsize=8)
        axis.axvline(149, color="#bbbbbb", linewidth=1)
        axis.text(160, 0.9, "our\ncohort", color="grey", fontsize=8)
        axis.set_xscale("log")
        axis.set_xticks(SIZES, LABELS)
        axis.minorticks_off()
        axis.set_xlabel("Simulated patients")
        axis.set_title(f"{effect} SD shift along PC1", loc="left")
        axis.text(-0.12, 1.05, letter, transform=axis.transAxes, fontweight="bold", fontsize=10)
    axes[0].set_ylabel("Detection power")
    axes[0].set_ylim(-0.02, 1.05)
    axes[0].legend(frameon=False, loc="center left", fontsize=8)
    styles = [plt.Line2D([], [], color="#555555", linestyle=style, label=label)
              for style, label in (("-", "Energy test"), ("--", "Classifier"))]
    axes[1].legend(handles=styles, frameon=False, loc="lower right", fontsize=8)
    figure.tight_layout()
    figure.savefig(args.out, dpi=400, bbox_inches="tight")


if __name__ == "__main__":
    main()
