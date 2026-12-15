"""Figure 3: thumbnails of the slides that yielded no tissue tiles, on one millimetre scale.

python scripts/paper_figures/excluded_slides.py \
    --slide "TCGA-19-1389-01Z-00-DX1.svs=excluded at sign-off: too pale" \
    --slide "TCGA-19-1388-01Z-00-DX1.svs=no tissue tiles detected" --out excluded_slides.png
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import openslide  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--slide", action="append", required=True, metavar="PATH=NOTE",
                        help="a slide and the note under its patient ID (repeat)")
    parser.add_argument("--out", required=True, help="figure to write")
    args = parser.parse_args()
    panels = []
    for item in args.slide:
        path, note = item.split("=", 1)
        slide = openslide.OpenSlide(str(Path(path).expanduser()))
        mpp = float(slide.properties["openslide.mpp-x"])
        width_mm = slide.dimensions[0] * mpp / 1000
        height_mm = slide.dimensions[1] * mpp / 1000
        patient = "-".join(Path(path).name.split("-")[:3])
        panels.append((np.asarray(slide.get_thumbnail((1600, 1600))), width_mm, height_mm,
                       f"{patient}\n{note}"))
    plt.rcParams.update({"font.size": 10})
    figure, axes = plt.subplots(1, len(panels), figsize=(6.5, 3.9), squeeze=False,
                                gridspec_kw={"width_ratios": [p[1] for p in panels]})
    for axis, (image, width, height, title) in zip(axes[0], panels):
        axis.imshow(image, extent=(0, width, height, 0))
        axis.set_title(title, loc="left", fontsize=10)
        axis.set_xlabel("x (mm)")
        axis.xaxis.set_major_locator(MultipleLocator(1))
        axis.yaxis.set_major_locator(MultipleLocator(1))
        axis.set_anchor("N")
    axes[0][0].set_ylabel("y (mm)")
    figure.suptitle("Slides with no usable tiles after QC")
    figure.tight_layout()
    figure.savefig(args.out, dpi=400, bbox_inches="tight")


if __name__ == "__main__":
    main()
