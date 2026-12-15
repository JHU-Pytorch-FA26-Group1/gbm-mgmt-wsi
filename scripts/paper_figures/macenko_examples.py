"""Figure: three tiles as stored, after Macenko and after Vahadane, each as training applies it.

Sites: TCGA site 19 (palest), TCGA site 12 (darkest) and CPTAC. Each slide is summarized by the
median RGB of its QC-accepted, stored tissue tiles (qc-v5 and qc-v5-cptac). For each site, the slide
nearest the site's median colour; in it, the tile with at least 98% tissue and above-median
sharpness whose mean colour is nearest the slide's median. Macenko: each tile's own stains mapped
to the fixed reference (training.experiment.normalizer_from_reference on --reference). Vahadane:
the slide's fitted stains mapped to the TCGA target, both from --vahadane (training.stain.load).

--data-root holds patches/tiling-v7/{index_B.csv,qc}; --store-root holds the tile stores
(patches/tiling-v7/<source>/<patient>/*.h5), and defaults to --data-root.

python scripts/paper_figures/macenko_examples.py --data-root "/Volumes/LaCie /GBM_MGMT" \
    --out macenko_examples.png
"""
import argparse
import io
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "data_prep")]

SITES = {"19": "TCGA site 19\n(pale)", "12": "TCGA site 12\n(dark)", "CPTAC": "CPTAC\n(typical)"}
RGB = ["mean_r", "mean_g", "mean_b"]


def accepted_tiles(root, slide):
    """The slide's stored tissue tiles that QC accepted, with their per-tile colour and focus."""
    tiles = pd.read_csv(root / slide.csv).merge(
        pd.read_csv(root / slide.decisions, usecols=["patch_id", "decision"]), on="patch_id")
    return tiles[(tiles["role"] == "tissue") & (tiles["stored"].astype(str) == "True")
                 & (tiles["decision"] == "accept")]


def slide_colours(data_root):
    """One row per slide with accepted tiles: its site and the median RGB of those tiles."""
    tiling = data_root / "patches" / "tiling-v7"
    index = pd.read_csv(tiling / "index_B.csv")
    slides = pd.concat([pd.read_csv(tiling / "qc" / name / "slides_B.csv")
                        for name in ("qc-v5", "qc-v5-cptac")], ignore_index=True)
    slides = slides.merge(index[["slide_id", "csv"]], on="slide_id")
    rows = []
    for slide in slides.itertuples():
        tiles = accepted_tiles(data_root, slide)
        if len(tiles):
            rows.append({"slide": slide, **tiles[RGB].median().to_dict()})
    table = pd.DataFrame(rows)
    table["site"] = [s.patient_id[5:7] if s.source == "TCGA" else "CPTAC" for s in table["slide"]]
    return table


def nearest(frame, columns, target):
    """The row of `frame` whose `columns` are nearest `target` (Euclidean)."""
    return frame.loc[((frame[columns] - np.asarray(target, float)) ** 2).sum(axis=1).idxmin()]


def pick_tile(data_root, store_root, table, site):
    """(slide row, tile row, RGB array) of the site's example tile."""
    mine = table[table["site"] == site]
    chosen = nearest(mine, RGB, mine[RGB].median())
    slide = chosen["slide"]
    tiles = accepted_tiles(data_root, slide)
    tiles = tiles[(tiles["mask_fraction"] >= 0.98)
                  & (tiles["laplacian_variance"] >= tiles["laplacian_variance"].median())]
    tile = nearest(tiles, RGB, chosen[RGB])
    with h5py.File(store_root / slide.h5) as store:
        data = store["tiles"][int(tile["h5_index"])].tobytes()
    return slide, tile, np.array(Image.open(io.BytesIO(data)).convert("RGB"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-root", required=True, help="folder with patches/tiling-v7 QC tables")
    parser.add_argument("--store-root", help="folder with the tile stores (default: --data-root)")
    parser.add_argument("--reference", default=str(REPO / "configs/macenko/cohort_tcga_start.npz"),
                        help="Macenko reference used in training")
    parser.add_argument("--vahadane", default=str(REPO / "configs/vahadane/ab_qc-v5_cap1000.npz"),
                        help="per-slide Vahadane stains used in training")
    parser.add_argument("--out", required=True, help="figure to write")
    args = parser.parse_args()
    data_root = Path(args.data_root).expanduser()
    store_root = Path(args.store_root).expanduser() if args.store_root else data_root

    # pylint: disable=import-outside-toplevel
    from training import stain
    from training.experiment import normalizer_from_reference
    macenko, _ = normalizer_from_reference(args.reference)
    table = slide_colours(data_root)
    picks = {site: pick_tile(data_root, store_root, table, site) for site in SITES}
    vahadane, _ = stain.load(args.vahadane, {slide.slide_id for slide, _, _ in picks.values()})

    plt.rcParams.update({"font.size": 9})
    figure, axes = plt.subplots(3, 3, figsize=(3.5, 4.0),
                                gridspec_kw={"wspace": 0.05, "hspace": 0.06})
    for column, (site, title) in enumerate(SITES.items()):
        slide, tile, rgb = picks[site]
        print(f"{site}: {slide.patient_id} {tile['patch_id']} "
              f"({(table['site'] == site).sum()} slides at site)")
        images = [rgb, macenko.transform(rgb.copy()),
                  vahadane.for_slide(slide.slide_id).transform(rgb.copy())]
        for row, image in enumerate(images):
            axis = axes[row, column]
            axis.imshow(image)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
        axes[0, column].set_title(title, fontsize=8, loc="center")
    axes[0, 0].set_ylabel("Original")
    axes[1, 0].set_ylabel("Macenko")
    axes[2, 0].set_ylabel("Vahadane")
    figure.savefig(args.out, dpi=400, bbox_inches="tight")


if __name__ == "__main__":
    main()
