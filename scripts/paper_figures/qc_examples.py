"""Figure 2: one example tile for each QC rule, with the filter, the tile's score and the outcome.

For each rule, the first tile in the qc-v5 review queues (TCGA, then CPTAC, in file order) whose
only reason is that rule (green ink: also GrandQC pen; very dark and glass: also blur) and whose
score is well past the cutoff. The reference and edge tiles come from the first slide in the
queue; the pale panel is the most stained 112 um patch of TCGA-19-1389, which yielded no tiles.

--data-root holds patches/tiling-v7/{index_B.csv,qc,grandqc}; --store-root holds the tile stores
(patches/tiling-v7/<source>/<patient>/*.h5) and the slides (raw/<source>/<patient>/*.svs).

python scripts/paper_figures/qc_examples.py --data-root ~/gbm-data --store-root "/Volumes/LaCie /GBM_MGMT" \
    --out qc_examples.png
"""
import argparse
import io
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import openslide  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

TILE_PX, TILE_UM = 224, 112.0
PALE_PATIENT = "TCGA-19-1389"


class Sources:
    """The QC tables and the tile stores and slides behind them."""

    def __init__(self, data_root, store_root):
        self.tiling = Path(data_root).expanduser() / "patches" / "tiling-v7"
        self.store = Path(store_root).expanduser()
        self.index = pd.read_csv(self.tiling / "index_B.csv")
        queues = [pd.read_csv(self.tiling / "qc" / name / "review_queue_B.csv")
                  for name in ("qc-v5", "qc-v5-cptac")]
        self.queue = pd.concat(queues, ignore_index=True).merge(
            self.index[["slide_id", "file_name", "h5", "csv"]], on="slide_id", how="left")
        self.queue["stored"] = self.queue["stored"].astype(str) == "True"
        self._grandqc = {}

    def grandqc(self, row):
        """GrandQC per-tile fractions of the row's tile."""
        key = (row.source, row.patient_id, row.slide_id)
        if key not in self._grandqc:
            path = self.tiling / "grandqc" / row.source / row.patient_id / f"{row.slide_id}_grandqc.csv"
            self._grandqc[key] = pd.read_csv(path).set_index("patch_id")
        return self._grandqc[key].loc[row.patch_id]

    def stored_tile(self, row):
        """The stored PNG tile of a row."""
        with h5py.File(self.store / row.h5) as store:
            data = store["tiles"][int(row.h5_index)].tobytes()
        return Image.open(io.BytesIO(data)).convert("RGB")

    def slide_tile(self, row):
        """Reread a tile from its slide at the recorded level-0 coordinates."""
        slide = openslide.OpenSlide(str(self.store / "raw" / row.source / row.patient_id / row.file_name))
        size = (int(row.x1 - row.x0), int(row.y1 - row.y0))
        region = slide.read_region((int(row.x0), int(row.y0)), 0, size).convert("RGB")
        return region.resize((TILE_PX, TILE_PX), Image.LANCZOS)

    def slide_table(self, slide_id):
        """The tiling table of one slide joined with its QC decisions."""
        meta = self.index[self.index["slide_id"] == slide_id].iloc[0]
        table = pd.read_csv(self.store / meta.csv)
        policy = "qc-v5" if meta.source == "TCGA" else "qc-v5-cptac"
        decisions = pd.read_csv(self.tiling / "qc" / policy / meta.source / meta.patient_id
                                / f"{slide_id}_decisions.csv")[["patch_id", "decision", "reasons"]]
        table = table.merge(decisions, on="patch_id")
        table["h5"], table["file_name"] = meta.h5, meta.file_name
        return table


def first_past(sources, mask, field, cutoff):
    """First queued tile of `mask` whose GrandQC `field` fraction exceeds `cutoff`."""
    for _, row in sources.queue[mask].iterrows():
        value = float(sources.grandqc(row)[field])
        if value > cutoff:
            return row, value
    raise ValueError(f"no tile with {field} > {cutoff}")


def pale_patch(store_root):
    """(the most saturated 112 um patch of the pale slide, its mean HSV saturation)."""
    path = next((Path(store_root).expanduser() / "raw" / "TCGA" / PALE_PATIENT).glob("*.svs"))
    slide = openslide.OpenSlide(str(path))
    width = round(TILE_PX * 0.5 / float(slide.properties["openslide.mpp-x"]))
    thumb = slide.get_thumbnail((2000, 2000))
    scale = slide.dimensions[0] / thumb.size[0]
    saturation = np.asarray(thumb.convert("HSV"))[..., 1].astype(float)
    k = max(1, round(width / scale))
    windows = np.lib.stride_tricks.sliding_window_view(saturation, (k, k))[::2, ::2].mean(axis=(2, 3))
    iy, ix = np.unravel_index(windows.argmax(), windows.shape)
    patch = slide.read_region((int(ix * 2 * scale), int(iy * 2 * scale)), 0, (width, width))
    patch = patch.convert("RGB").resize((TILE_PX, TILE_PX), Image.LANCZOS)
    return patch, float(np.asarray(patch.convert("HSV"))[..., 1].mean())


def panels(sources, store_root):
    """[(tile, title, filter, score, result)] in figure order."""
    q = sources.queue
    blur = q[(q.reasons == "blur") & q.stored & (q.laplacian_variance < 40)].iloc[0]
    oof, oof_value = first_past(sources, (q.reasons == "gq_oof") & q.stored, "oof", 0.9)
    pen, pen_value = first_past(sources, (q.reasons == "gq_pen") & q.stored, "pen", 0.9)
    green = q[(q.reasons == "green_ink;gq_pen") & q.stored & (q.green_fraction > 0.5)].iloc[0]
    dark = q[(q.reasons == "blur;very_dark") & q.stored].iloc[0]
    glass = q[(q.reasons == "glass;blur") & q.stored].iloc[0]
    dark_scores = sources.slide_table(dark.slide_id).set_index("patch_id").loc[dark.patch_id]
    first_slide = sources.slide_table(q.iloc[0].slide_id)
    accepted = first_slide[(first_slide.decision == "accept") & (first_slide.role == "tissue")
                           & first_slide.stored & (first_slide.glass_fraction < 0.02)]
    ref = accepted[(accepted.laplacian_variance > 1400) & (accepted.mean_value < 212)
                   & (accepted.mean_saturation < 100)].iloc[0]
    edge = first_slide[(first_slide.reasons == "edge")
                       & first_slide.glass_fraction.between(0.5, 0.7)].iloc[0]
    pale, pale_saturation = pale_patch(store_root)
    rgb = ", ".join(f"{float(dark_scores[c]):.0f}" for c in ("mean_r", "mean_g", "mean_b"))
    return [
        (sources.stored_tile(ref), "Accepted (reference)", "passes every rule",
         f"Laplacian variance {ref.laplacian_variance:,.0f}", "kept"),
        (sources.stored_tile(blur), "Blur", "Laplacian variance < 100",
         f"{blur.laplacian_variance:.0f}", "rejected"),
        (sources.stored_tile(oof), "Out of focus", "GrandQC out-of-focus > 0.5",
         f"{oof_value:.2f}", "review"),
        (sources.stored_tile(pen), "Pen ink", "GrandQC pen > 0.25", f"{pen_value:.2f}", "review"),
        (sources.stored_tile(green), "Green ink", "green-pixel fraction > 0.02",
         f"{green.green_fraction:.2f}", "review"),
        (sources.stored_tile(dark), "Very dark", "mean R, G and B all < 50", rgb,
         "rejected (also blur)"),
        (sources.stored_tile(glass), "Glass", "glass-pixel fraction > 0.9",
         f"{glass.glass_fraction:.2f}", "rejected"),
        (sources.slide_tile(edge), "Edge tile", "edge glass fraction ≥ 0.5",
         f"{edge.glass_fraction:.2f}", "review"),
        (pale, "Pale slide", "slide median saturation < 25",
         f"{pale_saturation:.0f}, no tissue tiles", "slide excluded"),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-root", required=True, help="folder with patches/tiling-v7 QC tables")
    parser.add_argument("--store-root", help="folder with the tile stores and raw slides "
                                             "(default: --data-root)")
    parser.add_argument("--out", required=True, help="figure to write")
    args = parser.parse_args()
    store_root = args.store_root or args.data_root
    sources = Sources(args.data_root, store_root)
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9})
    figure, axes = plt.subplots(3, 3, figsize=(6.5, 8.2))
    for axis, (tile, title, rule, score, result) in zip(axes.flat, panels(sources, store_root)):
        axis.imshow(np.asarray(tile))
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_linewidth(0.5)
            spine.set_color("0.6")
        axis.set_title(title, loc="left", pad=3)
        axis.text(0, -0.035, f"Filter: {rule}\nScore: {score}\nResult: {result}",
                  transform=axis.transAxes, va="top", ha="left", fontsize=8, linespacing=1.25)
    figure.subplots_adjust(hspace=0.42, wspace=0.08, left=0.01, right=0.99, top=0.97, bottom=0.085)
    figure.savefig(args.out, dpi=400, bbox_inches="tight")


if __name__ == "__main__":
    main()
