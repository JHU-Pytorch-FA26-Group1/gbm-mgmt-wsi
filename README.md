# gbm-mgmt-wsi

Predicting MGMT promoter methylation in IDH-wildtype glioblastoma from H&E whole-slide images.
TCGA-GBM is the training and cross-validation cohort; CPTAC-GBM is held out for external evaluation.

The report (`final_report.pdf`) found no detectable MGMT signal in H&E features: fine-tuned Swin V2-T and
ConvNeXt V2-T models, linear probes on seven frozen encoders and permutation tests on three scored at chance,
while the same features identified IDH status and the submitting hospital. "Reproducing the report" below
maps each table and figure to its command and log.

## Team

| Member | Role |
|---|---|
| Couger Jaramillo | Pathologist review, ConvNeXt V2-T model testing, experiments |
| Tian Liu | Data preparation, signal analysis, He et al. 2024 replication |
| David Carrillo | Training pipeline, Swin V2-T model testing, experiments |
| Carlos Rivas | Data preparation, power analysis |


## Reproducing the report

**1. Set up the environment.** From the repository folder:

```
conda env create -f environment.yml
conda activate gbm-mgmt
```

Model weights are downloaded from the Hugging Face Hub on first use. If the hub asks you to sign in or accept
a model's terms, run `huggingface-cli login`. Instead of activating the environment yourself, you can pass
`--create-env` to the script below: it creates `gbm-mgmt` if it is missing and runs every step with its
Python. Colab, version pins and model licences are under "Environment details".

**2. Rebuild the data.** `scripts/reproduce_data.sh` checks that the environment imports the pipeline's
packages, downloads the slides, runs the tiling pipeline with the frozen settings (tiling-v7, QC policies
qc-v5 and qc-v5-cptac) and writes the 1,000-tile package; `--extra` also builds the extra IDH-wildtype cohort
and the IDH-mutant control and joins the extra cohort to the main one. It needs about 190 GB for the slides
and the GrandQC masks in `<root>/external/grandqc/` (see "GrandQC artifact fractions"); `--dry-run` prints
every command first. `--root` and `--packages` can be any folders on a disk with about 200 GB free (not
inside a cloud-synced folder); `~/gbm-data` and `~/gbm-packages` below are only examples.

```
scripts/reproduce_data.sh --root ~/gbm-data --packages ~/gbm-packages --dry-run
scripts/reproduce_data.sh --root ~/gbm-data --packages ~/gbm-packages --workers 8 --extra
```

**3. Run the models and analyses.** Embeddings, probes, signal tests and power simulations run from the
packages with the commands in "Frozen-encoder analysis" (each embedding takes hours, on a GPU or Apple
Silicon). The fine-tuned models run with `python -m training.run train` (see "Training").

**4. Results and logs.** Every result below was produced from these packages. Logs are in `logs/`, one
folder per experiment.

| Report | What | Command | Log |
|---|---|---|---|
| 3.2–3.4, Table 3 | Masking, tiling, GrandQC, QC, export, packages | `scripts/run_pipeline.sh`, `package.py`, `combine.py` | `logs/preprocessing/` |
| 3.4, Figs 2–3 | QC example tiles; the two slides with no usable tiles | `scripts/paper_figures/qc_examples.py`, `excluded_slides.py` | figures only |
| 3.5, 3.7, 4.1, 4.2, Figs 4–7 | Stain, tile-cap, augmentation, freezing and learning-rate runs (Swin V2-T) | `python -m training.run train` | `logs/training/` (`INDEX.txt` lists every run) |
| 3.7 | JPEG Quality Experiments | `python -m training.run train` | `logs/JPEG_quality_log`|
| 3.7 | Bag size sweep (ConvNeXt V2-T, fold 0) | `python -m training.run train` (See "bag_size_experiment.ipynb") | `logs/bag_sweep_experiment_logs/` |
| 4.3 | Site Specific Experiments | `python -m training.run train` (See "convnext_v2_t_armA_vs_armB.ipynb") | `logs/ArmA_vs_ArmB_logs/`|
| 4.4 | Mixed Cohort Experiments | `python -m training.run train` (See "convnext_v2_t_mixed_80_10_10_ArmC.ipynb" & "convnext_v2_t_mixed_ArmD.ipynb") | `logs/ArmC_vs_Arm_D_logs/` |
| 3.5, 5.2.2 | Stain normalization & backbone comparisons (ConvNeXt V2 Macenko/Vahadane & ResNet50 Macenko) | `python -m training.run train` (See "MixedSite3Runs_CovNext2TinyMacenko_CovNext2TinyVahadane_ResnetPathologyPretrainingMacenko.ipynb") | `logs/Covnext2Macenko_Covnext2Vahadane_ResnetMacenko_logs/`|
| 5.1.2, Table 4 | He et al. replication: Swin V2-T tile model, H0-mini probes, leaky splits (original and 193-patient cohorts) | `configs/he2024.yaml`; `probe --folds-csv manifests/he2024_split_folds.csv` or `manifests/wt_extra/mgmt_he_folds.csv`, `--split tiles` / `--split slides` | `logs/training/he_style*/`, `logs/training/he_replication_colab/`, `logs/replication/` |
| 5.1.2, Figs 18–19 | Tumor-only vs all-tissue tiles, log-loss calibration | `alternative_models/mgmt_power_20261214/original/` (see its README) | `alternative_models/mgmt_power_20261214/results/observed_tcga/` |
| 5.2.1, Table 5 | Linear probes on seven frozen encoders | `experiments/frozen_features/embed_variants.py`, then `screen_ideas.py` and `screen_tiles.py` (commands in its README) | `logs/frozen_encoder_screen/` |
| 5.3, Table 6 | MGMT signal tests, IDH control, hospital accuracy | `embed`, `signal`, `probe` (see "Frozen-encoder analysis") | `logs/embedding/`, `logs/signal/`, `logs/probe/` |
| 5.4, Tables 7–8, Figs 15, 17 | MMD power simulations; smallest detectable shift at 149 patients | `alternative_models/mgmt_power_20261214/` (see its README) | `alternative_models/mgmt_power_20261214/results/` (`mde_tcga149/` for Fig 17) |
| 5.4, Table 9 | Observed shift along PC1, raw and within hospital | `scripts/paper_figures/hospital_shift.py` | `logs/signal/hospital_shift.csv` |
| 5.4, Fig 16 | Power for 0.1 and 0.2 SD shifts without hospital effects (149 patients, PC1) | `signal --part power --no-strata`, then `scripts/paper_figures/power_small.py` | `logs/power/` |
| — | Bag models retrained on the 193-patient cohort | `python -m training.run train` with `manifests/wt_extra/` folds and labels | `logs/training/abw_bag_models/` |

Table and figure numbers follow the report draft of December 15; each script in `scripts/paper_figures/`
documents its command and inputs at the top.


## Data

No image data is stored in this repository. Slides are downloaded from the public sources below.

| Cohort | Source | Patients | Slides | Size |
|---|---|---|---|---|
| TCGA-GBM | [GDC Data Portal](https://portal.gdc.cancer.gov/projects/TCGA-GBM) (diagnostic H&E SVS) | 151 | 320 | 149.9 GB |
| CPTAC-GBM | [TCIA PathDB](https://www.cancerimagingarchive.net/collection/cptac-gbm/) | 83 | 204 | 40.1 GB |

Two more TCGA-GBM cohorts were added later, each with its own manifest and pipeline wrapper (see "Extra
cohorts"): the IDH-wildtype patients missing from the team table, and an IDH-mutant control.

`manifests/collection_manifest.json` is the frozen slide list: one record per slide with patient ID,
slide ID, file name, download URL, byte size and, for TCGA, the GDC MD5. `download.py` refuses to run
unless this file's SHA-256 matches the hash pinned in the script, so everyone downloads the same slides.

## Environment details

Local setup is step 1 of "Reproducing the report". On Google Colab, use pip instead:

```
!pip install -r requirements.txt
```

conda and pip both install everything in `requirements.txt`, including TIAToolbox 2.1.3 for tiling and timm for
ConvNeXt V2-T and the frozen encoders. The libraries that
decode, resample or normalize pixels (NumPy, OpenCV, Pillow, h5py, scikit-image, OpenSlide's Python
binding) are pinned to the versions the pilot ran with, so every machine that trains from a package uses the
same code; every output also records the versions it was made with. TIAToolbox is large (it pulls in
PyTorch) and pins versions of NumPy and PyTorch. On Colab, if you only need to download
slides, `!pip install requests tqdm` is enough and leaves Colab's own packages alone.

Model weights are downloaded from the Hugging Face Hub on first use (`timm/convnextv2_tiny.fcmae_ft_in22k_in1k`,
`bioptimus/H0-mini`). If the hub asks you to sign in or accept a model's terms, run `huggingface-cli login`
first. H0-mini is CC BY-NC-ND 4.0 and the ConvNeXt V2 weights are CC BY-NC 4.0, so no embeddings or
checkpoints are stored in this repository.

## Downloading slides

The download is split by patient into two subsets, A and B, so two people can each download about
95 GB. All slides from a patient stay in the same subset. The split is deterministic (`data_prep/split.py`,
version `gbm-team-halves-v1`) and does not use MGMT labels. It is a work split only, not a train/test split.

| Subset | Patients | Slides | Size |
|---|---|---|---|
| A | 117 | 265 | 95.0 GB |
| B | 117 | 259 | 95.0 GB |

Check the selection first, then download:

```
python data_prep/download.py --root ~/gbm-data --subset B --dry-run
python data_prep/download.py --root ~/gbm-data --subset B
```

On Colab, mount Drive in a notebook cell first and flush it afterwards:

```
from google.colab import drive; drive.mount('/content/drive')
!python data_prep/download.py --root /content/drive/MyDrive/GBM_MGMT --subset A --minutes 600
drive.flush_and_unmount()
```

| Option | Meaning |
|---|---|
| `--root` | Data folder (required). `raw/`, `state/` and `manifests/` are created inside it. |
| `--subset {full,A,B}` | Full cohort or one team subset (required). |
| `--sources TCGA CPTAC` | Cohorts to download, in this order (default: both). |
| `--minutes N` | Stop after N minutes (default: run until done). |
| `--max-mb N` | Stop after downloading N MB in this run, e.g. for a short pilot. |
| `--dry-run` | Show the selection, progress and disk space, then exit. |
| `--register` | Verify slides already in `raw/` and write their receipts; download nothing (see below). |
| `--manifest`, `--log-dir` | Override the manifest and log locations. |

To stop, press Ctrl-C once. Rerunning the same command resumes from the last checkpoint and skips
verified slides.

### What the script checks

- **Every slide** must match its manifest size and have a TIFF/SVS header.
- **TCGA slides** must also match the GDC MD5. CPTAC does not publish checksums, so a SHA-256 is
  recorded at download time instead.
- **Partial downloads** are checkpointed every 64 MiB and on stop. A checkpoint is re-hashed before
  resuming, and a file that fails verification is kept as `.bad-*` and never marked complete.
- **The data folder** must not be inside a cloud-synced folder (Google Drive for desktop, iCloud
  Drive), and the disk must have room for the remaining download plus 10 GB.

### Registering slides you already have

Slides copied from elsewhere (another machine, a teammate's Drive) have no receipts, so `tile.py`
treats them as not downloaded. Put them at `raw/{TCGA,CPTAC}/<patient_id>/<file>.svs` and run:

```
python data_prep/download.py --root /path/to/data --subset A --register
```

Each file gets the same checks as a download (size, TIFF/SVS header, and the GDC MD5 for TCGA)
and, if it passes, the same receipt. CPTAC has no publisher checksum, so its SHA-256 is computed
and recorded with `publisher_md5_checked: false`; that hash detects later changes but does not prove
the copy matches the source. A file that fails is left in place and reported. Nothing is downloaded.

### Outputs

```
<root>/
  raw/{TCGA,CPTAC}/<patient_id>/<file>.svs   downloaded slides
  state/{TCGA,CPTAC}/<slide_id>.verified.json   verification receipt per slide
  state/progress_half_<X>.csv   per-slide status (progress.csv for --subset full)
  state/transfer_log_half_<X>.jsonl   one line per download attempt
  manifests/   frozen manifest and the A/B patient and slide lists
```

Each run also writes a log file to `logs/download_<subset>_<timestamp>.log`.

Exit codes: `0` every selected slide verified · `1` slides still pending or failed (rerun to retry)
· `2` setup or source-metadata problem · `130` interrupted with Ctrl-C.

## Processing pipeline

After download, each subset goes through these steps. `scripts/run_pipeline.sh` runs them in order with
one command and stops at the first step that fails:

| Step | Script | What it does |
|---|---|---|
| register | `download.py --register` | Optional: verify slides copied from elsewhere and write their receipts |
| masks | `tile.py --masks-only` | Optional: mask comparison panels for review; tiles nothing |
| tile | `tile.py` | Read, score and record every tissue tile; store the pixels of up to `max_tiles_per_slide` per slide |
| audit | `tile.py --audit` | Recheck every file, every stored tile's pixel hash and a sample of unstored tiles reread from the slide, and save the result |
| grandqc | `grandqc.py` | Per-tile GrandQC artifact fractions (fold, dark spot, pen, out of focus) from GrandQC masks |
| qc | `qc.py` | Apply `configs/qc_policy.yaml`: accept / review / reject per tissue tile |
| export | `export.py` | Apply human reviews and build `modeling_patches.csv` (needs a frozen policy) |

Then, outside the shell script: `package.py` copies an export and its model tiles into a portable folder,
and `combine.py` joins the packages of halves A and B (see "Packages for training").

```
scripts/run_pipeline.sh --root ~/gbm-data --subset B                 # tile, audit, grandqc, qc, export
scripts/run_pipeline.sh --root ~/gbm-data --subset B --steps masks --workers 8
scripts/run_pipeline.sh --root /workspace/GBM_MGMT --subset A --steps register,tile,audit,qc
scripts/run_pipeline.sh --help
```

It uses the active Python environment (activate `gbm-mgmt` first), passes the failing step's exit code
through (`1` some slides or patients unfinished, `2` setup problem, `130` interrupted), and each step writes
its own log to `logs/`. `--dry-run` prints the commands without running them. If some slides have no
GrandQC mask yet, the grandqc step exits `1` and the script stops there; run `--steps qc,export` to go on
(those slides' patients are then blocked in the export).

The code is split by job, with dependencies in one direction:

```
common.py   config checks, file writes and hashes, patch IDs, output paths, fold map
slides.py   slide opening, tissue mask, tile grid, tile roles, scores, cap sample (TIAToolbox)
tile.py     extraction command line: tiling, --masks-only, --audit
grandqc.py  GrandQC masks -> per-tile artifact fractions
qc.py       QC policy -> decisions
review.py   human review records (patch, region, slide sign-off)
export.py   modeling list with per-patient accounting
package.py  portable copy of an export with exactly its model tiles
combine.py  join packages (halves A and B) into one model input
loader.py   for training code: read tiles, patient bags, Macenko per fold (not used by tiling)
```

## Tiling slides into patches

`data_prep/tile.py` cuts each downloaded slide into tissue tiles. The tile grid and tile reads are
TIAToolbox's `SlidingWindowPatchExtractor`; the mask, roles and scores are in `slides.py`. It reads, scores
and records **every** tissue tile, stores the pixels of all of them or of a seeded sample per slide
(`max_tiles_per_slide`), and makes no quality decisions: those come from `configs/qc_policy.yaml`, so
changing a QC cutoff never means re-tiling. The same tile cache feeds every model.

The settings live in `configs/tiling.yaml`:

| Setting | Value | Meaning |
|---|---|---|
| `tile_px`, `target_mpp` | 224, 0.5 | Every tile is 224 × 224 px at exactly 0.5 µm/px (112 µm). The grid has no overlap (stride = 224 px) and uses only complete windows: no padded tiles at the right and bottom margins. |
| `max_upsample_pct` | 1.0 | A slide coarser than 0.5 µm/px is enlarged when read; more than 1% fails the slide. The coarsest TCGA slides (0.504 µm/px) need 0.8%. This is an engineering tolerance, not a validated image-quality cutoff. |
| `mask_mpp` | 8.0 | The tissue mask is computed on a thumbnail at 8 µm/px. |
| `mask_method` | saturation_multiotsu | Tissue is colored and background is white or gray, so the mask thresholds the HSV saturation channel (median-blurred, `mask_median_px`) using the lower cut of a three-class Otsu, so pale tissue counts as tissue, then closes small gaps (`mask_close_px`, 0 = off). `saturation_otsu` is the two-class version for comparison; `otsu_gray` uses TIAToolbox's grayscale `OtsuTissueMasker`. |
| `mask_min_saturation` | 8 | The mask threshold is never below 8 (0 = no floor). On very faintly stained slides the three-class cut falls inside the background noise (as low as 2) and the mask would cover the glass. Each slide records whether the floor was applied. |
| `min_tissue_fraction` | 0.5 | A grid tile is tissue if more than half of it is masked (or all of it), the same rule as TIAToolbox's `min_mask_ratio`. |
| `max_tiles_per_slide`, `seed` | 5508, 0 | Store pixels for at most this many tissue tiles per slide (`null` = all). 5,508 is the median number of tissue tiles per slide in subset B: about 100 GB for subset B, against about 230 GB for every tile. Above the cap, a random sample is drawn with a per-slide seed (hash of `seed` and the slide ID), so reruns and other machines store the same tiles. Every tissue tile is still read, scored, recorded and given a QC decision, and any tile not stored can be reread exactly from the slide. |
| `glass_*`, `near_white_value`, `near_black_value`, `dark_value`, `green_*` | | Score definitions: a glass pixel has saturation < 8 and brightness > 200; near-white / near-black pixels have every channel ≥ 250 / ≤ 5; a dark pixel has brightness < 60; a green pixel has hue 35–85 and saturation > 60 (OpenCV units). |
| `png_compress_level` | 6 | Tiles are stored as PNG, which is lossless at every level; the level only trades speed for file size. Level 1 makes files about 45% larger on Apple Silicon Macs. |

Tiles are resampled with TIAToolbox's default interpolation: area averaging when shrinking (the 40×
slides), cubic when enlarging. Every setting is checked for type and range before any slide is
processed, and a bad value stops the run with exit code 2.

Outputs go to `patches/<version>/` (here `patches/tiling-v7/`), so a new config version never
overwrites an old one. Change any setting, or `CODE_VERSION` in `common.py`, and you must bump `version`:
`tile.py` refuses to add slides to a folder that already holds slides from another config or code.

```
python data_prep/tile.py --root ~/gbm-data --subset B --dry-run
python data_prep/tile.py --root ~/gbm-data --subset B --masks-only --slides C3N-02786-23
python data_prep/tile.py --root ~/gbm-data --subset B --slides C3N-02786-23
python data_prep/tile.py --root ~/gbm-data --subset B
python data_prep/tile.py --root ~/gbm-data --subset B --audit
```

| Option | Meaning |
|---|---|
| `--root`, `--subset` | Same as download.py (required). Only downloaded and verified (or registered) slides are tiled. |
| `--slides ID ...` | Only these slides, by full slide ID or file-name prefix (for a pilot). A name that matches no slide in the subset stops the run (exit 2). For TCGA the slide ID is the full UUID; the file name starts with `TCGA-`. |
| `--workers N` | Slides processed in parallel. Default: CPUs allocated to this container (its cgroup CPU quota, not the host's CPU count) minus one. Each worker uses one numerical thread. Benchmark a few slides before raising it. |
| `--masks-only` | Compare masks without tiling: see below. |
| `--audit` | Recheck tiled slides: see below. |
| `--reread N` | With `--audit`: unstored tiles per slide to reread from the slide (default 5; 0 = none). |
| `--check-sources` | With `--audit`: also rehash every slide file against its download receipt (reads every slide in full). |
| `--sources`, `--config`, `--manifest`, `--log-dir`, `--dry-run` | As in download.py. |

Ctrl-C stops the run; finished slides are kept and the next run continues with the rest. On a rerun,
a slide is skipped only if its receipt matches the current config and `CODE_VERSION`, its `.h5` and
`_patches.csv` files have the sizes recorded in the receipt, and its QC image exists. Otherwise it is
tiled again.

### Comparing tissue masks (`--masks-only`)

For the mask pilot, `--masks-only` saves a 2 × 2 panel per slide in
`patches/<version>/mask_review/{source}/<file name>.png`: the thumbnail, then the mask outline from a
two-class saturation Otsu, a three-class Otsu without the floor, and a three-class Otsu with the config's
floor. All three use the same thumbnail, median blur and closing, so the panels differ only in the number of
Otsu classes and the floor. Each panel shows its cut, masked fraction and number of tissue tiles, and
`mask_review_<subset>.csv` lists the same numbers. Nothing is tiled. Review pale regions, tissue edges,
small islands and background on these panels before choosing the production rule; a larger mask alone is
not better.

### Checking the outputs (`--audit`)

The rerun check only compares file sizes. `--audit` recomputes each slide's `.h5` and `_patches.csv`
SHA-256 against its receipt, decodes every stored PNG and compares the hash of its pixels with the
hash recorded when the tile was read from the slide. Tiles that were not stored (edge tiles, tissue tiles
beyond the cap) reach the model only by rereading, so it also rereads a seeded sample of them per slide
(`--reread`, default 5) and checks their recorded hashes; this needs the slides. It also checks each slide's
mask and QC image against the hashes in its receipt, and with `--check-sources` rehashes the slide files
against their download receipts. The result is saved as
`state/tiling/<version>/audit_<subset>_<timestamp>.json`, with the config hash and code version.
Exit code 1 means a mismatch or a selected slide that is not tiled. `export.py` only uses slides whose
latest audit passed after they were tiled.

### Tiling outputs

```
<root>/
  patches/<version>/{TCGA,CPTAC}/<patient_id>/<slide_id>.h5            stored tiles for one slide
  patches/<version>/{TCGA,CPTAC}/<patient_id>/<slide_id>_patches.csv   one row per grid tile touching the mask
  patches/<version>/{TCGA,CPTAC}/<patient_id>/<slide_id>_qc.png        thumbnail: tissue outline (green), sample of tiles (blue)
  patches/<version>/{TCGA,CPTAC}/<patient_id>/<slide_id>_mask.png      the tissue mask
  patches/<version>/index_<subset>.csv                                  one row per tiled slide
  patches/<version>/mask_review/                                        --masks-only panels and CSV
  state/tiling/<version>/{TCGA,CPTAC}/<slide_id>.json                   receipt: config hash, counts, file hashes
  state/tiling/<version>/audit_<subset>_<timestamp>.json                --audit results
```

Every grid position touching the mask is read and scored. **Tissue** tiles are stored (all of them, or the
seeded sample of `max_tiles_per_slide`); **edge** tiles (touching the mask, but not more than half tissue)
and tissue tiles outside the sample are scored but not stored, and can be reread from their coordinates.
**Background** tiles are only recorded in the `.h5` grid arrays.

Each `.h5` file holds, for the stored tissue tiles in grid order:

- `tiles`: PNG bytes, one per tile (224 × 224 RGB, lossless)
- `pixel_sha256`: SHA-256 of each tile's decoded RGB pixels, recorded when it was read
- `coords`: top-left x, y of each tile at 0.5 µm/px. These are TIAToolbox `coord_space="resolution"`
  coordinates: `wsi.read_rect((x, y), (224, 224), 0.5, "mpp", coord_space="resolution")` reads the
  same tile again.
- `coords_level0`: top-left of the full-resolution region TIAToolbox read for each tile
- `grid_index`: each tile's position in the full grid

and, for every grid position: `grid_coords`, `grid_role` (0 background, 1 edge, 2 tissue),
`grid_h5_index` (row in `tiles`, or -1 if not stored) and `grid_mask_fraction`. Its attributes record the
slide's own µm/px and the upsampling applied, the tile geometry, tile counts, the mask threshold used
(`mask_threshold`), the Otsu cut before the floor (`mask_otsu_threshold`), whether the floor was applied
(`mask_floor_applied`), the score fields, the full config and the library versions, including the native
OpenSlide library.

`_patches.csv` has one row per tissue or edge tile: patch ID, role, `stored`, `h5_index` (row in the `.h5`,
blank if not stored), grid index, coordinates at 0.5 µm/px and full resolution, mask fraction, the scores
(mean RGB, grayscale median, mean saturation and brightness, Laplacian variance, and the near-white,
near-black, glass, dark and green fractions) and the pixel hash. Patch IDs
(`<source>_<16 hex of SHA-256(slide_id)>_<x>_<y>`), column names and shared score definitions match the
team's `gbm_patching.py`, so results can be compared at matched coordinates.

A slide with no tissue tiles is still written with zero tiles and logged as a warning, so it shows up
in the index with `n_tissue_tiles` 0 and is not retried on every run. The index and receipts give
`n_tissue_tiles` (all tissue tiles) and `n_stored_tiles` (tiles with pixels in the `.h5`).

Exit codes: `0` every selected slide tiled (or audited clean) · `1` slides failed, not yet downloaded,
or failed the audit · `2` setup or config problem · `130` interrupted with Ctrl-C.

## Tile QC decisions

`data_prep/qc.py` applies `configs/qc_policy.yaml` to the scores in each slide's `_patches.csv` and
gives every tissue and edge tile a decision, stored or not. Any reject reason outranks review. Edge tiles
(touching the mask, not more than half tissue) pass automatically only when no rule rejects or reviews
them and they meet all three `edge_accept_*` cutoffs (reason `edge_accepted`): little glass, in focus, few
dark pixels. The rest go to review with reason `edge`, so a reviewer can reinstate interpretable tissue with
a patch review. Nobody has to review every edge tile; unreviewed ones simply stay out of the model.

By default one policy serves every fold and both cohorts (TCGA and CPTAC), so a single QC run and a single
export feed all five folds. The team can instead give each cohort its own policy (see "One policy per
cohort" below).

| Setting | Value | Meaning |
|---|---|---|
| `sources` | [TCGA, CPTAC] | The cohorts this policy decides. `qc.py` skips other cohorts' slides. |
| `max_glass_fraction` | 0.9 | **Reject** a tile whose glass fraction is above 0.9. |
| `blank_fraction` | 0.99 | **Reject** a tile that is at least 99% near-white or near-black. |
| `blur_reject_below` | 100 | **Reject** a tile whose blur score (Laplacian variance) is below this: out of focus. A frozen policy must set it. |
| `blur_review_below` | null | **Review** a tile whose blur score is below this but not rejected (a band of possible mild blur). Off: the review band for focus is planned from GrandQC's out-of-focus class. With both cutoffs unset, a tile scoring exactly 0 (flat) still goes to review. |
| `dark_mean_rgb` | 50 | **Review** a tile whose mean R, G and B are all below 50. |
| `glass_review_above` | null | **Review** a tile whose glass fraction is above this (but not above `max_glass_fraction`). |
| `pale_review_below`, `pale_value_above` | null, 180 | **Review** a pale, washed-out tile: mean saturation below the first and mean brightness above the second. |
| `dark_fraction_review_above`, `green_fraction_review_above` | null, 0.02 | **Review** a tile with more dark pixels (folds, debris, ink) or green pixels (marker ink) than this. |
| `edge_accept_glass_below`, `edge_accept_blur_above`, `edge_accept_dark_below` | 0.5, 100, 0.2 | **Accept** an edge tile that no other rule rejects or reviews when its glass fraction is below 0.5, its blur score is at least 100 and its dark-pixel fraction is below 0.2. Set all three or none (null: every edge tile goes to review). |
| `pale_slide_saturation_below` | 25 | **Flag** a slide whose median tissue-tile mean saturation is below this (`pale` in `slide_flags`), for a sign-off decision. null turns the flag off. |
| `grandqc` | true | Use the GrandQC fractions from `grandqc.py` (below). A slide without current GrandQC data gets no decisions, so export blocks its patient. `false`: the GrandQC settings are ignored. |
| `grandqc_min_assessed` | 0.5 | A tile with less of its area assessed by GrandQC (label 0 = no call) skips the GrandQC rules; an edge tile is then not auto-accepted (`grandqc_unassessed`). Required with `grandqc`. |
| `oof_review_above` | 0.5 | **Review** a tile more than half out of focus per GrandQC (`gq_oof`). This is the focus review band; blur below `blur_reject_below` is still rejected first. |
| `pen_slides`, `pen_tile_review_above` | 12 slide IDs, 0.25 | On the slides listed in `pen_slides` only, **review** a tile more than 25% pen (`gq_pen`). GrandQC's pen class also fires on strongly stained or dense tissue, so the list holds the slides whose marker (or other overlay) was confirmed by eye among GrandQC's candidates (pen on more than 1% of the slide; `review_qc.ipynb` shows them). A non-empty list and the cutoff are set together; `qc.py` and `export.py` refuse IDs that are not slides of the policy's cohorts. CPTAC's list is empty. |
| `fold_review_above`, `darkspot_review_above` | null, null | **Review** a tile with more GrandQC fold or dark spot than this (`gq_fold`, `gq_darkspot`; dark spot is skipped on pale slides). Off until spot-checked. |
| `edge_accept_artifact_below` | 0.25 | With GrandQC, an edge tile is auto-accepted only if its fold, dark spot and out-of-focus fractions are each at or below this. |
| `frozen`, `reviewer`, `notes` | false, "", "" | Set `frozen: true`, who approved the values and how they were chosen, once the team agrees them. `export.py` only builds a modeling list from a frozen policy. |
| `calibration_patients` | [] | Patients whose tiles were viewed to choose the cutoffs: patients of the policy's `sources` in the fold map (any fold, either cohort). A record only: no patient is held out for it (`qc_calibration` in `patient_index.csv`). Required when frozen. |
| `require_signoff` | false | `true`: `export.py` blocks every slide without a sign-off (approve or exclude), and with it the slide's patient. |

`null` turns an optional review rule off. Use `review_qc.ipynb` to inspect accepted and flagged TCGA
tiles, including pale and low-texture tissue, and to record MGMT-blind reviewer observations. Compare retention by slide and patient and
save the reviewed patients and threshold rationale in the policy. A missing, malformed, nonfinite,
or out-of-range QC score produces an `invalid_score` rejection. Re-audit the affected tile if needed.

Calibration and leakage: the patients whose tiles were viewed to set the cutoffs can sit in any fold,
so for the folds where they are validation patients a few label-free looks at their tiles shaped the
policy. The team accepted this small leak in exchange for one policy, rather than a policy (and a full
QC run, export and package) per fold. List every viewed patient in `calibration_patients`, and freeze the
policy before any training. Apply the same frozen policy to A and B and both model backbones. QC and export record the
fold-map hash. Existing tiles and stored scores can be reused. Bump the policy version whenever the
settings change; `qc.py` refuses to write a different policy into a folder that holds a frozen one.

One policy per cohort: to give CPTAC its own policy (for example because its stain colors differ), set
`sources: [TCGA]` in the TCGA policy and write a CPTAC policy with `sources: [CPTAC]` and its own
`version`. List the CPTAC patients whose tiles or thumbnails were viewed to set its rules (in
`review_qc.ipynb`, `COHORT = "CPTAC"`) in its `calibration_patients`. As for TCGA, the list is a record:
`export.py` keeps those patients in the modeling list and marks them (`qc_calibration` in
`patient_index.csv`), so the external result can be reported with and without them. Run `qc.py` once per policy and pass both to `export.py`:

```
python data_prep/qc.py --root ~/gbm-data --subset B
python data_prep/qc.py --root ~/gbm-data --subset B --policy configs/qc_policy_cptac.yaml   # one per cohort
python data_prep/export.py --root ~/gbm-data --subset B \
    --policy configs/qc_policy.yaml configs/qc_policy_cptac.yaml
scripts/run_pipeline.sh --root ~/gbm-data --subset B --steps qc,export \
    --policy configs/qc_policy.yaml --policy configs/qc_policy_cptac.yaml
```

It writes to `patches/<tiling version>/qc/<policy version>/`: `{source}/{patient_id}/{slide_id}_decisions.csv`
(patch ID, role, `stored`, `h5_index`, grid index, coordinates, decision, reasons; one row per tissue or
edge tile), `slides_<subset>.csv` (tissue decision counts and reasons per slide, edge counts separately, the median
tissue-tile saturation, whether the mask floor was applied, and `slide_flags`: `pale`, `no_tissue` and
`mask_floor`, slides that need a sign-off decision, also listed in the log),
`review_queue_<subset>.csv` (every tissue tile sent to review or rejected, review first, with patch ID,
coordinates and key scores: the reviewer's work list; edge tiles are left out of it) and
`policy_<subset>.json` (the policy, its hash and the tiling index it was applied to).

### GrandQC artifact fractions (`grandqc.py`)

[GrandQC](https://github.com/cpath-ukk/grandqc) labels every pixel of a slide at 1.0 µm/px: 1 tissue, 2
fold, 3 dark spot, 4 pen, 5 edge/air bubble, 6 out of focus, 7 background, 0 no call. The released TCGA
masks (Zenodo record 14041578, CC BY-NC-SA) come as `GBM.tar` with `mask_qc/<file name>.svs_mask.png`;
extract it and put the PNGs in `<data>/external/grandqc/TCGA/`. Masks made for CPTAC with the same GrandQC
model and resolution go in `<data>/external/grandqc/CPTAC/`, named `<file name>_mask.png`.
For CPTAC mask generation, use the [Run:ai GrandQC guide](GrandQC_CPTAC_RunAI_README.md)
and its 10× artifact checkpoint, `GrandQC_MPP1.pth`.

```
tar -xf external/grandqc/GBM.tar -C external/grandqc && mv external/grandqc/GBM/mask_qc external/grandqc/TCGA
python data_prep/grandqc.py --root ~/gbm-data --subset B
```

For each tiled slide it checks that the mask matches the slide's size at 1.0 µm/px (within 1%), then
writes the fraction of every tissue and edge tile's footprint in each class, plus `assessed` (the fraction
with a call), to `patches/<tiling version>/grandqc/<source>/<patient_id>/<slide_id>_grandqc.csv`. A receipt
beside it records the mask's SHA-256, the slide geometry, the tiling CSV it came from and the slide's pen
fraction; `grandqc_<subset>.csv` lists every slide's status (ok, missing, failed). A slide is redone only
when its mask or tiling CSV changed. Masks are large (one TCGA mask is about 580 million pixels), so keep
`--workers` at 1 unless the machine has memory to spare. Exit codes: `0` all slides done, `1` some
missing a mask or failed, `2` setup problem.

`qc.py` then adds the GrandQC rules above. A slide without current GrandQC data (no mask yet, a failed
mask, or a tiling CSV changed since) gets no decisions and is listed in the QC receipt; `export.py`
blocks its patient with that reason, so the export stays partial until the mask exists. The QC receipt
also lists the GrandQC files used, and export's stale check covers them. Tiling a cohort only once its
masks exist (`tile.py --sources TCGA`) keeps its slides out of the index until then.

## Human review

`data_prep/review.py` keeps review records apart from the tiling outputs, as CSVs under
`<root>/review/<tiling version>/`. Use the notebook's "Recording reviews" cell or call it from Python:

```python
import review
review.append_patch_review(ROOT, "tiling-v7", patch_id, "reject", "Couger", "fold")
review.append_region(ROOT, "tiling-v7", "TCGA", slide_id, (x0, y0, x1, y1), "reject", "Couger", "pen")
review.sign_off_slide(ROOT, "tiling-v7", "TCGA", slide_id, "approve", "Couger", mask=True, focus=True)
review.sign_off_slide(ROOT, "tiling-v7", "TCGA", slide_id, "exclude", "Couger", notes="almost unstained")
```

- **Patch review:** accept, reject or review one tile, with a defect type. Accepting an edge tile reinstates it.
- **Artifact region:** a level-0 box around a technical artifact; every tissue tile it touches is rejected
  (or sent to review).
- **Slide sign-off:** approve a slide, recording what was checked, or exclude it with a reason. Sign-off is
  required for every slide only when the policy sets `require_signoff: true`; otherwise it records which
  slides a person reviewed (for example the flagged ones plus a random sample). An excluded slide counts as
  accounted for, so its patient is not blocked.

Records are only ever appended; the latest record for a tile or slide wins. `export.py` applies them on
top of the QC decision in this order: QC decision → artifact region → patch review → slide exclusion.
Defect types are technical damage only (fold, tear, bubble, pen, scanner stripe, ...): necrosis,
hemorrhage, microvascular proliferation and low cellularity are tissue, not defects. Keep MGMT labels out
of review.

## Export: the model input

`data_prep/export.py` builds `modeling_patches.csv`, the only list the model should read:

```
python data_prep/export.py --root ~/gbm-data --subset B
```

A tile is included only if:

- its slide was tiled with the current config, and the latest `--audit` covering it passed after tiling;
- the QC policy for its cohort is frozen, its calibration patients are patients of that policy's cohorts in the fold map, and `qc.py` applied it with the same fold map and tiling index. Each cohort in the subset must be covered by exactly one of the `--policy` files;
- after reviews, its decision is accept (review cases and excluded slides stay out; an edge tile if QC's
  `edge_accept_*` cutoffs or a reviewer accepted it);
- it is within its slide's cap (below);
- its patient is in the shared fold map (`manifests/patient_folds.csv`) and every one of the patient's
  slides in the subset is accounted for: exported, or excluded at sign-off (and, with `require_signoff`,
  every exported slide is approved at sign-off).

Accounting is per patient: a patient with a missing, failed or unaudited slide is listed as blocked, with
the reason, without blocking anyone else. A patient whose accepted tiles are all gone is listed as an
empty bag. One modeling list serves every fold: the loader assigns patient roles for whichever fold is run.

Each slide contributes at most `max_tiles_per_slide` (5508) accepted tiles, filled in this order and
recorded in the `fill` column: accepted stored tissue tiles (`stored`), then accepted tissue tiles that
were not stored (`tissue`), then accepted edge tiles (`edge`). Within the last two the order is fixed (by
the SHA-256 of slide and patch ID), so every run selects the same tiles. Rejected stored tiles thus make
room for other tissue before any edge tile is used. Accepted tiles left over are counted
(`accepted_over_cap`). Tiles not stored at tiling have `stored` False until `package.py` stores them. The
export is
**complete** when no patient is blocked; `export_settings.json` records it, and `package.py`, `combine.py`
and the loader refuse an incomplete export unless a partial one is asked for (a preview).

It writes `patches/<tiling version>/export/<policy version>/<subset>_<UTC time>/` (with one policy per cohort
the folder is named after both, e.g. `qc-v2+qc-cptac-v1`): `modeling_patches.csv`
(one row per tile: patient, slide, fold, patch ID, coordinates, `stored`, `.h5` and row, slide path,
pixel hash, and what decided it), `patient_index.csv` (expected, exported and excluded slides, decision
counts for tissue and edge tiles, model tiles by fill tier, `accepted_over_cap`, empty bag,
`qc_calibration`, blocked reasons), `slide_status.csv` and
`export_settings.json` (each policy with the cohorts it covers, and the hashes of every input: review files, audits, the QC record, the
fold map and the modeling list, with paths relative to the data folder so they check on another machine).
Exit code `1` means some patients are blocked (the outputs are still written); `2` means a setup problem
such as an unfrozen policy.

An export is tied to its inputs: `loader.load_modeling` refuses it once any recorded input has changed or a
review or audit file has been added since (for example a new review record). Rerun `export.py` after
recording reviews.

`manifests/patient_folds.csv` is the shared fold map for all 234 patients: the 151 TCGA patients in five
folds (MGMT-stratified, seed 42) and the 83 CPTAC patients marked `external`.
Both subsets and both backbones use the same map.

`manifests/patient_labels.csv` holds the MGMT status of the same 234 patients (`source`, `patient_id`,
`mgmt_status`: `Methylated` or `Unmethylated`), in the same order as the fold map: 64 methylated and 87
unmethylated TCGA patients, 32 and 51 for CPTAC. It was built from `TCGA_HnE_MGMT_IDHWT.csv` and
`CPTAC_HnE_MGMT_IDHWT.csv` in the team's `GBM_MGMT` Google Drive folder (column `mgmt_status`), and its patient
IDs match the fold map exactly. Tiling, QC and export do not read it; only training and evaluation do.

## Packages for training

Training runs on several machines, so it reads from a **package**: a portable copy of one export with
exactly its model tiles, built on the processing machine:

```
python data_prep/package.py --root <root> --export <root>/patches/tiling-v7/export/qc-v2/B_<time> --out ~/packages/B_qc-v2
python data_prep/combine.py --parts A=~/packages/A_qc-v2 B=~/packages/B_qc-v2 --out ~/packages/AB_qc-v2
```

- `package.py` refuses a stale export (an input changed since) or an incomplete one (blocked patients;
  `--allow-partial` for a preview). It copies each model tile's PNG bytes unchanged into one `.h5` per slide
  under `tiles/`, reads any model tile that was not stored (an edge tile, or a tissue tile that filled the
cap) from its slide, checks
  every tile against its recorded pixel hash, and writes `package_manifest.json` with the SHA-256 and size
  of every file, the settings and the library versions. The output folder must be new.
- `combine.py` joins packages made with the same tiling config, code version, QC policy and fold map, with
  no patient in two parts. It is complete when every part is complete and together they account for all
  234 patients; otherwise it is refused unless `--allow-partial`. It copies no tiles: its rows point at
  each part's folder (relative paths), so keep the parts next to the combined folder, for example all in
  one `packages/` folder.
- `package.py --max-tiles-per-patient N --stored-only` writes a slim package: at most N stored tiles per
  patient, a seeded draw spread over the patient's slides. With `--package` instead of `--export` it slims an
  existing package. The frozen-encoder analysis and the expanded-cohort runs read 1,000-tile packages
  (`AB_qc-v5_cap1000`, `ABW_qc-v5_cap1000`):

  ```
  python data_prep/package.py --package <full package> --out <new folder> --max-tiles-per-patient 1000 --stored-only
  ```

Store packages on OneDrive (or any shared drive) and copy them to local disk on the training machine:
reading thousands of random tiles per epoch through a sync client is slow. After copying, run
`loader.verify_package(FOLDER)` once to rehash every file. Training then needs only the package, h5py,
Pillow, NumPy and pandas: no slides and no OpenSlide.

## Reading tiles for training

`data_prep/loader.py` is for the training code; tiling never uses it.

```python
import loader
tiles = loader.with_roles(loader.load_modeling(FOLDER), fold=0)   # role: train, validation, external
reader = loader.TileReader(FOLDER)        # one per data-loader worker process
bag = loader.training_sample(tiles, patient_id, epoch)          # 64 tiles for this patient and epoch
images = reader.read_bag(bag)
for chunk in loader.evaluation_batches(tiles, patient_id, 64):  # every tile once, for evaluation
    images = reader.read_bag(chunk)

normalizer, record = loader.fit_fold_normalizer(FOLDER, 0, reference_patch_id, reader)
rgb = loader.normalize_tile(normalizer, rgb, patch_id, "logs/macenko_failures_fold0.csv")
```

`FOLDER` is a package or a combined folder (or, on the processing machine, an export folder). The
calls are the same for all three.

- **Training bags:** `training_sample` draws `count` tiles (default 64) for one training patient and epoch,
  round robin over the patient's slides and, within a slide, over 8 × 8-tile spatial blocks, so a bag
  covers the whole tissue rather than one region. The draw depends only on the seed, the epoch and the
  patient, so both backbones get the same tile IDs. A patient with fewer tiles gets all of them, then
  the rest again with replacement. It refuses a patient who is not a training patient for the fold.
- **Evaluation:** `evaluation_batches` yields every tile of a patient exactly once, in a fixed order.

`load_modeling` first checks the folder: for an export, that nothing it recorded has changed
(`loader.stale_inputs` lists what did); for a package or combination, the modeling list's hash and every
file's size (`loader.verify_package` rehashes everything); and that it is complete, unless
`allow_partial=True`. Every read checks the tile's pixel hash against the one recorded at tiling.
`TileReader` keeps at most 16 files open (least recently used). Each process should create its own
`TileReader`: HDF5 and slide handles are not shared across processes.

Macenko stain normalization happens here, at training time, not in tiling: its reference has to come from
each fold's own training patients, and the cache stays a single set of raw tiles. `fit_fold_normalizer`
only accepts a reference tile from a TCGA training patient of that fold in the exported list; save the
returned `record` with the model run. Normalize each tile before augmentation and tensor normalization,
with the same fold reference for training, validation and CPTAC tiles. `normalize_tile` logs a failed
transform and raises: a raw tile is never passed on as if it had been normalized.

## Training

`training/` trains and evaluates one backbone on one validation fold of TCGA from a package (see "Packages for training"). Copy the package to local disk first with `scripts/fetch_package.sh`, then:

```
python -m training.run verify --package data/packages/B_qc-v5
python -m training.run train --backbone swin_v2_t --fold 0 --set tiles_per_bag=8
```

Settings are in `configs/train.yaml`; `configs/backbones/<backbone>.yaml` overrides any of them for one model, and `--set key=value` overrides both for one run. Every key is required, and a comment in the file says where each value comes from (the proposal, the course, the team, or `start` for a starting point to tune). `num_workers` sets the worker processes that read and normalize tiles, for training bags and for scoring; scores are the same with any value. A run writes `metrics.csv` (losses per epoch, seconds spent training and validating, peak CUDA memory when the device is CUDA), `model.pt` (the best epoch's weights, rewritten each time an epoch sets a new best so a crash keeps the best so far; its SHA-256 is in the record), `predictions.csv` and `run_record.json` (including the run's total seconds) into `data/runs/<backbone>_fold<N>_<time>/`; a run with `smoke_train_on_validation=true` trains on its validation patients to show the pipeline runs, and its record says it is not valid for results. `notebooks/experiments.ipynb` launches runs from a table of overrides, then plots the loss and tabulates AUROC; it holds no training logic.

`python -m training.run references` prints a provisional Macenko reference tile for each fold (a seeded random draw, not screened by eye) as lines to paste into `macenko_reference_patch_ids` in `configs/train.yaml`. The team decided on one static reference for all data instead: `python -m training.run cohort-reference --package FOLDER --out configs/macenko/NAME.npz` builds it (up to 100 seeded tiles per patient, TIAToolbox's own Macenko extractor, the median stain matrix and the 99th percentile concentrations; `--sources TCGA CPTAC` to include CPTAC) and writes a JSON beside it, and `macenko_reference_file` in `configs/train.yaml` points every run, including the final fit, at that file. Set it to `null` to go back to a tile per fold.

`--fold final` is the final fit: it trains on every TCGA patient for the configured number of epochs, with no validation and no early stopping, then scores each CPTAC patient once and writes `predictions.csv` (fold `final`). It needs an entry for `final` in `macenko_reference_patch_ids` (any TCGA tile), and it uses `max_eval_tiles_per_patient` for scoring, so leave that `null` to score every tile. `training.report.out_of_fold` pools the five fold runs into one table of every TCGA patient scored by the fold that held them out, and `out_of_fold_summary` reports the pooled and per-fold AUROC (and the thresholded metrics, given a threshold). With `wandb_project` set and `WANDB_API_KEY` in the environment, each run also logs its epoch rows to W&B (`pip install wandb`); the CSV files are written either way.

Folds come from `folds_csv`, not from the package's own fold column, so a different fold file (for example site-preserved folds) changes who trains and who is held out without repackaging; the run record keeps the fold file's SHA-256 and `out_of_fold` refuses runs made with different fold files. Pass `experiment.read_tiles(settings)` to `out_of_fold` so the table has the same folds. `validation_patients` says who picks the epoch: `held_out` (the held-out fold itself, as the runs so far did: optimistic, and the record says `selection_on_held_out_fold: true`), `inner` (`inner_validation_fraction` of each class of the training folds, a seeded draw; the held-out fold is only scored at the end) or `none` (a fixed epoch count, the last epoch kept). `early_stopping_metric` is `loss` or `auroc` on those patients, and `metrics.csv` has the validation AUROC of every epoch.

`configs/he2024.yaml` reproduces He et al. 2024's "whole tissue" model (`model_kind: tile`): every tile carries its patient's label, Swin V2-T scores each tile (tiles resized to 256 px for its ImageNet weights, `input_size`), each epoch draws `tiles_per_class_per_epoch` tiles from each class (`tile_sampling: class` as in the paper, or `patient` to split a class evenly over its patients), AdamW with a per-step warmup and cosine schedule (mmpretrain's Swin schedule), mixed precision on CUDA, and a patient score from the tiles (`aggregation: he_weighted`, weights |p - 0.5|, or `mean`). With inner validation the cutoff is Youden's on the validation patients, else 0.5; `predictions.csv` holds each held-out patient's score and the run's cutoff (`report.cutoff_metrics` pools them), and `tile_predictions.csv.gz` every scored tile. Its stain normalization is Vahadane with one source matrix per slide: `python -m training.run vahadane-fit --package FOLDER --out configs/vahadane/ab_qc-v5.npz --workers 4` fits the target on one tile from each of up to 64 TCGA patients and each slide on up to 16 of its tiles (`training/stain.py` says why it does not use TIAToolbox's Vahadane extractor), and `stain_method: vahadane` with `vahadane_file` uses it. Before a long run, `python -m training.run benchmark --config configs/he2024.yaml --backbone swin_v2_t --device cuda --set num_workers=4` prints the loader and GPU rates and the minutes per epoch.

Each backbone is one file in `training/backbones/` with `build(settings, pretrained=True)` returning the module and its embedding length for a batch of 224 x 224 tiles. Not built: loading a checkpoint to resume training, and mixed precision for bag models. Thresholded metrics use Youden's cutoff (`metrics.youden_cutoff`), and
AUROC intervals use a class-stratified patient bootstrap (`metrics.bootstrap_interval`: 2,000 resamples, 95%
percentile intervals; a paired difference uses the same draw for both runs).

## Frozen-encoder analysis

Three subcommands test whether the image features carry any MGMT signal at all, without fine-tuning.

**Embeddings.** `embed` runs a frozen encoder over every tile of a package and saves one vector per tile:

```
python -m training.run embed --model h0-mini --package data/packages/AB_qc-v5_cap1000 --out ../embeddings/h0-mini_ab_qc-v5_cap1000
```

`--model` is `h0-mini` (1,536 features: class token plus mean patch token), `swin_v2_t` or `convnext_v2_t`
(768 features, the pretrained weights our fine-tuned runs start from). Tiles are not stain-normalized unless
`--vahadane-file` is given. The run is resumable and writes `record.json` with the model, timm version and
file hashes (copies in `logs/embedding/`).

**Probes.** `probe` fits linear classifiers on the embeddings, patient-mean or per-tile, scores the held-out
fold of each split with a bootstrap interval, and writes `site_diagnostic.json`: how well the same features
predict the submitting hospital (balanced accuracy, 5-fold, hospitals with at least 5 patients).
`--split tiles` or `--split slides` with `--hold-out FOLD` reproduces a leaky split, where tiles or slides of
one patient fall on both sides.

**Signal tests.** `signal` runs permutation tests on patient-mean features. `--part tests` (default): a
fixed-C logistic classifier, energy distance and MMD (on z-scored features and on the top 10 and 50
principal components), and a per-feature test with Benjamini–Hochberg correction; labels are shuffled within
hospital unless `--no-strata`. Other parts: `information`, `samples`, `equivalence`, `power`, `paired`
(needs `--tile-list`) and `external` (TCGA to CPTAC). `--labels-csv`, `--label-column`, `--positive` and
`--negative` switch the label, for example to IDH.

Commands behind Table 3 (repeat with `swin_v2_t` and `convnext_v2_t`; outputs go to `data/runs/`, which git
ignores, and the console output is in `logs/`):

```
python -m training.run signal --embeddings ../embeddings/h0-mini_ab_qc-v5_cap1000 --out data/runs/mgmt_signal_h0-mini
python -m training.run signal --embeddings ../embeddings/h0-mini_ab_qc-v5_cap1000 ../embeddings/h0-mini_idh_qc-v5_cap1000 \
    --folds-csv manifests/idh_mutant/idh_cv_folds.csv --labels-csv manifests/idh_mutant/idh_labels.csv \
    --label-column idh_status --positive Mutant --negative Wildtype --out data/runs/idh_signal_h0-mini
python -m training.run probe --embeddings ../embeddings/h0-mini_ab_qc-v5_cap1000 --classifiers patient_mean \
    --site-options none --no-final --out data/runs/probe_sites_h0-mini
python -m training.run signal --part power --no-strata --effects 0.1 0.2 0.35 --sizes 149 500 1000 2000 4000 \
    --directions pc1 --embeddings ../embeddings/h0-mini_ab_qc-v5_cap1000 --out data/runs/power_h0-mini
python -m training.run probe --embeddings ../embeddings/h0-mini_ab_qc-v5_cap1000 --folds-csv manifests/he2024_split_folds.csv \
    --split tiles --hold-out 0 --site-options none standardize coral --out data/runs/leak_tiles_holdout0
```

## Extra cohorts

Two TCGA-GBM cohorts were processed after the main one, each through a wrapper that calls the unchanged
`data_prep` steps with its own manifest, fold file and data folder:

- **Extra IDH-wildtype patients** (`scripts/wt_extra/`, `manifests/wt_extra/`): 43 TCGA-GBM patients that
  Ceccarelli et al. 2016 call IDH-wildtype with an MGMT call and that have a diagnostic slide in GDC, but
  that are not in the team table. `make_manifest.py` builds their slide manifest, `run.py` runs download,
  tiling, GrandQC, QC (`configs/qc_policy_wt_extra.yaml`: the frozen cutoffs plus this batch's pen list),
  export and package, `make_experiments.py` writes matched label and fold files with every TCGA label taken
  from Ceccarelli et al. (one patient is left unlabelled), and `combine.py` joins packages A, B and this
  batch into `ABW_qc-v5_cap1000` (193 TCGA patients).
- **IDH-mutant control** (`scripts/idh_mutant/`, `manifests/idh_mutant/`): the IDH-mutant TCGA-GBM patients,
  processed with the frozen QC policy. `idh_labels.csv` and `idh_cv_folds.csv` give the IDH control of
  Table 3 (149 IDH-wildtype against 23 IDH-mutant patients with tiles).

```
python scripts/wt_extra/run.py download
python scripts/wt_extra/run.py register tile audit grandqc
python scripts/wt_extra/run.py qc export package
python scripts/wt_extra/make_experiments.py
python scripts/wt_extra/combine.py
```

## Tests

`tests/run_tests.py` checks the whole pipeline end to end on small synthetic slides
(`tests/make_slides.py` writes fake Aperio `.svs` files; no study data is used):

```
python tests/run_tests.py           # in the gbm-mgmt environment, from the repo folder
python tests/run_tests.py --keep    # keep the temporary data folder for inspection
python -m pytest tests -q           # the training tests (tests/test_training_*.py)
```

It covers registering copies, tiling, the resolution limit, the mask floor, lossless storage, the cap,
rereading tiles, the audit (rereads of unstored tiles, slide rehashing, a changed pixel or QC image caught),
the config and `--slides` guards, GrandQC fractions from synthetic masks (painted artifacts, a missing
mask, a mask of the wrong size, the pen-slide list, unassessed tiles), QC rules (blur, green ink, GrandQC
reasons, edge acceptance, slide flags, frozen-policy
requirements, the review queue), reviews (including reinstating an edge tile), the export gates and
accounting (calibration patients, one policy per cohort, calibration patients marked but kept, required
sign-off, the per-slide cap fill order, completeness), roles for
every fold, stale export detection, packages (unstored tiles reread from their slides, a stale or incomplete export refused, a damaged file caught), combining
halves A and B, the patient bag sampler, the loader, Macenko, and `run_pipeline.sh`. Set `GBM_PATCHING_DIR` to a folder with
the team's `gbm_patching.py` to also check that both tilers read identical pixels.

## Repository layout

```
data_prep/download.py   download with resume and verification; --register for copied slides
data_prep/split.py      patient-level A/B work split
data_prep/common.py     shared helpers: config checks, paths, patch IDs, fold map
data_prep/slides.py     slide reading, tissue mask, tile grid, scores (TIAToolbox)
data_prep/tile.py       tile extraction, mask comparison, integrity audit
data_prep/grandqc.py    per-tile GrandQC artifact fractions from GrandQC masks
data_prep/qc.py         apply the tile QC policy
data_prep/review.py     human review records
data_prep/export.py     modeling list with per-patient accounting
data_prep/package.py    portable copy of an export with its model tiles
data_prep/combine.py    join packages (halves A and B)
data_prep/loader.py     read tiles, patient bags and Macenko per fold, for training code
training/               train and evaluate a backbone on a fold (python -m training.run)
experiments/frozen_features/  embeddings of seven frozen encoders and their screens (Table 2)
notebooks/experiments.ipynb  launch runs from a table of config overrides
scripts/run_pipeline.sh run the steps in order for one subset
scripts/reproduce_data.sh download, pipeline and packages end to end (--extra for the added cohorts)
scripts/paper_figures/  report figures and tables not written by another command (QC examples, excluded slides, hospital shift, small-shift power)
configs/tiling.yaml     tiling settings
configs/qc_policy.yaml  tile QC cutoffs
configs/train.yaml      training settings; configs/backbones/ per-model overrides
configs/he2024.yaml     He et al. 2024 replication settings
manifests/              frozen slide manifest, shared patient fold map and labels
manifests/wt_extra/     extra IDH-wildtype cohort: labels and fold files
manifests/idh_mutant/   IDH-mutant control: labels and fold files
scripts/fetch_package.sh copy a package from OneDrive or Google Drive with rclone
scripts/wt_extra/       pipeline wrapper, experiment files and package join for the extra IDH-wildtype patients
scripts/idh_mutant/     pipeline wrapper for the IDH-mutant control
tests/                  end-to-end tests on synthetic slides, and training tests
logs/                   submitted logs, one folder per experiment (new run logs are ignored by git;
                        add submitted ones with git add -f)
environment.yml         conda environment
requirements.txt        pip requirements (also used by environment.yml)
```

## Status

- [x] Slide download and verification
- [x] Tissue masking, tiling, GrandQC, QC and export (TCGA, CPTAC, extra IDH-wildtype and IDH-mutant cohorts)
- [x] Model training and evaluation (Swin V2-T, ConvNeXt V2-T; He et al. 2024 replication)
- [x] Frozen-encoder embeddings, probes, signal tests and power simulations
