# Fixed-cohort TCGA minimum detectable effect

This is new executable code supplied for the user to run. No new inventory,
feature extraction, simulations, benchmarks or tests have been executed on the
user's behalf for this delivery. The existing MMD numerical helper and exact
source-recovery helper are preserved from the earlier analysis. Their command
line entry points are not used by this wrapper.

## Question

With the existing 149 TCGA patients, what imposed methylated–unmethylated
difference in frozen image-feature space would this MMD test detect with 80%
power? Compare ConvNeXt V2-T and Swin V2-T using the same patients, folds,
real-tile identities and fold-local Macenko targets. Source tissue and
tumor-selected tissue are separate arms. No TCGA–CPTAC distribution comparison
is included. No model training is performed.

The two encoders retain their architecture-specific input resize specified in
the recorded backbone configuration; matching means the same physical tile
content, image normalization and pooling, not forcing both architectures to
an unrecorded input resolution. Frozen pretrained features are required;
fine-tuned checkpoints and sampled or differently stained tile embeddings are
not silently substituted.

## RunAI commands

Extract this directory under `/workspace/persist/crivas4-microscopy/tcga-mde-149`.
All commands use the existing Python environment and fixed project paths.

```bash
bash /workspace/persist/crivas4-microscopy/tcga-mde-149/RUN.sh inventory
bash /workspace/persist/crivas4-microscopy/tcga-mde-149/RUN.sh prepare
bash /workspace/persist/crivas4-microscopy/tcga-mde-149/RUN.sh test
bash /workspace/persist/crivas4-microscopy/tcga-mde-149/RUN.sh reuse-swin
bash /workspace/persist/crivas4-microscopy/tcga-mde-149/RUN.sh benchmark
bash /workspace/persist/crivas4-microscopy/tcga-mde-149/RUN.sh run
bash /workspace/persist/crivas4-microscopy/tcga-mde-149/RUN.sh status
```

`inventory` reads metadata and array headers only. `prepare` verifies the
original ConvNeXt patient arrays against their original receipt hashes.
`test` runs synthetic unit checks only. `reuse-swin` attempts CPU pooling of
complete original-engine Swin caches, requiring exact matching patient sets,
plan hash, normalization, preprocessing, source hashes, initial-weight hash,
file hashes and tile identities. It does not encode images if no match exists.

`run` refuses to begin if either encoder is missing. To run the ready ConvNeXt
extension alone while resolving Swin inputs, use `RUN.sh convnext` explicitly.
Scientific work is always opt-in through the user's command.

If exact compatible Swin features are missing, new encoding is unavoidable for
this matched full-coverage comparison. Do not substitute the team's differently
normalized or sampled feature set. The optional commands are:

```bash
bash /workspace/persist/crivas4-microscopy/tcga-mde-149/RUN.sh swin-benchmark
bash /workspace/persist/crivas4-microscopy/tcga-mde-149/RUN.sh swin-encode
```

Both require an idle GPU in the workspace and refuse to touch active trainers.
The benchmark reports a measured projection before the full encoding command
is chosen. Neither command requests a GPU or changes RunAI allocations.
They recover the exact cache-recorded local source, verify all five original
plans and ROI evidence, and replay native ConvNeXt probes before Swin encoding.
Swin uses frozen pretrained weights, FP32 and native chunks of 32. Only patient
sums, cursors, final patient means and model-weight provenance are saved; no
large per-tile feature cache is produced. Five fold-local normalization targets
require five image passes, even though the image encoder is frozen. Missing
historical ROI evidence or source is a hard stop, never a bypass.

## Statistical protocol

* N is always 149 total simulated patients, not 149 new patients or 149 per class.
  Original five fold sizes and overall class allocation 63/86 are retained.
* In each fold, both simulated classes draw independently with replacement
  from a common label-pooled original training distribution. One class is
  translated along training-only centered, unscaled PC1 or PC5 by delta times
  that component's training sample SD (ddof=1). PCA direction signs are fixed
  without using class labels. The full 768-dimensional Gaussian-kernel MMD
  statistic is tested, not a univariate PC test.
* The Gaussian kernel scale is the median positive squared training distance.
  Unbiased MMD squared is calculated separately in the five simulated held-out
  folds, then combined with held-out-size weights. Labels permute within folds.
* Alpha is .025 per tissue arm, preserving the earlier per-encoder two-arm
  Bonferroni convention (.05 family). This is NOT a claim of .05 familywise
  control across all four encoder/arm tests. PC effects are generator scenarios
  for the same MMD statistic, not different tests selected after seeing labels.
* Three conditional donor assumptions are used: empirical; equal donor-site
  weight; and patient-population bootstrap with PCA/kernel refit. These are
  TCGA-only sensitivity analyses, not comparisons between data sources.
  The encoder and image normalization remain fixed even in bootstrap-refit.
* Each mode/tissue has 5,000 null cohorts and 999 permutations per cohort.
  Holm-adjusted binomial inflation checks across six null conditions within
  each encoder gate the analysis. A failed/incomplete gate blocks power claims.
* Discovery uses 2,000 cohorts per point. The new search grid includes effect
  sizes from zero through 3 SD, followed by local .05-SD resolution refinement.
  These additional search effects are new settings, not alleged original-run
  outputs. Original .35/.65/1.0 settings are included.
* Fresh 5,000-cohort runs confirm the lower and upper bracket endpoints using
  exact one-sided Clopper–Pearson bounds. At most four rounds widen endpoints
  by .05 SD. Monte Carlo error is spent as .05/(24 scenarios * 2 endpoints *
  2**round), including failed rounds. The lower endpoint must have protected
  upper power <.8; the upper must have protected lower power >=.8.
* This brackets a **local grid crossing**, assuming locally nondecreasing
  power. It does not prove a unique global minimum. Coarse discovery reversals
  with nonoverlapping pointwise intervals are flagged for review. An unresolved
  bracket or no crossing through 3 SD is reported as such, never as success.
* Plotted intervals are pointwise 95% Monte Carlo Wilson intervals, not patient
  population confidence intervals. Protected confirmation bounds are separate
  columns in `mde_brackets.csv`. The PC axes are different across folds and
  encoders; their MDEs do not represent identical biological mechanisms.

## Outputs and restart

All outputs are under:

`/workspace/persist/crivas4-microscopy/experiments/alternative-models/tcga-mde-149-v1`

Each encoder has `manifest.json`, `null_calibration.csv`, `power_curves.csv`,
`mde_brackets.csv`, `sample_standard_deviations.csv`, raw per-condition
Monte Carlo `replicates/*.npz`, and PNG/PDF power figures. `complete.json`
distinguishes computation completion from successfully confirmed brackets.
If plotting is unavailable, CSV results remain usable; no dependency is installed
automatically. The input folder contains receipt-checked mean-vector archives.

Run commands save atomic 100-replicate blocks. Identical commands resume them.
Default three-hour CPU budget is per invocation and shared across encoders;
budget expiry is NOT completion. Use `RUN.sh run --budget-seconds 7200` for a
two-hour segment. Source, input or scientific/software identity changes refuse
stale reuse. Image encoding checkpoints save every 640 tiles or patient end.

The CPU benchmark runs short timing probes excluded from scientific output and
projects the requested work on the specified worker count. Existing ConvNeXt
features are reused; the fixed-N effect grid is new numerical work. No promise
of a three-hour finish is made before the benchmark. Missing Swin features can
require substantially longer GPU extraction; avoiding a tile cache reduces
storage, not forward-pass computation.

## Publication

The exact delivered source is under `alternative_models/tcga_mde_149` in the
included Git bundle. The wrapper checks delivery file hashes before running.
After executing and reviewing outputs, explicitly publish code using:

```bash
bash /workspace/persist/crivas4-microscopy/tcga-mde-149/RUN.sh publish
```

This uses the existing `gh` login; it never asks for a username/password or starts
a new device flow. The push is a normal fast-forward push on
`feat/tcga-mde-149`, never a force push. This branch starts from the previously
published TCGA analysis commit and adds this TCGA-only code; it does not add
the later CPTAC comparison results. No images, patient
features or private input archives are pushed. Aggregate results can be added
after they have been returned and checked.

## Limits

These are conditional detectability estimates for these representations and
the specified generator/test, not classifier training sample requirements or
an independent estimate of a true biological MGMT effect. Resampling the 149
previously used TCGA patients does not create new independent patients.
Observed PC score gaps in the SD CSV are descriptive; no new external
validation claim is made. No CPTAC analysis is run by this package.
