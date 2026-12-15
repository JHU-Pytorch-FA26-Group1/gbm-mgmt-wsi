# Observed TCGA MGMT associations in frozen patient image features

This script is supplied for the user to execute in RunAI. It has not been run
on patient data, benchmarked or unit-tested by the assistant for this delivery.
The user runs the eight supplied synthetic/mocked checks first. The mathematical
helpers reuse the prior user-specific MMD and PCA-refit bootstrap methods;
this is not the teammates' information-analysis implementation.

## Question and scope

Estimate the actual methylated–unmethylated association in the existing 149
TCGA patients, including uncertainty, using the unmodified frozen ConvNeXt V2-T
patient means already used by the completed power study. No imposed shift or
label-pooled synthetic class generation is used. The bootstrap resamples the
actual labeled groups while retaining their observed associations.

This is exploratory internal association estimation, not an independent
validation, causal biological-effect estimate or proof of absence of image
signal. The frozen encoder, pooling, stain normalization, ROI choices and prior
analysis selection remain conditioned upon. The script neither trains an
image/classifier model nor reads images, creates feature caches, uses a GPU,
changes scheduler allocations or signals any running process.

## User commands

Upload `tcga_observed_effect.py` and `tcga-observed-effect.bundle` unchanged to
`/workspace/persist/crivas4-microscopy`. The existing scientific Python is used:

```bash
/workspace/persist/crivas4-microscopy/alternative-models-training-env/bin/python \
  /workspace/persist/crivas4-microscopy/tcga_observed_effect.py test

/workspace/persist/crivas4-microscopy/alternative-models-training-env/bin/python \
  /workspace/persist/crivas4-microscopy/tcga_observed_effect.py check

/workspace/persist/crivas4-microscopy/alternative-models-training-env/bin/python \
  /workspace/persist/crivas4-microscopy/tcga_observed_effect.py benchmark

/workspace/persist/crivas4-microscopy/alternative-models-training-env/bin/python \
  /workspace/persist/crivas4-microscopy/tcga_observed_effect.py run
```

`check` validates the original input receipts, 149 unique TCGA patients,
86 unmethylated/63 methylated labels, five disjoint held-out folds, the exact
input-archive hash from the completed MDE manifest and all 20 previously
reported PC-score SDs/class gaps. It fits the original training PC references
to make these checks; it does not run a bootstrap/permutation study.

`benchmark` times short bootstrap/permutation probes excluded from scientific
output. No numerical runtime claim is made before the user runs it. Expect
minutes rather than image-extraction hours, subject to CPU contention.

Default `run` uses 3 CPU workers, one BLAS thread each, and a 30-minute
resumable execution budget. Optional `--workers 2` or `--budget-seconds 3600`
changes resource/runtime controls, not the scientific settings.

## Estimands and analysis

1. For each original fold and tissue arm, fit centered unscaled PCA only on
   that fold's training patients. Fit the Gaussian MMD kernel scale using the
   same training-only median-positive-squared-distance rule as the MDE study.
2. Report held-out methylated minus unmethylated PC1/PC5 score means, in raw
   score units and training-score-SD units. There are 20 estimates: 5 folds x
   2 tissues x 2 PCs. Each uses 29–31 held-out patients, not 149 observations
   for that individual estimate.
3. Generate 5,000 patient-bootstrap replicates. Resample within original fold
   x actual MGMT class; share each patient's frequency across both tissues
   and all five representations so overlapping training sets are treated
   coherently. Refit training PCA, retain ordinal PCs, align signs to each
   original training reference, and recalculate held-out gaps. The encoder
   and image transforms remain fixed.
4. Provide pointwise approximate 95% percentile intervals for the 20 effects.
   These are not simultaneous intervals. Axis cosine, nearest original PC
   and the PC5 eigengap diagnose rotations/eigenvalue crossings. Sign alignment
   alone cannot make an unstable fifth PC a stable biological direction.
5. For whole-cohort class testing, combine unbiased held-out MMD squared with
   held-out-size weights. This uses all 149 patients once for the observed
   statistic. It can be negative as an unbiased finite-sample estimator; that
   does not represent a negative population distance.
6. Also test PC1/PC5 mean differences with a sign-invariant omnibus statistic:
   the held-out-size-weighted sum of squared fold-specific standardized gaps.
   This avoids cancellation between unrelated fold axes. The statistic has a
   positive sampling-noise floor and MUST NOT be reported as one pooled signed
   effect or as a biological RMS magnitude. Its null permutation distribution
   accounts for this sampling-noise floor.
7. Use 9,999 shared-label permutation assignments for each scheme. Primary
   permutations preserve fold x TCGA tissue-source-site class counts. Fold-only
   permutations are a separately declared sensitivity analysis. Patients in
   single-class strata cannot move; their count is reported. Exchangeability
   within the relevant strata remains an assumption.
8. Report two-arm Bonferroni MMD p-values, matching the earlier .025-per-tissue
   power protocol, and additionally Holm p-values across all six tests within
   each scheme. The six-test correction is more conservative and was not the
   significance rule used to calibrate the existing MDE curves. Do not claim
   .05 familywise control across both schemes or read 80% power into every
   Holm-adjusted test.

The PC gap estimates are unadjusted observed score contrasts; site-restricted
permutation p-values do not turn them into confounder-adjusted causal effects.
No comparison between TCGA and CPTAC is included.

Do not average the signed fold-specific PC gaps into one biological effect:
the five PCA fits can represent different directions. Do not compare a single
fold's approximately 30-patient interval directly against a 149-patient MMD
threshold. `completed_mde_reference.csv` preserves those prior conditional
thresholds for context only.

## Outputs, recovery and sharing

Output directory:

`/workspace/persist/crivas4-microscopy/experiments/alternative-models/tcga-observed-effect-v1`

* `observed_pc_effects_by_fold.csv`: 20 observed contrasts, original training
  SDs, bootstrap intervals, refit-SD intervals and PC-stability diagnostics.
* `observed_class_tests.csv`: six global tests per permutation scheme,
  observed statistics, permutation p-values and multiplicity corrections.
* `site_strata.csv`: class counts and permutation support by fold/site.
* `TCGA_observed_PC_effects.pdf/png`: fold effects and pointwise intervals;
  red marks flag unstable directions, not statistical significance.
* `manifest.json`, `startup_checks.json`, `status.json`, `complete.json`:
  exact source/input/software/scientific identity and execution completion.
* Atomic bootstrap/permutation `.npz` blocks retain resampling outputs and
  indices. Missing/incomplete blocks are replayed by the same `run` command.

The `status` task reads saved tables without refitting or resampling. Complete
intervals and p-values are withheld until the corresponding resampling stage
finishes. Changed source/input/software/settings refuse stale reuse. A time
budget expiration is not completion. Full-workspace restart does not lose
blocks on the persistent volume.

On completion, `run` automatically creates `TCGA_observed_effect_results.zip`
with outputs and the exact executed script. Upload that archive for review.
It contains no original patient feature arrays or images. `export` recreates
the archive from complete saved results without new resampling.

## Exact-code publication

The bundle includes this source under `alternative_models/tcga_observed_effect`
on branch `feat/tcga-observed-effect`, along with the earlier MDE/handoff code.
It requires the already published base commit
`9f36b6334fb7734b0b1d8d13dca7aad02f6b5979`.

After execution and review, the explicit command is:

```bash
/workspace/persist/crivas4-microscopy/alternative-models-training-env/bin/python \
  /workspace/persist/crivas4-microscopy/tcga_observed_effect.py publish
```

Publication uses the existing GitHub CLI login; it starts no credential/device
flow. It checks that bundled source exactly matches the executed script and
that completed results record that source hash, then commits curated aggregate
results and performs a normal fast-forward push. It refuses divergence and
never force-pushes. Patient features, images and raw resampling blocks are not
pushed. This command makes no changes to training checkouts or workloads.
