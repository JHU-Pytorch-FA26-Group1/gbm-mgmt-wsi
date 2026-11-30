# Tumor-selected patch training and patient scoring

This is a separate, real-only **He-style adaptation**. It does not change the
whole-patient attention implementation or wait for its results. ConvNeXt V2 Tiny
runs first. Swin V2 Tiny is supported as the subsequent comparison.

## What this job does

1. Join the completed direct-WSI tumor segmentation predictions in
   `experiments/alternative-models/direct-wsi-roi-v1` to the complete, deduplicated
   `packages/AB_qc-v5` package. Require exact patient, half, slide, fold, patch and
   coordinate matches. Keep real TCGA patches with tumor fraction >= 0.5.
   Reuse the existing segmentation inference; missing or inconsistent score files
   stop the job. No synthetic generation or new manual annotation is required.
2. Train a new binary patch head from pretrained encoder features, then unfreeze
   only the encoder's final stage and final normalization layers. Each retained
   patch inherits its patient's MGMT label. This is weak patch supervision;
   tumor filtering does not establish a patch-level methylation ground truth.
3. At evaluation, combine **every retained patch** of each patient using He's
   confidence weighting: `score = sum(abs(p-.5)*p) / sum(abs(p-.5))`.
   When all probabilities equal .5, the patient score is .5. These are probability
   confidence weights, not learned attention or calibrated uncertainty.
4. Save patch probabilities, one prediction per outer-test patient, accuracy,
   balanced accuracy, sensitivity, specificity, precision, F1, AUROC, patient
   log loss, and confusion matrices. Positive means Methylated; negative means
   Unmethylated. The fixed classification threshold is 0.5. All canonical patients
   remain in the ledger, including explicit abstentions for no QC/ROI tiles.
   Report scoring coverage; metrics apply to the scored patients only.

No patient cap or stochastic bag selection applies. Every declared training
patch is visited once per epoch, with deterministic shuffling, flips and quarter
turns. Patch minibatches of 32 produce patch-level BCE updates. Class balance is
handled by `pos_weight = negative_patch_count / positive_patch_count`; no majority
patches are discarded. Patients with more patches consequently contribute more
updates, unlike the patient-weighted attention objective. Patch counts and class
weights are recorded so this difference is visible.

## Patient splits and controlled fine-tuning

Use the existing five patient folds on TCGA A+B; CPTAC is untouched external data.
The outer-test fold is scored once, after model selection. A deterministic,
stratified 20% inner development split is drawn only from eligible outer-training
patients. Macenko's reference is fitted on inner-training tissue only.

Defaults are frozen head LR `1e-4` for up to 20 epochs, then head LR `1e-5` and
final encoder stage LR `1e-6` for up to 180 epochs. Inner patient log loss selects
checkpoints; 10 epochs without improvement of at least `1e-4` stop each stage.
The better frozen/fine-tuned result determines the stage budgets. Then refit
from the same initial weights on **all eligible outer-training patients** for
those selected budgets, and score the held-out fold. The refit has a fixed budget
chosen inside training data; outer-test loss cannot stop or tune it. The maximum
is 200 epochs per fit, with separate selection and refit fits. A plateau can
therefore end selection early; refit reproduces the selected stopping budget.
Five folds plus refitting can take substantially longer than one training run.

Epoch permutations, patch transformations, initial weights, normalization,
patient roles, input/code hashes, package versions, losses and optimizer steps
are recorded. An atomic checkpoint every 200 updates and at every epoch stores
optimizer/model/RNG state and the next minibatch. An interruption replays at
most the updates since the latest saved checkpoint. Changed input files,
settings, source code, or completed checkpoints are refused on resume. Exact
numerical replay is tested on CPU; GPU reproducibility also depends on the
recorded runtime and hardware. No claim of bitwise agreement across hardware.

## What differs from the paper

Primary reference: He et al., Frontiers in Neurology (2024),
https://www.frontiersin.org/journals/neurology/articles/10.3389/fneur.2024.1345687/pdf

The paper used its trained tumor-patch filter, 512px patches, Vahadane,
Swin V2 with [2,2,18,2] blocks, expansion to balanced patch counts, and a different
patient test split/training budget. This run reuses our existing segmentation
checkpoint and 224px packaged patches, Macenko, ConvNeXt V2 Tiny (then Swin V2
Tiny), weighted patch loss, patient-disjoint CV and staged adaptation.
It is not an exact reproduction of their reported 0.86 AUC.

The tumor checkpoint's anatomical accuracy is not established by a technical
smoke test. Existing pathologist verification remains relevant. This trainer
consumes the already produced scores; it does not retrain that tumor model.
Increasing update counts or filtering tissue does not guarantee above-chance
MGMT prediction. Judge the result using held-out patient predictions and coverage.

## Separate Run:AI allocation

`job.sh submit` performs a CPU metadata preflight, then requests a new **0.25 GPU**
training allocation, 4 CPUs and 16 GB CPU memory. It never starts another GPU
trainer in the active attention workspace. Existing attention and generation
jobs continue unchanged. Cluster quota may queue or reject the new request.

The `native1` launcher repairs missing OpenCV/TIAToolbox OS-library dependencies
inside the new worker container before the smoke. It checks actual imports,
installs Ubuntu runtime libraries only if the import check fails, records their
versions and requires a successful fresh-process import afterward. It does not
install or replace any Python package in the shared training environment.

The worker first runs a bounded, real-pixel, pretrained ConvNeXt smoke with the
same batch size and both training stages. This checks image loading, CUDA memory,
backpropagation, aggregation and checkpoint writing before the full job. Smoke
outputs are explicitly invalid for scientific results. It has a 30 minute limit;
if it fails or runs out of memory, full CV does not start. A successful smoke
leads automatically to folds 0 through 4. Total worker timeout is 94 hours.
Training never falls back silently to CPU. Python packages remain unchanged.

```bash
bash alternative_models/patch_level/job.sh preflight
bash alternative_models/patch_level/job.sh submit
bash alternative_models/patch_level/job.sh status
```

Run these from the installed isolated checkout. Submission defaults to ConvNeXt.
For the later Swin comparison, pass `swin_v2_t` as the second argument. Both jobs
must have available allocations; do not launch Swin unless its extra allocation
is intended. The fixed Run:AI job name prevents duplicate active submissions.
If interrupted/timed out, inspect the persistent log and the scheduler; after the
old workload is gone, resubmitting the unchanged checkout resumes saved work.

Persistent output is
`$BASE/experiments/alternative-models/he-patch-convnext-v2-t-v1`:

- `runai/<timestamp>/runtime.log`: persistent worker log.
- `preflight/input_inventory.json`: full selected-pool inventory and input hashes.
- `smoke/summary.json`: technical smoke results and peak GPU memory.
- `cv/fold-N/`: inner selection, complete outer refit, patient/patch predictions,
  confusion matrix, normalization and checkpoints.
- `cv/outer_predictions.csv` and `cv/summary.json`: pooled held-out results.

## Local verification

`python -m unittest alternative_models.patch_level.test_patch_level -v`

Ten tests cover the weighting equation, confusion/abstention handling, disjoint
inner splits, strict ROI identity matching, real HDF5 pixel integrity, full
patch coverage, multiple minibatch updates, frozen-encoder behavior, actual
ConvNeXt final-stage gradients, checkpoint tamper/settings checks, exact
mid-epoch resume including dropout, and a toy full selection/refit/outer-test run.
CPU tests do not substitute for the Run:AI real-data CUDA smoke.

## Operational update: November 30

The original `job.sh` above records the workers=2/native1 attempt. It failed in DataLoader worker IPC. The deployed workers=0 launcher passed CUDA smoke and the real run moved to 0.5 GPU. See [current ConvNeXt operations](../jobs/patch-convnext/README.md), [exact recovery helpers](../jobs/deployed-patch/README.md), and [planned Swin](../jobs/patch-swin/README.md). Use the new catalog launcher only for a separate intended reproduction; preserve the active 1614c6fa scientific checkout and output root.
