# He-inspired ConvNeXt, mixed development / CPTAC-only test, full GPU

This is a new experiment. It leaves every existing attention/patch job, checkpoint,
checkout and OneDrive folder unchanged. It requests one full GPU; it does not stop
other workloads to obtain that GPU. Queue delay counts against the calendar deadline.

## Run without editing any arguments

Place this ZIP in `/workspace/persist/crivas4-microscopy`, then:

```bash
unzip -oq /workspace/persist/crivas4-microscopy/he-cptac65-fullgpu.zip -d /workspace/persist/crivas4-microscopy
bash /workspace/persist/crivas4-microscopy/he-cptac65-fullgpu/RUN.sh submit
```

Check this experiment and the scheduler with the same fixed command any time:

```bash
bash /workspace/persist/crivas4-microscopy/he-cptac65-fullgpu/RUN.sh status
```

The first command builds/verifies the full input manifest on CPU before submission.
It checks 12 completed QC shards covering all four A/B × crop/resize sets. Valid existing QC receipts are reused across recorded output locations. Genuinely
missing QC shards are completed on CPU using the exact original frozen v4 code,
policy, runtime and blur cutoff 10. No generation or new GPU job is started for QC.
Changed inputs, a held-out ancestor, conflicting QC, or a duplicate variant stops submission.
No GPU is used in the current workspace. Native libraries are bootstrapped only in
the new worker container; no changes are made to the shared Python environment.

## Preregistered patient split and manifest

`patient_split.csv` specifies all 234 patients now; `RUN_MANIFEST.json` pins that
file and the canonical molecular labels and folds. Seed 0; CPTAC test-size 54.

| Population | Unmethylated | Methylated | Total |
| --- | ---: | ---: | ---: |
| TCGA inner training | 69 | 51 | 120 |
| CPTAC inner training | 14 | 9 | 23 |
| TCGA inner validation (original fold 0) | 18 | 13 | 31 |
| CPTAC inner validation | 4 | 2 | 6 |
| CPTAC final test | 33 | 21 | 54 |

Model/normalization selection uses 143 inner-training + 37 inner-validation patients.
After selection, a fresh pretrained model is refit on all 180 development patients
(151 TCGA + 29 CPTAC). The 54 CPTAC test patients are scored only afterwards.
People with no eligible tumor tiles remain in the prediction ledger as unscored.
Counts above are canonical patients, not a promise that all have usable pixels.

The full machine manifest is generated at:
`/workspace/persist/crivas4-microscopy/experiments/alternative-models/he-convnext-cptac65-aug-full-v1/manifest/manifest.json`

Next to it: `patients.csv`, `real_tiles.csv`, `variants.csv`. It records exact ROI,
QC, generation, source, image and split hashes, all accepted variant identities,
raw/QC exclusions, zero-tile patients and inherited labels. Original-pixel hashes
must not cross the patient partitions. Existing canonical manifests are not changed.

## All variants, with exact lineage

The four generated sets total 64,000 raw variants: A crop, A resize, B crop, B resize.
Every **QC-accepted** variant is used once in every training epoch, including final
refit. Rejected/review images are counted but not trained on. No arbitrary fraction
of accepted variants is sampled away. The actual epoch tile ledgers and final
`variant_exposure.json` prove inclusion, beyond simply listing eligible files.

All synthetic parents and generation input/reference patients must be inner-training
TCGA patients outside original fold 0. Their descendants cannot enter validation or
test. A/B ownership, inherited MGMT label, source pixel hash, slide and original fold
must exactly match the combined real package. This existing fold-0 lineage is why
this new deadline experiment uses **one prespecified inner split**, not five-fold CV.

Real tiles are selected by the existing direct-WSI tumor score >=0.5. Synthetic tiles
are all QC-accepted variants, including those whose original parent did not meet that
ROI threshold. Their tumor content is not established by pixel QC. This explicitly
makes the augmentation run a **He-inspired experiment**, not a tumor-only or exact
He reproduction. The manifest exposes `parent_tumor_selected` for every variant.
It does not change legacy `review_status` / `training_eligible` receipts. Including
QC-accepted variants is authorized by the user's December 4 run instruction.

## Normalization: compared, not assumed best

Compare Macenko with the team's slide-level Vahadane implementation, pinned to the
team Git revision in `TEAM_SOURCE.json`. Each candidate gets the same inner split,
initial weights, budgets, augmentation and patient metrics. Select the lower inner
patient log loss. Neither final CPTAC test images nor their outcomes choose a method.

Both targets are fitted afresh from at most 32 distinct inner-training patients,
one original tile per patient, with a label-blind seeded draw. No existing global
A+B target/NPZ is reused. Refit fits a new target from development patients only.
Vahadane uses each input slide's own label-free source statistics, up to 16 tiles per
slide; synthetic half/design/slide groups have separate source fits. Test-local
source estimation happens only after refit is fixed, never changing its training
target. Source groups are persisted and resumed. Macenko estimates source per image.
Any failed transform stops visibly; there is no silent unnormalized fallback.

## Training budget and deadline

- Backbone: ConvNeXt V2 Tiny, `timm/convnextv2_tiny.fcmae_ft_in22k_in1k`, 224px.
- Patch-level BCE; patient label inherited by each tile; no attention pooling.
- Each epoch: 20,000 real draws per class **plus all accepted variants**.
- Real quotas include every available training patient; seeded cyclic draws rotate
  through each patient's full real pool before reuse. Small pools can repeat within
  an epoch. This budget does not guarantee visiting every real tile in this run.
- Batch 128, workers 0 (avoids the previous worker/IPC crash), FP32 Adam.
- Up to 3 frozen-backbone epochs at head LR 1e-4, followed by up to 12 epochs with
  final backbone stage LR 1e-6 and head LR 1e-5. Earlier backbone stages stay frozen.
- Stop each inner stage after 4 epochs without patient-loss improvement of 1e-4.
  Keep the best loss checkpoint. Fine-tuning is retained only if it beats frozen.
- Deadline exception: 15-epoch cap per trial/refit replaces the earlier 200-epoch
  cap for this separate experiment. Two normalization trials + one refit = at most
  45 training epochs, at most 4.68 million training draws if every raw variant passes.
- Inner validation: fixed <=512 original tumor-selected tiles per patient.
  Final CPTAC test: **all available tumor-selected original tiles**.
- He aggregation: global per-patient normalized |p-0.5| weights; mean also recorded.
- Accuracy, confusion matrix (true rows/predicted columns), AUROC, balanced accuracy,
  precision, sensitivity, specificity, F1, patient log loss and scoring coverage.
  Fixed decision threshold 0.5. No test-set threshold or epoch tuning.

The timed GPU benchmark exercises actual pretrained forward/backward, both
normalizers, original pixels and synthetic designs, using inner patients only.
Benchmark results are invalid for scientific reporting. A forecast extrapolates the
maximum workload, doubles measured time, adds an hour, and requires it to fit both
70 hours and the remaining time to **Tuesday December 8, 2026, noon Eastern
(17:00 UTC)**. If not, full scientific training does not start; the forecast is saved.
It does not silently trim variants, patients, methods or scoring to force a pass.

At the historical ~91 training tiles/s, 4.68M training draws alone take ~14.3 hours;
normalization fitting, validation, final scoring, setup and storage contention add
work. A **rough planning range is 1–3 days once the GPU starts**, not a measured ETA
or a completion guarantee. Read `runtime_forecast.json` after the benchmark. The
worker has a 72-hour wall limit and an absolute Tuesday-noon guard. Deadline expiry
preserves checkpoints and never declares a partial result complete.

## Checkpoints and results

All outputs are on persistent storage under the manifest's run root. Every 50
optimizer steps and each epoch commits model, optimizer, RNG and next batch. The
same code/config/manifest resumes exactly at saved minibatches; changes are rejected.
This new sampled+augmented run starts fresh pretrained weights: it does **not** load
or overwrite scientifically incompatible checkpoints from the old exhaustive run.

Final results: `summary.json`, `cptac-test/patient_predictions.csv`,
`patient_metrics.json`, `confusion_matrix.csv`, `patch_predictions.csv`, selected
model checkpoints, normalization records and complete epoch exposure ledgers.
The final test is within a cohort also used for training, not a wholly external
cohort. A result is marked valid only after the complete fixed test evaluation.

This package does not confirm that the earlier OneDrive variant upload finished.
Its local QC/input checks stand independently of that transfer.

Resume an interrupted new experiment, with unchanged output paths and signatures:

```bash
bash /workspace/persist/crivas4-microscopy/he-cptac65-fullgpu/RUN.sh resume
```

Resume refuses to run beside an active/queued predecessor. It does not change an
allocation in place, stop other jobs or extend Tuesday's deadline. A new run record
identifies the replacement workload; persistent phase checkpoints are reused.

Publish these source scripts and their README to a new team repository branch,
using the saved GitHub authentication (no username/password prompt):

```bash
bash /workspace/persist/crivas4-microscopy/he-cptac65-fullgpu/RUN.sh publish
```

Branch: `feat/he-cptac65-aug-full-v1`. Nothing is merged automatically.

## Scope of the leakage audit

The run checks patient partitions, original and synthetic families, input pixel
hashes, generation references, ROI normalization reference and classifier stain
targets. The ROI checkpoint and original preview receipt are pinned as well.

One prior upstream limitation is retained honestly: the published ROI model uses an
anonymized in-house cohort (56 patients, 103 WSIs), according to Methods 2.1 of
https://doi.org/10.3233/SHTI250279. That is different from declaring TCGA/CPTAC training,
but no public patient-ID roster establishes an exact overlap audit. The old
`training_patient_overlap_verified: false` is not silently promoted to true.
This package can enforce the new experiment's split boundaries; it cannot prove
undisclosed upstream patient identities. The finding is recorded in the manifest.


## December 4 receipt-discovery / missing-QC correction

The original A matched-resize launcher finishes generation and verification without
automatically running pixel QC. Initial preflight consequently stopped at
`A-resize-additional/shard-0`. The original locator also searched only the generation
tree. The revised locator searches generation, experiment and package metadata,
recognizing relocated receipts by immutable manifest content; plan, fold-map,
batch-run and accepted-table hashes are still mandatory. Conflicting results stop.

If a valid receipt is genuinely absent, preflight runs only that CPU QC shard with
the exact recorded QC runner and a detached worktree of the original QC revision.
All five QC modules and both configurations must match their frozen hashes. It
uses the existing `patch-env` without installs or updates. Current active checkouts,
original generation receipts, images, previous QC directories and the preregistered
patient split are untouched. Policy and runtime equality are checked after QC.
Incomplete new QC output is preserved before a retry; finished shards are reused.

New QC outputs and logs live under the new training run's `preflight-qc/` folder.
QC occurs before GPU submission. The full manifest then includes the final receipt
and accepted-table hashes. The new code is a fast-forward update of the same
`feat/he-cptac65-aug-full-v1` publication branch.
