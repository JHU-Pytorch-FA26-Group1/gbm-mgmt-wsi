# MGMT microscopy training and generation job catalog

Publication record: 2026-11-30. This branch publishes the missing tumor-selected patch trainer, operational launch/recovery scripts, and a README per workflow. It leaves team-owned `training/`, `data_prep/`, configurations and all running checkouts unchanged. Statuses below are the latest terminal evidence supplied by Carlos, not a live scheduler query. No job is submitted by installing or publishing this catalog.

## Workflow index

| Workflow | Latest evidence / intent | Instructions |
|---|---|---|
| Tumor-selected ConvNeXt patch CV | Running on 0.5 GPU, workers=0 | [ConvNeXt](patch-convnext/README.md) |
| Tumor-selected Swin patch CV | Planned matched comparison; not launched | [Swin](patch-swin/README.md) |
| Whole-patient ConvNeXt paired QC/ROI CV | Running in workspace 0.25 allocation, frozen c574a18 | [Attention](whole-patient/README.md) |
| Resumable attention implementation | Separate recovered fix; not observed installed in active job | [Attention recovery](attention-recovery/README.md) |
| Real-data CUDA / mathematical smoke | Technical verification only | [Smoke](smoke/README.md) |
| Half A initial resize generation | Historical 4,000 retained variants | [A initial resize](half-a-initial/README.md) |
| Half A corner/crop generation | Completed per user; verify receipts | [A crop](half-a-crop/README.md) |
| Half A matched resize generation | Original 4,000 + matched 12,000; later gates passed | [A resize](half-a-resize/README.md) |
| Half A different-source resize extension | Superseded for matched comparison | [Superseded extension](half-a-extension/README.md) |
| Half B crop generation | Submitted/running earlier, later scheduler Stopped; completion receipt required | [B crop](half-b-crop/README.md) |
| Half B matched resize generation | Last observed Running, 0.5 GPU | [B resize](half-b-resize/README.md) |
| Direct-WSI tumor ROI inference | Existing score pool consumed by classifiers | [ROI](roi/README.md) |
| Team bag-based baseline | Existing separate implementation on main | [Owner baseline](team-baseline/README.md) |
| Team He-style tile trainer | Existing separate implementation on main; not our live ROI trainer | [Owner tile](team-tile/README.md) |
| Patch job GPU/loader/native recovery | Exact deployed helpers + newest snapshot utility | [Operational recovery](deployed-patch/README.md) |

The scientific implementation of our patch trainer is [patch_level](../patch_level/README.md). Historical worker variants are preserved rather than represented as successful experiments. A successful smoke is not a scientific result; a scheduler's absence or Stopped status is not a completion receipt.

## Shared protocol

- Combine A+B by canonical patient, slide, tile and coordinates, with duplicates refused. Use all eligible real TCGA patches; retain canonical patients without model tiles as explicit abstentions. CPTAC remains external held-out data.
- Current classification jobs are real-only. Generation used 2,000 fold-0 training originals per half, 1,000 per class. Having variants on both halves does not automatically make them eligible for every validation fold. All descendants inherit their source patient's split.
- Compare ConvNeXt V2 Tiny and Swin V2 Tiny using identical selected real pools, canonical patient folds, selection rules and metrics. Train new heads first, then adapt the final encoder stage at a smaller learning rate.
- Patch trainer: inner patient split selects frozen/fine-tuned budgets, then refit all outer-training patients and score outer-test patients once. At most 20 frozen + 180 fine-tuning epochs; inner patient-loss plateau patience 10 / min_delta 1e-4. Fixed-budget outer refit follows the training-selected budget. Outer scores never select stopping or learning rates.
- Report patient accuracy, confusion counts/matrices, balanced accuracy, sensitivity, specificity, precision, F1, AUROC, patient log loss, and coverage. Positive=Methylated; matrix rows=true and columns=predicted, ordered [Unmethylated,Methylated].
- Tumor filtering is weak supervision, not a patch-level MGMT assay. The He-inspired adaptation is not an exact reproduction of He et al. Keep biological/pathologist verification distinct from import, CUDA and software tests.

## Source and operations

[source_manifest.json](source_manifest.json) hashes all recovered operational helpers and historical A source copies. The original current scientific checkout is `1614c6fa30b0c4542a75a0f9ac53993a944e36e6`; active attention is `c574a18fd9e64e196f525c87c9cbed8f744e6b04`. Keep these checkouts and their persistent output paths intact when resuming. A checkout-path change can change input signatures even with identical data bytes.

New jobs may use [patch/run_job.sh](patch/run_job.sh) from a clean persistent checkout of this branch. It uses workers=0, defaults to 0.5 GPU, creates separate `-catalog-v1` output roots and does not resume or replace the existing run. Its real-data CUDA smoke and CV execute only after an explicit `submit` command. Swin is a planned workflow until run and evaluated.

Publishing from RunAI can also capture actual allowlisted local/recorded launcher scripts with [capture_live_scripts.py](capture_live_scripts.py). Capture only collects code, not checkpoints, patient outputs, tokens, authentication configs, data or environments. Its generated manifest records missing files rather than inventing evidence. Inspect it to reconcile this catalog with the live filesystem.

## Publication and checks

[Validation record](VALIDATION.md). `publish_from_runai.py` uses the saved GitHub CLI login, creates an independent publication checkout, captures allowlisted actual RunAI scripts, pushes the catalog and attention-recovery branches atomically without force, and verifies both remote commit IDs. It performs no training, submission, suspension or deletion. The bundle delivery includes the exact invocation. Existing owner code on main stays on main; historical workflows link to their pinned versions rather than silently overwriting those owners.
