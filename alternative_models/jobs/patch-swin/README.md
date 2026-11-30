# Tumor-selected Swin V2 Tiny patch comparison

Status: planned; no real-data Swin patch CUDA run or results are established by this publication. Use the same complete selected pool, five patient folds, inner split, epoch budgets, augmentation, normalization and scoring as ConvNeXt. The shared owner backbone factory supplies Swin V2 Tiny; this is not the paper's [2,2,18,2] Swin Small.

From a clean persistent checkout, after the intended allocation is available:

```bash
bash alternative_models/jobs/patch/run_job.sh preflight swin_v2_t
bash alternative_models/jobs/patch/run_job.sh submit swin_v2_t
```

The default new output is `he-patch-swin-v2-t-catalog-v1`, using a separate fixed job name and 0.5 GPU. A bounded real-data Swin smoke must pass before CV starts. ConvNeXt smoke does not verify Swin memory/gradients. Do not change learning rates based on outer held-out scores; any later tuning requires the same training-only selection protocol and a new recorded configuration.

## Scientific behavior and outputs

See [full protocol](../../patch_level/README.md). This is a real-only He-style adaptation: tumor fraction >=0.5, every retained training patch once per epoch, patch BCE, confidence-weighted patient aggregation across the entire selected pool. The observed pool contains 993,365 selected TCGA tiles out of 1,438,870 QC tiles; 151 canonical patients remain in the ledger. Availability is recorded per patient. No attention, synthetic variants or CPTAC image training is used.

The new catalog launcher uses batch 32 / workers=0, a frozen-head stage (LR 1e-4), then final-stage encoder/head LRs 1e-6/1e-5, inner patient-loss stopping (10/1e-4), maximum 20+180 epochs, selected-budget outer refit and the five fixed patient folds. Persistent outputs include `preflight/input_inventory.json`, technical `smoke-workers0/summary.json`, `cv/fold-N/` checkpoints/predictions/metrics and final `cv/summary.json`. Check `complete`, `folds`, `full_fivefold`, `valid_for_results` and coverage before reporting results. Atomic progress saves weights, optimizer, RNG and next minibatch every 200 updates and epoch end. A worker has a 94-hour limit; five-fold CV may need checkpointed continuation beyond one allocation.

Prerequisites: persistent package AB_qc-v5, completed direct-wsi-roi-v1 scores, training Python environment, clean persistent source checkout, saved RunAI login and available quota. Native libraries are checked/repaired inside the worker pod; smoke failure blocks CV. The catalog launcher is new orchestration tested locally for syntax/dispatch; the real CUDA smoke has only been observed for the deployed ConvNeXt workers0 launcher.
