# Tumor-selected ConvNeXt V2 Tiny patch classifier

Status: real five-fold run observed active on 0.5 GPU as `mgmt-he-patch-convnext-v2-t-workers0-half-return`. The active scientific code is frozen at 1614c6fa; do not replace it with this publication checkout. Its existing output is `$BASE/experiments/alternative-models/he-patch-convnext-v2-t-v1`. Monitor its saved log/checkpoints or use `python3 "$BASE/return_patch_to_half_gpu.py" --rate`. Do not submit a duplicate while it is active.

For a deliberately separate future reproduction from this clean persistent checkout:

```bash
bash alternative_models/jobs/patch/run_job.sh preflight convnext_v2_t
# Explicitly allocate a NEW job only when intended:
bash alternative_models/jobs/patch/run_job.sh submit convnext_v2_t
```

This new launcher uses output `he-patch-convnext-v2-t-catalog-v1` and a separate fixed scheduler name. GPU defaults to 0.5; set `PATCH_GPU_PORTION=1` before an explicit submission to request a full GPU. This flag does not migrate the existing active run. Model initialization is `timm/convnextv2_tiny.fcmae_ft_in22k_in1k`; updating its pretrained stages is fine-tuning. Compare with Swin after preserving the same patient protocol.

## Scientific behavior and outputs

See [full protocol](../../patch_level/README.md). This is a real-only He-style adaptation: tumor fraction >=0.5, every retained training patch once per epoch, patch BCE, confidence-weighted patient aggregation across the entire selected pool. The observed pool contains 993,365 selected TCGA tiles out of 1,438,870 QC tiles; 151 canonical patients remain in the ledger. Availability is recorded per patient. No attention, synthetic variants or CPTAC image training is used.

The new catalog launcher uses batch 32 / workers=0, a frozen-head stage (LR 1e-4), then final-stage encoder/head LRs 1e-6/1e-5, inner patient-loss stopping (10/1e-4), maximum 20+180 epochs, selected-budget outer refit and the five fixed patient folds. Persistent outputs include `preflight/input_inventory.json`, technical `smoke-workers0/summary.json`, `cv/fold-N/` checkpoints/predictions/metrics and final `cv/summary.json`. Check `complete`, `folds`, `full_fivefold`, `valid_for_results` and coverage before reporting results. Atomic progress saves weights, optimizer, RNG and next minibatch every 200 updates and epoch end. A worker has a 94-hour limit; five-fold CV may need checkpointed continuation beyond one allocation.

Prerequisites: persistent package AB_qc-v5, completed direct-wsi-roi-v1 scores, training Python environment, clean persistent source checkout, saved RunAI login and available quota. Native libraries are checked/repaired inside the worker pod; smoke failure blocks CV. The catalog launcher is new orchestration tested locally for syntax/dispatch; the real CUDA smoke has only been observed for the deployed ConvNeXt workers0 launcher.
