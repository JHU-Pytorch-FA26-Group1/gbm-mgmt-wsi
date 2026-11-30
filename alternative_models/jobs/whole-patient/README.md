# ConvNeXt whole-patient paired five-fold attention

Source/active version: [c574a18](https://github.com/JHU-Pytorch-FA26-Group1/gbm-mgmt-wsi/tree/c574a18fd9e64e196f525c87c9cbed8f744e6b04), entrypoint `alternative_models/paired_cv.sh`. The script is also present in this branch unchanged. Engine: `alternative_models/run.py`, `engine.py`, `whole_patient.py`; summary: `paired_cv_summary.py`. Read `../../WHOLE_PATIENT.md` and `../../REAL_DATA_SMOKE.md` for math and prerequisites.

Observed active in the workspace 0.25 GPU allocation, PID 1440, fold-0/qc_source fine-tune cycle 1. The paired job visits folds 0..4, QC source then tumor ROI, preparing all selected tiles, caching frozen embeddings and training the patient objective. Chunk size 32 and train tile-chunk 128 are memory controls; normalization/attention is global over the complete declared patient pool, not independent chunk labels. Patient-level loss differs from the separate weak patch classifier.

```bash
# Historical launch: do NOT rerun while the existing workspace trainer is active.
bash alternative_models/paired_cv.sh
python -m alternative_models.paired_cv_summary /workspace/persist/crivas4-microscopy/experiments/alternative-models/convnext-paired-fivefold-v1
```

Prerequisites: combined AB package, direct WSI scores, GPU training environment, configured fold-specific training reference patches and source/weight versions. Output is `$BASE/experiments/alternative-models/convnext-paired-fivefold-v1`; per-arm `prepared.ok`, `cache.ok`, `train.ok` indicate completed launcher steps, not independent evidence of overall scientific validity. The summary requires paired patient coverage. No cap and no synthetics in these arms.

Important historical limitation: c574a18 moves unfinished plan/cache/train directories to `.interrupted.<timestamp>` and starts that step again. It does not resume saved per-patient fine-tuning work. The separate [resumability fix](../attention-recovery/README.md) must not be described as deployed in this active checkout. Do not switch a live process to newer source.
