# Separate team He-style whole-tissue tile trainer

Already present on `main` at `65dce948bbc71054ac90590f665a355a0b032f5b`: `training/tile_run.py`, `training/run.py`, `configs/he2024.yaml`, owner README. This is separate from our running `alternative_models/patch_level` tumor-selected adaptation. Do not state that the team repository had no tile trainer.

The configuration documents this command, run from the pinned owner checkout and its documented environment:

```bash
python -m training.run train --config configs/he2024.yaml --backbone swin_v2_t --fold 0
```

Repeat only the intended canonical folds after checking existing outputs. See the [exact configuration](https://github.com/JHU-Pytorch-FA26-Group1/gbm-mgmt-wsi/blob/65dce948bbc71054ac90590f665a355a0b032f5b/configs/he2024.yaml) and [team README](https://github.com/JHU-Pytorch-FA26-Group1/gbm-mgmt-wsi/blob/65dce948bbc71054ac90590f665a355a0b032f5b/README.md) for package paths, tile budget, sampler, batch size, scheduler, early stopping, normalization and output directories. Do not substitute our defaults. Config includes Swin Tiny input256, class-balanced tile budgets, AdamW/warmup-cosine/mixed precision and Vahadane. Its whole-tissue mode is not our >=0.5 direct-WSI tumor filter.

Owner validation options have different scientific meaning: `held_out` uses outer validation for selection and must be marked optimistic, `inner` selects inside training, `none` uses a fixed budget. `--fold final` fits TCGA and scores CPTAC once; do not use external scores to tune it. No execution/completion evidence for this owner workflow is established by this catalog. Use its version-specific documentation rather than assuming our mid-epoch resume and migration guarantees apply.
