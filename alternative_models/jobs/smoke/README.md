# Technical training smoke and benchmark jobs

Entrypoints: `alternative_models/whole_patient_smoke.py`, `real_data_smoke.py`, `benchmark.py` and `patch_level/cli.py smoke`. Setup scripts: `setup_gpu_env.sh`, `setup_training_env.sh`, `dependency_preflight.py`; `REAL_DATA_SMOKE.md` supplies the deployment commands. Inspect each CLI `--help` using its documented environment before running; these tests can allocate GPU memory and read real image pixels.

The whole-patient mathematical smoke checks global pooling/chunk gradient equivalence; the real-data smoke checks actual reader, normalization, pretrained ConvNeXt, frozen/final-stage gradients and patient outputs. Patch workers0 smoke checks its distinct patch loss, aggregation, optimizer and checkpoint path. It is bounded to a tiny patient/tile selection and must set `valid_for_results: false`.

Known patch attempt outcomes: native imports first failed for libxcb, bootstrap then fixed imports; workers=2 subsequently failed DataLoader IPC. Workers=0 passed actual ConvNeXt CUDA smoke and full CV began. The tiny smoke AUROC/accuracy (including 0.0 on four outer smoke patients) is not a performance estimate. Its peak memory is a technical observation, not a full-data memory guarantee. A planned Swin run requires its own smoke.

CPU unit tests are separate from GPU smoke. Publication checks do not submit training. Final quality requires untouched outer-patient predictions and coverage, not a smoke completion flag.
