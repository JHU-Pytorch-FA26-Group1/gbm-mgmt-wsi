# Initial Half A resize pilot and GPU check

Sources: existing `experiments/hismmdm-pilot/his_mmdm_he_augment.py`, archived `../historical-half-a/experiments/hismmdm-pilot/his_mmdm_batch.py` and `../historical-half-a/scripts/run_hismmdm_gpu_check.sh`. The original `hismmdm-hmu1st-pilot` branch and pinned historical A checkout preserve the upstream workflow. See the archived `RESIZE_MATCHED.md` and existing `../../REPRODUCIBILITY_2026-11-25.md` for original receipts and context.

The initial `fold-0-balanced-4000` pilot uses 2,000 training originals, balanced 1,000 per class, and two outputs per original. These 4,000 resize variants were retained in the matched 16,000 design; do not regenerate or count them twice. GPU check is bounded technical inference, not a classifier. Use the original preparer CLI `--help` and recorded batch plan/weights, not an invented replacement command. His-MMDM generation uses pretrained diffusion weights; classifier training remains separate.

Outputs/weights reside under `$BASE/GBM_MGMT/hismmdm-pilot`. Completion and QC receipts, source hashes and prior seed settings are authoritative. Historical archived scripts can have original absolute paths. This catalog intentionally does not launch or retrofit the completed pilot.
