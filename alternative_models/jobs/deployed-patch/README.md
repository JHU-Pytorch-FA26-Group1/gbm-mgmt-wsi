# Exact deployed patch-job recovery scripts

These are byte-preserved originals listed in `../source_manifest.json`. They use the persistent base `/workspace/persist/crivas4-microscopy`, the fixed scientific checkout `he-patch-1614c6fa30b0c4542a75a0f9ac53993a944e36e6`, and existing output root `experiments/alternative-models/he-patch-convnext-v2-t-v1`. They are intentionally experiment-specific.

| File | Purpose / status | Invocation |
|---|---|---|
| `run_patch_inprocess.sh` | Deployed recovery from DataLoader IPC failure; original 0.25 GPU; workers=0, batch=32 | `bash run_patch_inprocess.sh submit` |
| `return_patch_to_half_gpu.py` | Used to suspend the queued full request and resume the same checkpoints on 0.5 GPU | `python3 return_patch_to_half_gpu.py --rate` for read-only measurement |
| `switch_patch_to_half_gpu.py` | Earlier prepared quarter-to-half utility; superseded by half-return for this run | Historical; do not execute just to measure rate |
| `switch_patch_to_full_gpu.py` | Newest full-GPU migration; supports the half-return source; independent verified full-run/code snapshot before submission | `python3 switch_patch_to_full_gpu.py --rate` reads rate; without flag migrates |
| `repair_patch_inventory_paths.py` | One-time native-fix checkout relocation; verified input bytes identical before rewriting startup metadata | Historical recovery only; do not use to bypass a real input mismatch |

Current observed workload is `mgmt-he-patch-convnext-v2-t-workers0-half-return`. Original native/worker=2 attempt failed; in-process CUDA smoke passed before real five-fold CV began. Full-GPU request queued for insufficient resources; return-to-half preserved checkpoint epoch 1 / 5,400 updates. This was a migration receipt, not a completed epoch. Measured half throughput was about 91 training patches/s; validation, later fine-tuning and all five folds have additional cost.

These utilities are not automatic resource scalers. Commands without `--rate` can suspend this experiment's jobs and submit replacements. They verify expected source/checkpoint/settings identities, wait for release, keep output paths, and avoid duplicate fixed-name workloads. They do not stop attention or generation. Latest full migration copies the complete run plus tracked scientific code into `experiments/alternative-models/preserved-runs/`, hashes the independent copy, and resumes the same original live paths; do not replace the original roots with backup paths. Historical half scripts retain the original run and a checkpoint backup but do not implement the newest independent complete-run snapshot.

Recovery prerequisites: existing saved RunAI login, original code checkout and launcher (`$BASE/run_patch_inprocess.sh`), training venv, existing data/ROI and progress files. Copying these files into Git does not install them at `$BASE`, relocate the active code, or execute them. Review the fixed workload names and receipts before any future migration.
