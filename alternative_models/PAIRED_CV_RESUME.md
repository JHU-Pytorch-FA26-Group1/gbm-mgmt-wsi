# Resumable paired whole-patient attention

Recovered implementation: 10507df0bf7daf9562131e98d1e919e50f150a7b, descending from c574a18. This separate branch preserves the patient-boundary recovery implementation and its regression test. It is not evidence that the active c574a18 workspace job adopted this version.

## What it changes

`alternative_models/paired_cv.sh` exports `PAIRED_CV_RESUME=1`. `engine.py` and `recovery/state.py` save model/optimizer/RNG, stage/cycle/next-patient cursor and committed CSV byte offsets. Resume verifies plan/cache/code/runtime/settings identity and rolls back uncommitted CSV tails. Completed patient updates can be retained; a partially processed patient must be replayed. The cache path accepts only verified compatible existing state.

The one-time import of the earlier fold-0 frozen stage is deliberately narrow: exact c574a18 receipt, cache ID, best frozen cycle, settings/runtime and checkpoint hashes must match the recorded experiment. It does not offer generic migration for arbitrary old checkpoints. Never edit these checks to force a mismatched experiment to resume.

## Verification

```bash
python -m unittest alternative_models.tests.test_resume -v
```

The CPU regression forks a trainer, interrupts after durable frozen and fine-tuning patient boundaries, restarts in a fresh process, then compares predictions/audit rows, metrics except timings, best model weights and optimizer state against uninterrupted execution. This is not a real-data GPU run or a performance result.

## Controlled use

Use a separate persistent clean checkout and the existing training environment. Confirm no older launcher holds the same output lock. Preserve the original source/output/checkpoint/receipt before adoption. Source commit is part of the checkpoint identity: do not move a resumable run to a later commit merely because only documentation changed. The recovered scientific implementation is at 10507df; this branch also adds this README afterward.

The historical entrypoint `bash alternative_models/paired_cv.sh` targets `experiments/alternative-models/convnext-paired-fivefold-v1` and is an execution command, not a read-only inspection. Publishing this branch never invokes it. Do not run concurrently with the active workspace trainer. For other training/generation workflows see the separate `repro/training-job-catalog` branch's `alternative_models/jobs/README.md`.
