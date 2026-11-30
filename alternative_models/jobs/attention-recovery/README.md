# Separate resumable attention fix

Recovered source commit: `10507df0bf7daf9562131e98d1e919e50f150a7b`, published separately as `repro/paired-cv-resumable`. It descends from c574a18 and changes `alternative_models/engine.py`, `paired_cv.sh`, adds `recovery/state.py` and a regression test. It is not merged into this catalog's scientific engine: doing so would change the code identity of the currently running patch experiment.

The fix adds saved fine-tuning progress/resume rather than unconditionally discarding the unfinished training directory. Inspect its `alternative_models/tests/test_resume.py` and engine changes before controlled adoption. Existing c574a18 attention remains a separate historical run until its code/config/checkpoint compatibility has been verified. No automatic adoption, GPU job, or successful live migration is claimed.

To inspect in a separate persistent checkout:

```bash
git fetch origin repro/paired-cv-resumable
git worktree add --detach /workspace/persist/crivas4-microscopy/experiments/alternative-models/checkouts/attention-resumable-10507df FETCH_HEAD
```

Use the branch README and exact tests there. Preserve existing outputs before any future migration. Never run the old and new launchers as concurrent writers to one output root.
