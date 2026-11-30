# Half A matched resize variants

Pinned source `aa1b02b085e887c4efbbef8601fe92ec4d396412`; archive `../historical-half-a/scripts/run_hismmdm_resize_matched.sh`, `his_mmdm_resize_matched.py`, legacy `his_mmdm_batch.py`, core `his_mmdm_he_augment.py`, and `RESIZE_MATCHED.md`.

```bash
# From pinned original checkout after the initial 4,000 and crop plan exist:
bash scripts/run_hismmdm_resize_matched.sh prepare
bash scripts/run_hismmdm_resize_matched.sh submit
```

Keep the same 2,000 originals as A crop. Retain the original 4,000 resize variants and generate 12,000 more for a matched total 16,000. The earlier proposal using different additional originals was superseded. Output root: `$BASE/GBM_MGMT/hismmdm-pilot/fold-0-resize-matched-additional12000`; retained outputs stay under `fold-0-balanced-4000`. Launcher requests 0.5 GPU, saves frozen code/CLI/upstream identities and uses finite 94h workers. Known job `hismmdm-resize-matched12k-20261121-212511`; later A resize completion gate passed before B submission, but verify completion/QC receipts rather than inferring from scheduler disappearance.

Prerequisites and source-patient split restrictions are shared with A crop. No current classifier consumes these variants. Controlled future augmented arms must preserve patient/fold ancestry and compare with the same real baseline.
