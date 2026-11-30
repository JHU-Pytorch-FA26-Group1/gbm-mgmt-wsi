# Half B matched resize variants

Status: Last observed Running as hismmdm-halfb-resize-20261125-221003 at 0.5 GPU. No later completion is established here.

Entrypoint `scripts/run_hismmdm_half_b.sh`; implementation `alternative_models/half_b_generation.py`, `half_b_package.py`; detailed protocol `../../HALF_B_GENERATION.md`. Source preparation/protocol records are committed under `alternative_models/records/half-B-fold0`. B source package transfer verified all 262 manifest SHA-256 entries before publication.

```bash
# Read-only checks before any further submission:
bash scripts/run_hismmdm_half_b.sh validate
bash scripts/run_hismmdm_half_b.sh status
bash scripts/run_hismmdm_half_b.sh a-status
# Only if the intended job is absent and the same-arm release gates pass:
bash scripts/run_hismmdm_half_b.sh submit-resize
```

Prepare/record runs were already completed. Each half uses 2,000 training originals, 1,000 per class. B has 16,000 resize plus 16,000 crop variants planned, matched to the A design engines and counts. Root `$BASE/GBM_MGMT/hismmdm-pilot/half-B-fold-0-matched-32000`; per-job frozen code and persistent logs live under `runai/`. Crop requests 1 GPU, resize 0.5, CPU4/memory16G, finite 94h worker. A completion plus same-arm live allocation/duplicate gates precede submission. Worker follows inference with the existing blur-10 QC; do not change established QC policies.

Preserve exact provenance bytes/CSV line endings and recorded SHA-256 identities. No new patient labels, classifier training or automatic five-fold synthetic eligibility is implied. Current patch CV is real-only and need not wait for resize generation. A stopped job is not proof of complete variants; use validated output counts/QC receipts.
