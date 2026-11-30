# Half A four-corner crop variants

Pinned complete source: `aa1b02b085e887c4efbbef8601fe92ec4d396412`; archived launcher `../historical-half-a/scripts/run_hismmdm_corners.sh`, engine `his_mmdm_corners.py`, core `his_mmdm_he_augment.py`, design `CORNERS.md` in the adjacent archived experiments directory. This includes finite benchmark and production submissions, with exact source snapshots and receipts.

From the original source checkout/persistent paths:

```bash
bash scripts/run_hismmdm_corners.sh prepare
bash scripts/run_hismmdm_corners.sh submit-benchmark '4 8'
bash scripts/run_hismmdm_corners.sh submit-run 8
bash scripts/run_hismmdm_corners.sh verify
```

Two thousand original fold-0 training tiles become 8,000 corner inputs and 16,000 planned variants (four corners times two). Crop source pixels/resize behavior must remain as recorded. User reported A crop complete; verification receipts determine completeness. Generation is inference with existing diffusion weights, not MGMT classifier training. Keep all outputs split-bound to the original patient. This is a matched design comparison, not 16,000 independent patients. Requires His-MMDM environment, upstream weights/code, persistent package and original parent plan. Use only a previously benchmarked production size.
