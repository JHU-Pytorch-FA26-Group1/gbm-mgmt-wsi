# Frozen-feature screens

Scripts for screening pretrained encoders on frozen tile embeddings, without fine-tuning. Experimental: kept on the `frozen-feature-screen` branch, not merged.

`embed_variants.py` embeds every TCGA patient's evaluation pool (the training pipeline's seeded draw, so `--tiles 128` is a subset of `--tiles 1000`) with swin, convnext, phikon, phikonv2, uni, virchow and virchow2, stain-normalized and raw, and writes `tiles_<encoder>_<stain>.npy`, `tiles_meta.csv` and `embed_record.json`. `--reference-meta` and `--tumor-list` add `in_reference` and `in_tumor` markers so later screens can use those subsets without re-embedding. UNI, Virchow and Virchow2 are gated on Hugging Face and need `HF_TOKEN`.

`screen_ideas.py` scores patient-level summaries (mean, mean plus spread, hospital-centered mean) with a standardized ridge on the repo's folds (and a second fold file with `--site-folds`), against a family-wise permutation null from seeded label shuffles. `--reference-only --compare earlier/screen_results.csv` is the reproduction check against an earlier run.

`screen_tiles.py` does the tile-level ridge and 8 tissue-cluster means with the same shuffles and the same null.

All three run from the repo root, for example `python experiments/frozen_features/screen_ideas.py --dir incoming/frozen_probe --perms 1000 --tumor-only --tag _tumor`. Tests: `tests/test_frozen_features.py`.
