# Publication validation — 2026-11-30

| Check | Result |
|---|---|
| Patch protocol/training tests | 10 passed, including actual CPU ConvNeXt gradients, complete tile visitation, held-out selection/refit and mid-epoch resume equivalence |
| Worker native-runtime bootstrap tests | 5 passed; mocked OS-install/import failure paths, no shared-environment changes |
| Separate attention recovery regression | 1 passed; killed/restarted frozen and fine-tuning stages, compared outputs/weights/optimizer state |
| Publication tests | 4 passed; archived source hashes, exclusion of secrets/data/symlinks, launcher dispatch, and real local-Git publication/retry/remote-ref verification |
| Catalog links and shell syntax | Passed local links and bash -n for all catalog shell scripts |
| Git staged whitespace/source byte checks | Passed |

No GPU training or RunAI scheduler operation was performed in this publishing workspace. The successful real-data ConvNeXt workers0 CUDA smoke is established by Carlos's earlier RunAI terminal output; it is not rerun here. Planned Swin and the new catalog-v1 launcher still require their own real-data CUDA smoke. The attention recovery branch is preserved separately, not installed over active code. GitHub publication is complete only after an authenticated push and matching ls-remote verification; a local commit or bundle alone does not establish publication.
