# CPTAC65 experiment: replace the pending full-GPU request with 0.5 GPU

The supplied status at 2026-12-04 07:17 UTC showed
`mgmt-he-cptac65-aug-full-v1` Pending with zero allocated GPU. This switch also handles
it starting before the command is run: it suspends that exact request and waits for
a terminal phase and zero GPU allocation before submitting the replacement.

## Run without editing any parameters

Place `he-cptac65-half-gpu.zip` in `/workspace/persist/crivas4-microscopy`, then:

```bash
unzip -oq /workspace/persist/crivas4-microscopy/he-cptac65-half-gpu.zip -d /workspace/persist/crivas4-microscopy
bash /workspace/persist/crivas4-microscopy/he-cptac65-half-gpu/RUN.sh switch
```

Status, including the latest dynamically selected worker log and runtime forecast:

```bash
bash /workspace/persist/crivas4-microscopy/he-cptac65-half-gpu/RUN.sh status
```

Rerunning `switch` does not duplicate an active or queued half-GPU replacement.
If submission fails after the full request is suspended, persistent data stays safe;
correct the reported scheduler/authentication problem and rerun the same command.
Use this half-GPU entry point for future restarts; the old package is historically
named/configured for a full GPU.

## What changes

- Request 0.5 GPU; retain four CPU cores and 24G CPU memory.
- New workload `mgmt-he-cptac65-aug-half-v1` (timestamped name only on an inactive retry).
- Resume the same persistent output directory:
  `/workspace/persist/crivas4-microscopy/experiments/alternative-models/he-convnext-cptac65-aug-full-v1`.
  The historical `full` directory name is retained to preserve all path/signature checks.
- Keep the exact scientific snapshot `b032b9ac6a976026e3e76027ea7e401646b2dd97`.
- Keep the existing manifest, 58,004 accepted variants, 40,000 real draws per epoch,
  patient split, batch 128, FP32, rates, loss, normalization trials and epoch budgets.
- Resume the last atomically saved model/optimizer/RNG/minibatch state if any exists.
  Unsaved work after the latest committed checkpoint can be repeated after suspension.
- Do not stop or modify the older `mgmt-he-patch-*` half-GPU experiment, workspace,
  generation jobs, source images or OneDrive.

Input hashes and the original clean scientific checkout are verified before any
scheduler mutation. Committed checkpoint files are hashed after release and recorded
under the replacement's `preserved-checkpoints.json`; they are not deserialized or
rewritten by the resource switch.

## Timing and metadata

The old benchmark (if it exists) is moved intact into the replacement run record,
with an explicit original-to-archive path mapping. Its JSON/checkpoint bytes are
preserved; historical absolute paths resolve using this recorded mapping. The
scientific phase checkpoints stay at their original paths. Benchmarking is repeated
on the actual half-GPU allocation rather than reusing full-GPU timing.

The original Python code hardcodes `gpu_request=1.0` in its hardware report. A
resource-only observer preserves that report and corrects the single allocation
field to 0.5, adds the actual allocation receipt link, and retains the original value
as `original_code_declared_gpu_request`. It never changes the scientific run config,
model, optimizer, RNG, patient split, selected epochs or metrics. The immutable
original plan remains historical; the new `current-allocation.json` and per-record
`allocation.json` document the authorized resource amendment.

The original 72-hour worker limit and absolute Tuesday December 8, 2026 noon Eastern
(17:00 UTC) deadline remain. The new benchmark supplies an updated forecast. No
assumption of linear speedup/slowdown is made. If scientific training has not begun,
the original conservative admission check can reject a budget that no longer fits;
it does not silently drop variants, patients or scoring to fit the deadline.

Both resource control files are copied into the new persistent RunAI record and
SHA-pinned there. A scientific worker lock prevents moving benchmark files while
another process owns training. Authentication/unknown scheduler status stops safely.
No packages, shared environments or scientific Git worktrees are edited.

These controls use only Python's standard library; GPU computation starts exclusively
inside the separate RunAI worker through the existing launcher.

## Publish the resource controls

To preserve these helper scripts and this README in the team repository, using the
saved GitHub authentication:

```bash
bash /workspace/persist/crivas4-microscopy/he-cptac65-half-gpu/RUN.sh publish
```

This creates/updates `repro/he-cptac65-half-allocation`. It does not merge anything
or change the checkout used by training. Resource-control source files are under
`alternative_models/jobs/he-cptac65-half-allocation/` on that branch.
