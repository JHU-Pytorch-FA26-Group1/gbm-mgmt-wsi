# Per-fold source recovery and supervised Swin GPU handoff

This is a separate add-on to `tcga-mde-149`; the original MMD simulation code,
its files and existing output/checkpoints are not modified. No new tests,
inventory, benchmark, feature extraction or analysis were executed for this
delivery. The user runs the supplied checks and GPU work in RunAI.

## Corrections

The failed Swin preflight wrongly required every fold's recorded source map
to match the recovered fold-0 snapshot. The corrected code recovers each fold
individually, checks every recorded SHA256 and verifies that fold's canonical
labels, folds, plan and stain reference. It can recover exact blobs from local
Git or an existing live file whose SHA256 matches exactly. It never accepts a
near match, ignores a recorded hash or overwrites a training checkout.

Before a fold's native model/pixel execution, Python's application modules are
unloaded and that fold's snapshot is activated. Merely changing sys.path would
incorrectly reuse the previous fold's engine from sys.modules. All third-party
libraries remain loaded. Native cached ConvNeXt probes run per fold before any
Swin images for that fold are encoded. The original tolerances are unchanged.
No stain fitting or class-label-dependent transform is added.

## Run unchanged

Place this directory at `/workspace/persist/crivas4-microscopy/tcga-mde-149-handoff`.

```bash
bash /workspace/persist/crivas4-microscopy/tcga-mde-149-handoff/RUN.sh test
bash /workspace/persist/crivas4-microscopy/tcga-mde-149-handoff/RUN.sh check
bash /workspace/persist/crivas4-microscopy/tcga-mde-149-handoff/RUN.sh benchmark
bash /workspace/persist/crivas4-microscopy/tcga-mde-149-handoff/RUN.sh status
```

Tests use synthetic modules and mocked process signals only. `check` recovers
and verifies all five source snapshots without signalling the trainer or
running GPU inference. Exact source unavailability remains a hard stop with a
diagnostic, not a permission bypass.

`benchmark` repeats preflight while the trainer is running. Only successful
preflight allows a pause. The current attention coordinator is discovered from
`convnext-paired-fivefold-v1/parallel-current.json`, with PID/start token,
command and --record checks. No historical PID is blindly used. Its CPU worker
descendants are also paused, preventing new preprocessing work during the GPU
handoff. Its RAM state and CUDA allocation are retained. No process is killed
or restarted to pause training.

The Swin worker can exempt only this receipt's identity-matched, stopped
trainer processes from the existing busy-GPU check. Another active GPU process
still blocks execution. The benchmark does not start full image encoding.

The same training process is resumed after normal exit, Python error,
Ctrl+C/termination or time limit. A detached watchdog attempts recovery if the
controller disappears. The Swin process is terminated before the trainer is
resumed. Receipts verify that the same trainer PID/start identity is running.
Full-workspace failure cannot preserve in-RAM state; existing disk training
checkpoints remain the separate recovery route.

The benchmark limit is 30 minutes. After reviewing its measured five-fold
projection, the optional full extraction command is:

```bash
bash /workspace/persist/crivas4-microscopy/tcga-mde-149-handoff/RUN.sh encode
```

Each encode invocation has a three-hour limit, then restores training. Repeat
the same command to resume saved patient sums/cursors. A time-limited segment
is not proof that all five folds are complete. This performs frozen Swin image
encoding, not model training, and writes no per-tile feature cache. All five
fold-local normalization targets still require forward passes; avoiding a
tile cache does not eliminate the image computation. Do not start full
extraction before inspecting the benchmark estimate.

If a controller disappeared and status shows a paused process still owned by
this handoff, run in the same workspace:

```bash
bash /workspace/persist/crivas4-microscopy/tcga-mde-149-handoff/RUN.sh resume
```

Do not run this concurrently with another handoff. Check/benchmark do not
replace the scientific feature archives; full encoding requires the original
MDE analysis to be idle, enforced by the existing scientific-input lock.
Interrupt the handoff terminal to end active Swin work; `resume` deliberately
does not take ownership away from a live controller.

## Results and publication

Handoff receipts and logs are under the existing experiment's `gpu-handoff`
folder; Swin means/cursors remain under `inputs` and `swin-stream`. The original
MDE package can use the resulting archive without editing its source files.
After both encoders are ready, use the original `RUN.sh run` for MMD analysis.
No MMD calculation is performed by this add-on.

The exact added code is in the bundled `feat/tcga-mde-149` Git branch under
`alternative_models/tcga_mde_149_handoff`. The optional explicit publication
command uses the existing GitHub login:

```bash
bash /workspace/persist/crivas4-microscopy/tcga-mde-149-handoff/RUN.sh publish
```

This pushes code only. Trainer checkpoints, patient vectors and images are not
published. The bundle includes the original fixed-N package plus this add-on;
it requires only the previously published base commit 9f36b6334fb7734b0b1d8d13dca7aad02f6b5979.
