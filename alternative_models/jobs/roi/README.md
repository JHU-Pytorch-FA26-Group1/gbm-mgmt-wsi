# Direct-WSI tumor segmentation inference prerequisite

Entrypoints `alternative_models/run_wsi_roi.py`, `roi_checkpoint.py`, `roi_preview.py`; deployment/restart instructions are in `../../REPRODUCIBILITY_2026-11-25.md`. The original base-level `run_wsi_roi.py` was archived identically in this repository. It is inference, not MGMT training. Current patch jobs consume existing `$BASE/experiments/alternative-models/direct-wsi-roi-v1` score files and do not rerun segmentation.

Checkpoint: MONAI MIE2025 GBM U-Net `model_v3.onnx`, SHA-256 `d4aef23368e1cfb3d444ecdcefc8d67376e617b19c775c4ed71fe249abfee845`. See committed checkpoint license/provenance in `alternative_models/records`. Original WSI slides are under `$BASE/GBM_MGMT` retaining the Google Drive tree; verified inventory was 524 SVS / 176.988 GiB. Do not reconstruct WSI by interpolating missing tiles. Direct WSI reading at the recorded physical scale supplies model context.

The deployment reads 1024px blocks at 0.5 mpp, scores central regions and maps probabilities to existing 224px package coordinates. Segmentation normalization and classifier normalization differ; retain the recorded transforms. Scores are per-slide atomic outputs; interrupted partial-slide work restarts that slide. The classifier joins by exact patch/slide/patient/fold coordinates and keeps tumor fraction >=0.5. Missing scores do not silently disappear.

The repaired contiguous preview selected eight training patients (four A/four B), two separated intact regions each, for pathologist verification. Sampling used geometry before predictions, never filled absent neighbors. Successful inference/tests establish technical feasibility, not anatomical tumor accuracy. Do not turn exploratory review into a validated sensitivity claim.
