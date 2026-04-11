# Interview Brief

## 1) What this project does

This project builds a practical brain tumor segmentation pipeline for BraTS-style 3D MRI using nnUNetv2.
It focuses on two complementary quality axes:

- Region overlap quality (`Dice`)
- Boundary quality (`HD95`)

## 2) Why it is not just "running baseline code"

I added production-like experiment control around nnUNet:

- resilient training runner with retry/lock/state persistence
- live monitor for fold/epoch/log staleness/GPU/disk
- HD95-aware metric extraction and plotting pipeline
- practical real-case inference tool producing segmentation + volumetric report + visualization

This turns a raw training script into an auditable workflow.

## 3) Key files to inspect quickly

- `run_nnunet.py`: unified nnUNet entry
- `scripts/training/train_nnunet_full.py`: long-run fault-tolerant training orchestration
- `scripts/monitor_nnunet.py`: runtime observability
- `scripts/export_training_metrics.py`: metric aggregation/plotting
- `scripts/inference/segment_3d_medical.py`: practical inference for real 3D cases

## 4) Current result interpretation

- Fold0 has strong peak metrics (good Dice and low HD95 points)
- HD95 variance still exists across late epochs
- Therefore: final benchmark claims are deferred until folds 1-4 complete

This demonstrates I can distinguish "best-case number" from "statistically reliable conclusion".

## 5) What this proves about my engineering ability

- I can debug unstable long-running ML training workflows.
- I can build reproducible and monitorable pipelines, not just model code.
- I can package research output into a tool that is usable by others.

## 6) Suggested demo flow (5 minutes)

1. Show current training state:

```bash
python scripts/monitor_nnunet.py
```

2. Show practical inference interface:

```bash
python scripts/inference/segment_3d_medical.py --help
```

3. Open `logs/fold0_metrics.csv` and explain Dice vs HD95 tradeoff.
