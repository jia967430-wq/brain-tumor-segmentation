# Release Notes v0.1.0

## Scope

First structured nnUNetv2-focused release candidate for BraTS tumor segmentation.

## Included

- Unified pipeline entry: `run_nnunet.py`
- Resilient training manager: `scripts/training/train_nnunet_full.py`
- Monitoring utility: `scripts/monitor_nnunet.py`
- Metrics export utility: `scripts/export_training_metrics.py`
- Practical inference CLI for real 3D cases: `scripts/inference/segment_3d_medical.py`
- Ablation launcher: `scripts/training/launch_ablation.py`
- CI + tests + project governance docs

## Cleanup

- Removed duplicate/obsolete launcher scripts.
- Removed legacy 2D baseline path from this release branch.
- Simplified repo scope to one primary nnUNetv2 workflow.

## Known Limitations

- Full 5-fold benchmark is not complete at tag time unless explicitly stated.
- HD95 is tracked but still variable in later training windows.

## Next Milestones

1. Finish folds 1-4.
2. Publish aggregated Dice/HD95 mean/std table.
3. Add experiment cards for each claimed result.
