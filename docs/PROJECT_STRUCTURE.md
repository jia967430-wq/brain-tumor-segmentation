# Project Structure

## Primary Release Path (nnUNetv2)

- `run_nnunet.py`: unified entry for extract/plan/preprocess/train/predict
- `scripts/train_nnunet_full.py`: resilient long-run training manager
- `scripts/monitor_nnunet.py`: live status monitor (epoch/Dice/HD95/GPU)
- `scripts/export_training_metrics.py`: log parser and metric artifacts
- `scripts/segment_3d_medical.py`: practical 3D inference for real cases
- `scripts/launch_ablation.py`: controlled ablation launcher

## Legacy Baseline

Legacy 2D baseline path has been removed from the release branch to keep scope clear.
If needed, reintroduce it in a dedicated branch (`baseline-2d`).

## Documentation

- `docs/INFERENCE_GUIDE.md`
- `docs/MENTOR_STRICT_REVIEW.md`
- `docs/ROADMAP.md`
- `docs/EXPERIMENT_CARD_TEMPLATE.md`
- `docs/RELEASE_CHECKLIST.md`
- `docs/RELEASE_NOTES_v0.1.0.md`
