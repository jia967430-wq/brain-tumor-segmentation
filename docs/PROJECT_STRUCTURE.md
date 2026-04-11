# Project Structure

## Primary Release Path (nnUNetv2)

- `run_nnunet.py`: unified entry for extract/plan/preprocess/train/predict
- `scripts/training/train_nnunet_full.py`: resilient long-run training manager
- `scripts/monitor_nnunet.py`: live status monitor (epoch/Dice/HD95/GPU)
- `scripts/export_training_metrics.py`: log parser and metric artifacts
- `scripts/inference/segment_3d_medical.py`: practical 3D inference for real cases
- `scripts/training/launch_ablation.py`: controlled ablation launcher

## 2.5D Practical Track

- `scripts/training/train_2d_slice_baseline.py`
- `scripts/training/run_25d_experiment.ps1`
- `scripts/reporting/compare_2d_vs_nnunet.py`
- `scripts/reporting/generate_advisor_report.py`
- `scripts/reporting/build_model_card.py`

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
- `docs/ADVISOR_REPORT.md`
- `docs/DEFICIENCY_CLOSURE.md`
