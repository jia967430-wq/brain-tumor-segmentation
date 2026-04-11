# Training Artifacts Index

This index points to concrete training/monitoring/result files so reviewers can inspect process details directly.

## 3D nnUNet Fold Logs

- `nnUNet_results/Dataset001_BraTS/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/training_log_2026_4_8_12_56_36.txt`
- `nnUNet_results/Dataset001_BraTS/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_1/training_log_2026_4_10_11_34_11.txt`
- `nnUNet_results/Dataset001_BraTS/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_2/training_log_2026_4_10_17_07_40.txt`
- `nnUNet_results/Dataset001_BraTS/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_3/training_log_2026_4_10_21_13_52.txt`
- `nnUNet_results/Dataset001_BraTS/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_4/training_log_2026_4_11_08_24_19.txt`

## Aggregated Training Metrics

- `logs/fold0_metrics.csv`
- `logs/fold0_metrics.png`
- `logs/train_state.json`
- `logs/analysis/five_fold_evidence.json`
- `logs/analysis/advisor_report.json`

## 2.5D Comparison Track

- `logs/2d_practical/fold_0/history.csv`
- `logs/2d_practical/fold_0/summary.json`
- `logs/2d_practical/fold_0/comparison_report.json`
- `logs/2d_practical/fold_0/metrics_dashboard.md`
- `logs/2d_practical/fold_0/comparison_dashboard.png`

## Notes

- Raw medical images and heavy checkpoints are not published here to keep the repository lightweight.
- These artifacts are sufficient to audit training dynamics, stability trends, and final fold-level evidence.
