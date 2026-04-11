# Experiment Card: Fold0 Baseline

## Metadata

- Date: 2026-04-08
- Author: project-maintenance
- Commit hash: pending-release-commit
- Branch: master

## Environment

- Python: `D:\kk\conda\envs\brats\python.exe`
- Torch/CUDA: `torch 2.6.0+cu124`
- GPU: RTX 4070 SUPER 12GB
- OS: Windows

## Dataset

- Dataset ID/name: `001 / Dataset001_BraTS`
- Split/fold: `fold_0`
- Number of cases: `1251` (split file driven)

## Command

```bash
python scripts/training/train_nnunet_full.py
```

## Runtime Config

- Trainer: `nnUNetTrainer`
- Config: `3d_fullres`
- Epoch budget: default nnUNet schedule
- `nnUNet_n_proc_DA`: auto-reduced to `1` on RAM-worker crash
- `NNUNET_HD95_EVERY`: `1`
- `NNUNET_HD95_VAL_BATCHES`: `20`
- `NNUNET_HD95_FULL_EVERY`: `10`

## Outputs

- Log path: `nnUNet_results/Dataset001_BraTS/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/training_log_2026_4_8_12_56_36.txt`
- Checkpoint path: `nnUNet_results/Dataset001_BraTS/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/checkpoint_best.pth`
- Metrics CSV: `logs/fold0_metrics.csv`
- Plot path: `logs/fold0_metrics.png`

## Results (Observed)

- Best Dice mean: `0.8907` (epoch 31)
- Best HD95 mean: `2.8995` (epoch 35)
- Last-10 Dice mean: `0.8677`
- Last-10 HD95 mean/std: `9.0705 / 4.0931`
- Mean epoch time: `816.43s` (late window)

## Notes

- Failure mode: intermittent RAM-worker crashes on Windows multiprocessing.
- Interpretation: strong single-epoch results exist, but HD95 stability remains insufficient for final claim.
- Next action: complete folds 1-4 and aggregate mean/std for release benchmark table.
