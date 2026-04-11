# Model Card

## Recommended Model

- **Selection**: nnUNet 3D
- **Policy**: tail-window stability first (Dice mean/std + HD95 mean/std + runtime)

## nnUNet 3D (fold0)

- Tail Dice Mean: 0.8679666666666668
- Tail HD95 Mean: 8.676779999999999
- Tail HD95 Std: 4.286693904350997
- Mean Epoch Time (s): 807.451794871795

## 2.5D Practical (fold0)

- Tail Dice Mean: 0.676516056060791
- Tail HD95 Mean: 27.534597396850582
- Tail HD95 Std: 0.0
- Mean Epoch Time (s): 83.93464580774307

## Risks

1. Cross-fold evidence incomplete.
2. HD95 instability still non-zero for both tracks.
3. Windows multiprocessing can affect reproducibility.
