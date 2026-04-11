# 2.5D Slice Baseline vs nnUNet (3D)

## Headline Comparison

| Model | Best Dice Mean | Best HD95 | Tail-10 Dice Mean | Tail-10 HD95 Mean | Tail-10 HD95 Std | Mean Epoch Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| nnUNet 3D (fold0) | 0.8907 | 2.7173 | 0.8680 | 8.6768 | 4.5186 | 779.99 |
| 2.5D Slice Baseline | 0.7078 | 17.3622 | 0.6135 | 36.7830 | 17.6158 | 83.93 |

## Delta (2.5D - nnUNet)

- Dice delta: `-0.1829`
- HD95 delta (lower is better): `-14.6449`

## Key Differences

- 3D nnUNet uses volumetric context and is generally stronger on boundary consistency and small structure continuity.
- 2.5D slice model is much lighter and more deployable on limited compute, with faster iteration and lower memory pressure.

## Pros and Cons

### nnUNet 3D
- **Pros**: better global spatial consistency, stronger boundary quality potential, standard medical segmentation baseline.
- **Cons**: heavy GPU/VRAM requirement, slower experimentation, longer convergence.

### 2.5D Slice Baseline
- **Pros**: low compute friendly, leverages neighbor-slice context, faster iteration than full 3D.
- **Cons**: still weaker global 3D consistency than volumetric models, HD95 volatility can remain high in hard ET boundaries.

## Notes on Fairness

- nnUNet metrics are from full volumetric pipeline (`logs/fold0_metrics.csv`).
- 2.5D baseline metrics are from practical slice-context validation subset (`logs/2d_practical/fold_0/summary.json`).
- This table includes stability terms (tail-10 mean/std), not only single best points.

## Stability-Focused Interpretation

- 2.5D improved substantially versus earlier run quality, but still trails nnUNet in both Dice and HD95.
- 2.5D tail-window HD95 standard deviation (`17.6158`) indicates boundary instability remains non-trivial.
- For low-compute settings, 2.5D offers strong speed advantage (~84s/epoch vs ~780s/epoch) at clear quality cost.

## Visualization Artifacts

- Dashboard plot: `D:\brain-tumor-segmentation\logs\2d_practical\fold_0\comparison_dashboard.png`
