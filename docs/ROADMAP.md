# Roadmap

## Phase 1: Reliability Baseline (In Progress)

- [x] Resilient training runner with retry and lock.
- [x] Monitor script with fold/epoch/Dice/HD95/GPU visibility.
- [x] Metrics export (CSV + plot).
- [ ] Reduce recurrent dataloader RAM-worker crashes further.

## Phase 2: Metric Stability

- [x] Complete fold0 to target epoch budget.
- [ ] Quantify rolling-window stability (Dice/HD95/time).
- [ ] Add deterministic evaluation checkpoints (every N epochs).

## Phase 3: Cross-Fold Benchmark

- [ ] Train folds 1-4 with same protocol (in progress via background runner).
- [ ] Aggregate mean/std for Dice and HD95 across folds.
- [ ] Publish reproducible benchmark table in README.

## Phase 4: Ablation and Optimization

- [ ] Loss ablation: baseline vs Dice+CE variants.
- [ ] Efficiency ablation: `nnUNet_n_proc_DA`, HD95 sampling strategies.
- [ ] Document cost/performance trade-off.

## Phase 5: Release Quality

- [x] Add CI checks for script syntax/static checks.
- [ ] Add release notes and versioned model cards.
- [ ] Tag a stable release with reproducibility commands.
