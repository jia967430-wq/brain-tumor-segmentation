# Mentor Strict Review

## Overall Verdict

This repository is now a credible **engineering-ready research project**, but not yet a final benchmark publication package.

Current status:

- Engineering maturity: improved to **good**.
- Reproducibility: **moderate**, needs full 5-fold completion and pinned experiment cards.
- Scientific claims: should remain **conservative** until cross-fold evidence is complete.

## What Was Critically Wrong

1. Hard-coded dataset assumptions in runner logic (not reusable).
2. Metric tooling was too lightweight for strict diagnostics.
3. Pipeline had duplicate/fragmented nnUNet entry scripts.
4. No minimal automated tests for core utility scripts.
5. Resume path in 2D trainer existed in CLI but was not actually functional.

## What Was Improved

1. Generalized runner checks in `scripts/train_nnunet_full.py`:
   - supports `NNUNET_DATASET_NAME`
   - optional strict dataset-size check (`NNUNET_STRICT_DATASET_CHECK`)
2. Improved metric export in `scripts/export_training_metrics.py`:
   - better validation of parsed rows
   - richer plot (time, dice, hd95, loss)
   - prints latest KPI snapshot for quick sanity check
3. Added unified nnUNet CLI entry: `run_nnunet.py`
4. Standardized release scope to a single nnUNetv2 path:
   - removed duplicate legacy launch scripts
   - unified execution entry to `run_nnunet.py`
5. Added tests and CI coverage for utility logic:
   - `tests/test_segment_3d_medical.py`
   - `tests/test_export_metrics_parser.py`
   - CI now runs `pytest`
6. Reduced release ambiguity:
   - removed duplicate legacy launch scripts
   - standardized to `run_nnunet.py` + `scripts/*`

## Strict Remaining Gaps

1. Full 5-fold experiment matrix is still incomplete.
2. HD95 variance remains high; single-epoch minima are not final evidence.
3. Need experiment manifests (seed, commit hash, env, command) for each major run.

## Required Next Milestones

1. Complete folds 1-4 and publish mean/std table.
2. Produce controlled ablation table with fixed seed and epoch budget.
3. Add experiment card template and require one card per result claim.
4. Add release tag once reproducibility checklist is satisfied.
