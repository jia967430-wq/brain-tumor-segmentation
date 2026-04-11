# Deficiency Closure (Advisor-Focused)

This document tracks concrete actions taken to close critical project deficiencies.

## Closed / Mitigated

1. **Single-point metric bias**
   - Added stability-first reporting (`tail-window`) in:
     - `docs/ADVISOR_REPORT.md`
     - `docs/COMPARISON_2D_vs_nnUNet.md`
     - `logs/analysis/advisor_report.json`

2. **2.5D training quality gap vs earlier run**
   - Continued practical 2.5D run with tuned settings and resumed checkpoints.
   - Current practical artifacts:
     - `logs/2d_practical/fold_0/history.csv`
     - `logs/2d_practical/fold_0/summary.json`
     - `logs/2d_practical/fold_0/metrics_dashboard.md`

3. **Project layout ambiguity**
   - Reorganized scripts into clear domains:
     - `scripts/training/`
     - `scripts/reporting/`
     - `scripts/inference/`
     - `scripts/common/`

4. **Operational control weakness**
   - Added explicit pause/resume scripts for nnUNet runner:
     - `scripts/training/pause_nnunet_runner.ps1`
     - `scripts/training/resume_nnunet_runner.ps1`

5. **Learning/error recurrence not captured**
   - Added `.learnings/` tracking with initial entries:
     - `.learnings/LEARNINGS.md`
     - `.learnings/ERRORS.md`
     - `.learnings/FEATURE_REQUESTS.md`

## Remaining Gaps (Not Closed Yet)

1. HD95 volatility remains non-trivial across folds and cases.
2. Windows multiprocessing memory risk remains a known operational limitation.
3. Cross-domain generalization is not claimed; current evidence is BraTS-style only.

## Next Closure Targets

1. Add automated rolling-window summary export each 2.5D eval epoch.
2. Add threshold sweep utility for WT/TC/ET with stability objective.
3. Add final release gate that blocks "final claim" without fold completion.
