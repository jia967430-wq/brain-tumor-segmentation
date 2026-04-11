# Release Checklist

## A. Project Hygiene

- [x] `README.md` reflects actual current status
- [x] `LICENSE`, `CONTRIBUTING.md`, `SECURITY.md` exist
- [x] No obsolete scripts duplicated for same purpose
- [x] Release scope is single-path (nnUNetv2) and documented
- [x] `.gitignore` excludes heavy artifacts and local caches

## B. Reproducibility

- [x] `environment.yml` and `requirements.txt` are consistent
- [x] `run_nnunet.py` works as single entry point
- [ ] At least one completed experiment card exists

## C. Quality Checks

- [x] `python -m py_compile` passes for core scripts
- [x] `pytest -q tests` passes
- [x] CI workflow present and valid

## D. Results Integrity

- [x] Metrics exported from logs (`fold0_metrics.csv/png`)
- [x] Claims in docs match metric files
- [x] No overclaiming beyond completed folds

## E. Publish Readiness

- [ ] Tag release version
- [ ] Add release notes (scope, known limitations, next milestones)

## Blocking Gate (Must finish before public release claim)

- [ ] folds 1-4 completed and summarized (mean/std Dice + HD95)
- [ ] 2.5D tail-window stability documented (mean/std Dice + HD95) with artifact links
- [ ] `docs/ADVISOR_REPORT.md` and `docs/DEFICIENCY_CLOSURE.md` updated in final pre-release pass
- [ ] `docs/EVIDENCE_5FOLD.md` shows Evidence complete = YES
