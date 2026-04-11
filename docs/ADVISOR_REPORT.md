# Advisor Report (Strict Review)

## Verdict

- **Can this be delivered?** Yes, as an engineering-focused medical imaging project.
- **Can this be over-claimed as a finished clinical-grade model?** No.

## What is strong

1. Training/inference/reporting are connected as one workflow, not isolated scripts.
2. 5-fold evidence artifacts exist and are traceable (`docs/EVIDENCE_5FOLD.md`).
3. Practical usability exists (CLI inference, web demo, visual comparison scripts).
4. The project includes both a 3D main model and a 2.5D comparison track (`docs/COMPARISON_2D_vs_nnUNet.md`).

## What is weak

1. HD95 is still unstable on some folds/cases.
2. Windows multiprocessing reliability is better than before but still a risk.
3. 2.5D path is useful for speed checks but not final quality choice.

## Required defense language

- Do not report only best Dice checkpoints.
- Always pair Dice with HD95 and mention variance.
- Keep claims scoped to BraTS-style data and current experiment setup.

## Supporting files

- `docs/EVIDENCE_5FOLD.md`
- `docs/MODEL_CARD.md`
- `docs/MENTOR_STRICT_REVIEW.md`
- `logs/analysis/five_fold_evidence.json`
