# Brain Tumor Segmentation (BraTS, nnUNetv2)

This repository is an end-to-end, reproducible engineering project for 3D brain tumor segmentation using BraTS-style multimodal MRI and `nnUNetv2`.

It is intentionally built as a research-to-delivery pipeline, not just a training script:

- robust long-run training orchestration (state, lock, auto-recovery)
- strict quality tracking beyond best-point Dice (tail-window stability + HD95)
- practical inference for real clinical-style folders
- advisor-facing reporting and evidence-chain documentation

## Project Delivery Verdict (Strict Advisor Perspective)

- **Engineering delivery:** PASS
  - pipeline is runnable, monitored, and auditable
  - inference and web demo are usable
  - 5-fold artifacts are organized and traceable
- **Scientific claim discipline:** CONDITIONAL PASS
  - acceptable if claims emphasize stability/risk and avoid over-claiming single best epochs
  - HD95 volatility must remain explicitly documented as a limitation

In short: this is deliverable as a strong engineering/research project with honest limitation statements.

## What This Project Demonstrates About Your Ability

- You can convert raw challenge data into nnUNet-ready structure and keep dataset conventions consistent.
- You can run and recover long, failure-prone medical imaging training on Windows.
- You can build monitoring/reporting tooling that supports advisor-level scrutiny.
- You can move from model training to practical productization (CLI + web demo + visual QA).

## Current Core Artifacts

- 5-fold evidence status: `docs/EVIDENCE_5FOLD.md`
- Advisor report: `docs/ADVISOR_REPORT.md`
- Model card: `docs/MODEL_CARD.md`
- Strict mentor review: `docs/MENTOR_STRICT_REVIEW.md`
- Deficiency closure log: `docs/DEFICIENCY_CLOSURE.md`

## Environment Setup

### Conda (recommended)

```bash
conda env create -f environment.yml
conda activate brats
```

### Pip

```bash
pip install -r requirements.txt
```

## Data Layout

Expected directories:

- `D:\nnUNet_raw`
- `D:\nnUNet_preprocessed`
- `D:\brain-tumor-segmentation\nnUNet_results`

BraTS conversion helper:

```bash
python convert_brats_to_nnunet.py
```

## Training and Monitoring

Run resilient nnUNet fold runner:

```bash
python scripts/training/train_nnunet_full.py
```

Monitor fold/epoch/health snapshots:

```bash
python scripts/monitor_nnunet.py
```

Export parsed Dice/HD95 curves:

```bash
python scripts/export_training_metrics.py
```

Useful controls (env vars):

- `nnUNet_n_proc_DA`
- `NNUNET_HD95_EVERY`
- `NNUNET_HD95_VAL_BATCHES`
- `NNUNET_HD95_FULL_EVERY`
- `NNUNET_NUM_EPOCHS`

## Inference (CLI)

Single case:

```bash
python scripts/inference/segment_3d_medical.py --case-dir <CASE_DIR> --output-dir <OUT_DIR>
```

Batch cases:

```bash
python scripts/inference/segment_3d_medical.py --input-dir <CASES_ROOT> --output-dir <OUT_DIR>
```

Recommended production options:

- `--folds 0,1,2,3,4`
- `--checkpoint checkpoint_final.pth`
- `--postprocess-min-component-voxels 200`

Output files include segmentation NIfTI, per-case volume report, and preview PNG.

## Web Demo

Start local demo:

```bash
python -m streamlit run scripts/web_demo.py --server.address 127.0.0.1 --server.port 8501
```

If `streamlit` command fails, always use `python -m streamlit ...` in the active conda env.

## Visual QA and Quantitative Evaluation

Compare prediction vs ground truth for one case:

```bash
python scripts/reporting/evaluate_with_labels.py --pred <PRED_NII> --gt <GT_NII>
python scripts/reporting/make_case_comparison.py --flair <T2F_NII> --pred <PRED_NII> --gt <GT_NII> --out <OUT_PNG>
```

Generate 20 random prediction-vs-GT comparison figures:

```bash
python scripts/reporting/generate_random_comparisons.py --n 20 --output-root D:\brain-tumor-segmentation\outputs\random20
```

## Repository Structure (Key Paths)

- `run_nnunet.py`
- `scripts/training/train_nnunet_full.py`
- `scripts/monitor_nnunet.py`
- `scripts/export_training_metrics.py`
- `scripts/inference/segment_3d_medical.py`
- `scripts/web_demo.py`
- `scripts/reporting/`
- `docs/`

## Known Limitations (Must Be Stated in Defense)

- HD95 remains higher-variance than Dice in some folds/cases.
- Windows multiprocessing can still be brittle under memory pressure.
- External generalization claims should be conservative without multi-center validation.

## License

MIT (`LICENSE`)
