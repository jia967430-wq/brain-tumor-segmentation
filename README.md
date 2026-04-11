# Brain Tumor Segmentation (BraTS, nnUNetv2)

This repo is my practical BraTS segmentation workflow built around `nnUNetv2`.
It is designed for two things: reproducible experiments and usable inference output.

## Quick Results (for advisors/interviewers)

- **5-fold evidence completed:** `5/5` folds with metrics and final checkpoints (`docs/EVIDENCE_5FOLD.md`)
- **Main model track:** nnUNet 3D full-res (`scripts/training/train_nnunet_full.py`)
- **Comparison model track:** 2.5D slice baseline (`scripts/training/train_2d_slice_baseline.py`)
- **Practical deliverable:** local web demo + CLI inference (`scripts/web_demo.py`, `scripts/inference/segment_3d_medical.py`)
- **Visual QC evidence:** random prediction-vs-GT comparison pipeline (`scripts/reporting/generate_random_comparisons.py`)

## First 3 Minutes Review Path

If you only have a few minutes, check these files in order:

1. `docs/EVIDENCE_5FOLD.md` (cross-fold completion and per-fold metrics)
2. `docs/COMPARISON_2D_vs_nnUNet.md` (3D vs 2.5D trade-off)
3. `docs/ADVISOR_REPORT.md` (strict strengths/risks judgment)
4. `scripts/web_demo.py` (usable demo entry point)

Important: this project is **not** only nnUNet.
It has two model tracks plus a demo layer:

- 3D nnUNet (main model track)
- 2.5D slice model (efficiency/robustness comparison track)
- Web demo for case-folder inference and quick visual inspection

What is included:

- long-run training runner with lock/state/recovery on Windows
- fold monitoring and metric export (`Dice` + `HD95`, not only best epoch)
- inference CLI for real case folders (4 MRI modalities)
- 2.5D practical baseline training pipeline
- 3D vs 2.5D comparison reporting
- local web demo for quick testing
- visual comparison tools (prediction vs GT overlays)

## What was actually done

- Completed fold orchestration and evidence reporting pipeline.
- Built scripts to inspect stability and export consolidated training metrics.
- Added one-click style visual QA scripts for side-by-side prediction/GT comparison.
- Added a web demo (`streamlit`) for non-command-line usage.

## Deliverables Snapshot

| Area | What is delivered | Where to check |
|---|---|---|
| Cross-fold evidence | 5-fold metrics and checkpoint coverage | `docs/EVIDENCE_5FOLD.md` |
| Model comparison | 3D nnUNet vs 2.5D speed/quality trade-off | `docs/COMPARISON_2D_vs_nnUNet.md` |
| Reproducibility | runner state/lock/recovery + monitor/export scripts | `scripts/training/train_nnunet_full.py`, `scripts/monitor_nnunet.py` |
| Inference utility | single/batch NIfTI inference + volume reports | `scripts/inference/segment_3d_medical.py` |
| Demo usability | interactive local demo for case testing | `scripts/web_demo.py` |
| Visual quality check | prediction-vs-GT comparison generation | `scripts/reporting/make_case_comparison.py` |

Main evidence files:

- `docs/EVIDENCE_5FOLD.md`
- `docs/ADVISOR_REPORT.md`
- `docs/MODEL_CARD.md`
- `docs/COMPARISON_2D_vs_nnUNet.md`
- `logs/analysis/five_fold_evidence.json`
- `outputs/random20/comparisons/` (local visual QA outputs, not tracked in git)

## Published Training Artifacts (for deep review)

To help advisors inspect the actual training process, this repo publishes representative logs/results from each fold and the 2.5D track:

- 3D fold logs:
  - `nnUNet_results/Dataset001_BraTS/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/training_log_2026_4_8_12_56_36.txt`
  - `nnUNet_results/Dataset001_BraTS/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_1/training_log_2026_4_10_11_34_11.txt`
  - `nnUNet_results/Dataset001_BraTS/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_2/training_log_2026_4_10_17_07_40.txt`
  - `nnUNet_results/Dataset001_BraTS/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_3/training_log_2026_4_10_21_13_52.txt`
  - `nnUNet_results/Dataset001_BraTS/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_4/training_log_2026_4_11_08_24_19.txt`
- exported monitoring/results:
  - `logs/fold0_metrics.csv`
  - `logs/fold0_metrics.png`
  - `logs/train_state.json`
  - `logs/analysis/five_fold_evidence.json`
- 2.5D artifacts:
  - `logs/2d_practical/fold_0/history.csv`
  - `logs/2d_practical/fold_0/summary.json`
  - `logs/2d_practical/fold_0/comparison_report.json`
  - `logs/2d_practical/fold_0/comparison_dashboard.png`

## Model Tracks

### 1) nnUNet 3D (primary)

- Script: `scripts/training/train_nnunet_full.py`
- Target: strongest segmentation quality and fold-level evidence
- Monitoring: `scripts/monitor_nnunet.py`, `scripts/export_training_metrics.py`

### 2) 2.5D slice baseline (comparison)

- Script: `scripts/training/train_2d_slice_baseline.py`
- Purpose: compare speed/efficiency vs 3D track
- Comparison report: `scripts/reporting/compare_2d_vs_nnunet.py`

This track is kept intentionally, because the project goal includes quality-vs-efficiency analysis, not only one-model training.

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

Output files include segmentation NIfTI, per-case volume report, and preview PNG.

Note on label IDs:

- some exports use BraTS-style ET label `4`
- some runs produce ET as label `3`
- this project handles both in reporting

## Web Demo

Start local demo:

```bash
python -m streamlit run scripts/web_demo.py --server.address 127.0.0.1 --server.port 8501
```

If `streamlit` command fails, always use `python -m streamlit ...` in the active conda env.

Demo script path:

- `scripts/web_demo.py`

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
