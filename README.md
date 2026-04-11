# Brain Tumor Segmentation (BraTS, nnUNetv2)

This repo is my practical BraTS segmentation workflow built around `nnUNetv2`.
It is designed for two things: reproducible experiments and usable inference output.

What is included:

- long-run training runner with lock/state/recovery on Windows
- fold monitoring and metric export (`Dice` + `HD95`, not only best epoch)
- inference CLI for real case folders (4 MRI modalities)
- local web demo for quick testing
- visual comparison tools (prediction vs GT overlays)

## What was actually done

- Completed fold orchestration and evidence reporting pipeline.
- Built scripts to inspect stability and export consolidated training metrics.
- Added postprocessing for tiny connected-component false positives.
- Added one-click style visual QA scripts for side-by-side prediction/GT comparison.
- Added a web demo (`streamlit`) for non-command-line usage.

Main evidence files:

- `docs/EVIDENCE_5FOLD.md`
- `docs/ADVISOR_REPORT.md`
- `docs/MODEL_CARD.md`
- `logs/analysis/five_fold_evidence.json`
- `outputs/random20/comparisons/` (local visual QA outputs, not tracked in git)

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
