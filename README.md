# Brain Tumor Segmentation (BraTS, nnUNetv2)

Reproducible brain tumor segmentation pipeline based on `nnUNetv2`, focused on BraTS-style 3D MRI segmentation and strict boundary-quality tracking (`Dice` + `HD95`).

## Current Status

- Fold `1` is currently running in background via resilient runner.
- Latest deep run artifacts are available for `Dataset001_BraTS`, `3d_fullres`, fold `0` and ongoing fold `1`.
- Boundary metric logging is enabled in trainer logs:
  - `Mean HD95`
  - `HD95 per class`
- Resilient runner and monitoring are available:
  - `scripts/train_nnunet_full.py`
  - `scripts/monitor_nnunet.py`
  - `scripts/export_training_metrics.py`

Mentor-style strict technical review is in `docs/MENTOR_STRICT_REVIEW.md`.

## Repository Layout

```text
brain-tumor-segmentation/
  configs/
  scripts/
    env_utils.py
    train_nnunet_full.py
    monitor_nnunet.py
    export_training_metrics.py
    launch_ablation.py
    segment_3d_medical.py
  docs/
    INFERENCE_GUIDE.md
    MENTOR_STRICT_REVIEW.md
    RELEASE_CHECKLIST.md
    ROADMAP.md
    EXPERIMENT_CARD_TEMPLATE.md
  README.md
  requirements.txt
  environment.yml
```

## Environment

### Conda

```bash
conda env create -f environment.yml
conda activate brats
```

### Pip

```bash
pip install -r requirements.txt
```

## Data

Expected nnUNet directories:

- `D:\nnUNet_raw`
- `D:\nnUNet_preprocessed`
- `D:\brain-tumor-segmentation\nnUNet_results`

Expected converted dataset:

- `D:\nnUNet_raw\Dataset001_BraTS`

Convert BraTS into nnUNet format:

```bash
python convert_brats_to_nnunet.py
```

## Training (Recommended)

Use the resilient runner (auto-retry, lock, state tracking):

```bash
python scripts/train_nnunet_full.py
```

Monitor process health and latest fold metrics:

```bash
python scripts/monitor_nnunet.py
```

Export merged metrics and plots from all fold logs:

```bash
python scripts/export_training_metrics.py
```

## HD95 and Efficiency Controls

The pipeline supports runtime controls (env vars):

- `nnUNet_n_proc_DA` (default `2`, auto-reduced on RAM-worker crash)
- `NNUNET_HD95_EVERY` (default `1`)
- `NNUNET_HD95_VAL_BATCHES` (default `20`, `0` = full validation batches)
- `NNUNET_HD95_FULL_EVERY` (default `10`, periodic full-HD95 calibration)
- `NNUNET_NUM_EPOCHS` (default `1000`)

Example:

```bash
NNUNET_HD95_EVERY=1 NNUNET_HD95_VAL_BATCHES=20 NNUNET_HD95_FULL_EVERY=10 nnUNet_n_proc_DA=2 python scripts/train_nnunet_full.py
```

## Ablation Entry Point

Run a configurable ablation (trainer/loss/epochs/HD95 sampling):

```bash
python scripts/launch_ablation.py --trainer nnUNetTrainerDiceCE5e4 --epochs 250 --n-proc-da 2 --hd95-every 1 --hd95-val-batches 20 --hd95-full-every 10
```

## Practical 3D Inference (Real Cases)

For real-world usage, run:

```bash
python scripts/segment_3d_medical.py --case-dir <CASE_DIR> --output-dir <OUT_DIR>
```

`<CASE_DIR>` should contain 4 MRI modalities for one patient. Supported naming styles:

- nnUNet style: `*_0000.nii.gz`, `*_0001.nii.gz`, `*_0002.nii.gz`, `*_0003.nii.gz`
- BraTS style tokens in filenames: `t1n/t1`, `t1c/t1ce`, `t2w/t2`, `t2f/flair`

Batch inference (one subdirectory per case):

```bash
python scripts/segment_3d_medical.py --input-dir <CASES_ROOT> --output-dir <OUT_DIR>
```

Default model/checkpoint:

- model: `nnUNet_results/Dataset001_BraTS/nnUNetTrainer__nnUNetPlans__3d_fullres`
- checkpoint: `checkpoint_best.pth`

Outputs:

- `segmentations/<case_id>.nii.gz` (label map, BraTS labels `0/1/2/4`)
- `reports/<case_id>_report.json` (WT/TC/ET/NCR/ED volumes in mL)
- `previews/<case_id>_preview.png` (axial/coronal/sagittal overlays)
- `run_summary.json` (run-level summary)

See `docs/INFERENCE_GUIDE.md` for detailed examples.

## Reproducibility Artifacts

- Runner state: `logs/train_state.json`
- Monitoring snapshot: `logs/monitor_latest.txt`
- Fold metrics CSV: `logs/fold0_metrics.csv`
- Fold metrics plot: `logs/fold0_metrics.png`

## Known Limitations

- Current deep training progress is on `fold_0`; full 5-fold benchmark is not complete yet.
- HD95 is still high-variance across epochs, so single-epoch best values are not enough for final claims.
- Windows + multiprocessing can trigger intermittent RAM-worker failures; runner recovery is enabled.

## Roadmap

See `docs/ROADMAP.md` for prioritized next steps.

## Unified nnUNet Utility

For a single entry point to nnUNet extraction/planning/preprocessing/training/prediction:

```bash
python run_nnunet.py --help
```

## Release Scope

This release keeps only the nnUNetv2 workflow as primary and removes duplicate legacy launchers.

Primary release path:

- `run_nnunet.py`
- `scripts/train_nnunet_full.py`
- `scripts/monitor_nnunet.py`
- `scripts/export_training_metrics.py`
- `scripts/launch_ablation.py`
- `scripts/segment_3d_medical.py`

## Important Release Note

Do not claim final benchmark completion until folds `1-4` are fully completed and aggregated.

## Contributing

Please read `CONTRIBUTING.md` before opening PRs.

## Security

Please report vulnerabilities via `SECURITY.md`.

## License

MIT License (`LICENSE`).
