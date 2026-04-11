# Inference Guide (3D Real Cases)

This guide explains the fastest way to run the trained nnUNet model on real 3D MRI cases.

## 1. Single Case

```bash
python scripts/inference/segment_3d_medical.py \
  --case-dir D:\\your_case\\BraTS-Example-001 \
  --output-dir D:\\brain-tumor-segmentation\\outputs\\case001
```

## 2. Batch Cases

Directory structure:

```text
cases_root/
  case_001/
    ...4 modalities...
  case_002/
    ...4 modalities...
```

Run:

```bash
python scripts/inference/segment_3d_medical.py \
  --input-dir D:\\cases_root \
  --output-dir D:\\brain-tumor-segmentation\\outputs\\batch01
```

## 3. Naming Rules

Per case, provide 4 modalities:

- channel 0: T1n/T1
- channel 1: T1c/T1ce
- channel 2: T2w/T2
- channel 3: T2f/FLAIR

Accepted forms:

- `*_0000.nii.gz` ... `*_0003.nii.gz`
- filenames containing `t1n/t1`, `t1c/t1ce`, `t2w/t2`, `t2f/flair`

## 4. Useful Flags

- `--folds 0,1,2,3,4` for fold ensemble
- `--checkpoint checkpoint_latest.pth` to use latest checkpoint
- `--checkpoint checkpoint_final.pth` to use finalized per-fold checkpoints
- `--disable-tta` for faster inference (lower robustness)
- `--device cpu` when no CUDA device is available
- `--postprocess-min-component-voxels 200` to suppress tiny false-positive fragments
- `--postprocess-keep-largest-per-label` to keep one connected component per tumor label

Example:

```bash
python scripts/inference/segment_3d_medical.py \
  --input-dir D:\\cases_root \
  --output-dir D:\\brain-tumor-segmentation\\outputs\\ensemble \
  --folds 0,1,2,3,4 \
  --checkpoint checkpoint_final.pth \
  --postprocess-min-component-voxels 200
```

## 5. Output Interpretation

Each case produces:

- segmentation NIfTI (`0/1/2/4` labels)
- JSON volumetric report (mL): WT, TC, ET, NCR, ED
- PNG preview with overlays (axial/coronal/sagittal)

Use report JSON for downstream triage dashboards or simple longitudinal tracking.

## 6. Web Demo

Run an interactive local app:

```bash
streamlit run scripts/web_demo.py
```

The demo lets you set case folder, folds, checkpoint, and postprocessing options, then shows WT/TC/ET volumes and preview overlays.
