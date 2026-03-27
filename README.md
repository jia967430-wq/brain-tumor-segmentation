# Brain Tumor Segmentation (nnUNet)

nnUNet-based brain tumor segmentation on BRATS 2021 dataset.

## Model Performance

Target: Dice > 0.85 (WT/TC/ET)

## Project Structure

```
brain-tumor-segmentation/
├── configs/
│   └── train_brats.yaml
├── data/
│   └── brats_dataset.py
├── models/
│   ├── components/
│   │   └── nnunet.py
│   └── losses.py
├── saved_models/
├── train.py
├── infer.py
├── eval.py
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
# Also need nibabel for loading NIfTI files
pip install nibabel
```

## Dataset

Download BRATS 2021 dataset:

1. Register at: https://www.synapse.org/
2. Access: https://www.synapse.org/#!Synapse:syn26967147/files/wiki/primary
3. Download and extract to:

```
D:/BRATS2021/
├── training/
│   ├── images/
│   │   └── BraTS2021_*.nii.gz
│   └── masks/
│       └── BraTS2021_*.nii.gz
└── validation/
    └── images/
        └── BraTS2021_*.nii.gz
```

## Training

```bash
python train.py --config configs/train_brats.yaml --epochs 250
```

## Inference

```bash
python infer.py --checkpoint checkpoints/nnunet_best.pth --input path/to/image.nii.gz --output results/
```

## Notes

- Input: 4 MRI modalities (T1, T1ce, T2, FLAIR)
- Output: 3 labels (WT=Whole Tumor, TC=Tumor Core, ET=Enhancing Tumor)
- Recommended GPU: 8GB+ VRAM for 128^3 input size
- For higher resolution (256^3), use 16GB+ VRAM