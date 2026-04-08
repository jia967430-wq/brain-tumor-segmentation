"""
Convert BRATS 2021/2023 GLI data to nnUNet v2 format
"""
import os
import shutil
import json
import nibabel as nib
from pathlib import Path
from tqdm import tqdm
from collections import OrderedDict

# Paths
BRATS_ROOT = Path(r"D:\BRATS2021\ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData")
NNUNET_RAW = Path(r"D:\nnUNet_raw\Dataset001_BraTS")

# Modality mapping: nnUNet channel -> BRATS suffix
MODALITY_MAP = {
    "0000": "t1n",   # T1 native
    "0001": "t1c",   # T1 contrast
    "0002": "t2w",   # T2 weighted
    "0003": "t2f",   # T2-FLAIR
}

# Label mapping: original -> nnUNet
# BraTS labels: 0=background, 1=necrotic, 2=edema, 4=enhancing
# We keep original labels, nnUNet will handle it

def find_file(patient_dir, suffix):
    """Find file with given suffix"""
    for f in patient_dir.iterdir():
        if suffix in f.name:
            return f
    return None

def convert_data():
    # Create directory structure
    imagesTr = NNUNET_RAW / "imagesTr"
    labelsTr = NNUNET_RAW / "labelsTr"
    imagesTr.mkdir(parents=True, exist_ok=True)
    labelsTr.mkdir(parents=True, exist_ok=True)
    
    # Get all patient directories
    patient_dirs = sorted([d for d in BRATS_ROOT.iterdir() if d.is_dir() and d.name.startswith("BraTS-GLI")])
    print(f"Found {len(patient_dirs)} patients")
    
    training_pairs = []
    
    for idx, patient_dir in enumerate(tqdm(patient_dirs, desc="Converting")):
        case_id = f"brats_{idx:04d}"
        
        # Copy modalities
        for channel, modality_suffix in MODALITY_MAP.items():
            src_file = find_file(patient_dir, modality_suffix)
            if src_file is None:
                print(f"Warning: {modality_suffix} not found in {patient_dir.name}")
                continue
            dst_file = imagesTr / f"{case_id}_{channel}.nii.gz"
            shutil.copy2(src_file, dst_file)
        
        # Copy segmentation
        seg_file = find_file(patient_dir, "seg")
        if seg_file is not None:
            dst_file = labelsTr / f"{case_id}.nii.gz"
            shutil.copy2(seg_file, dst_file)
            training_pairs.append(case_id)
        else:
            print(f"Warning: seg not found in {patient_dir.name}")
    
    print(f"Converted {len(training_pairs)} cases")
    
    # Create dataset.json
    dataset_json = {
        "channel_names": {
            "0": "T1",
            "1": "T1ce", 
            "2": "T2",
            "3": "FLAIR"
        },
        "labels": {
            "background": 0,
            "NCR": 1,
            "ED": 2,
            "ET": 4
        },
        "numTraining": len(training_pairs),
        "file_ending": ".nii.gz",
        "training": [{"image": f"./imagesTr/{c}", "label": f"./labelsTr/{c}"} for c in training_pairs]
    }
    
    with open(NNUNET_RAW / "dataset.json", "w") as f:
        json.dump(dataset_json, f, indent=2)
    
    print(f"Dataset saved to {NNUNET_RAW}")
    print("Run nnUNetv2 commands to train:")
    print("  nnUNetv2_extract_fingerprint -d 001")
    print("  nnUNetv2_plan_experiment -d 001")
    print("  nnUNetv2_train 001 3d_fullres 0")

if __name__ == "__main__":
    convert_data()
