import os
import numpy as np
import nibabel as nib
from pathlib import Path
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_train_transforms(image_size=(128, 128)):
    return A.Compose([
        A.Resize(image_size[0], image_size[1]),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
        A.GaussNoise(var_limit=(0.01, 0.05), p=0.3),
        A.Normalize(mean=[0.5]*4, std=[0.5]*4),
        ToTensorV2()
    ])


def get_val_transforms(image_size=(128, 128)):
    return A.Compose([
        A.Resize(image_size[0], image_size[1]),
        A.Normalize(mean=[0.5]*4, std=[0.5]*4),
        ToTensorV2()
    ])


class BRATSDataset(Dataset):
    def __init__(self, root_dir, split="train", transform=None, image_size=(128, 128)):
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        self.image_size = image_size
        
        if split == "train":
            self.image_dir = self.root_dir / "training" / "images"
            self.mask_dir = self.root_dir / "training" / "masks"
        elif split == "val":
            self.image_dir = self.root_dir / "validation" / "images"
            self.mask_dir = self.root_dir / "validation" / "masks"
        else:
            self.image_dir = self.root_dir / "test" / "images"
            self.mask_dir = self.root_dir / "test" / "masks"
        
        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")
        
        self.image_files = self._get_image_files()
        print(f"[INFO] Loaded {len(self.image_files)} images from {split} split")
    
    def _get_image_files(self):
        files = []
        for f in os.listdir(self.image_dir):
            if f.endswith(".nii.gz"):
                files.append(f)
        return sorted(files)
    
    def _load_nifti(self, path):
        nifti = nib.load(str(path))
        return nifti.get_fdata().astype(np.float32)
    
    def _normalize(self, data):
        data = np.clip(data, 0, np.percentile(data[data > 0], 99) if np.any(data > 0) else 1)
        if np.max(data) > 0:
            data = data / np.max(data)
        return data
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = self.image_dir / img_name
        mask_path = self.mask_dir / img_name
        
        image = self._load_nifti(img_path)
        mask = self._load_nifti(mask_path)
        
        slice_idx = image.shape[2] // 2
        image_2d = image[:, :, slice_idx].transpose(1, 0, 2)  # (H, W, 4)
        mask_2d = mask[:, :, slice_idx].transpose(1, 0)
        
        for i in range(4):
            image_2d[:, :, i] = self._normalize(image_2d[:, :, i])
        
        image_2d = (image_2d * 255).astype(np.uint8)
        mask_2d = (mask_2d > 0).astype(np.uint8) * 255
        
        if self.transform:
            augmented = self.transform(image=image_2d, mask=mask_2d)
            image_tensor = augmented["image"].float()
            mask_tensor = augmented["mask"].float()
        else:
            image_tensor = torch.from_numpy(image_2d).permute(2, 0, 1).float()
            mask_tensor = torch.from_numpy(mask_2d).unsqueeze(0).float()
        
        return {"image": image_tensor, "mask": mask_tensor, "filename": img_name}


def convert_brats_labels(mask):
    wt = ((mask == 1) | (mask == 2) | (mask == 4)).float()
    tc = ((mask == 1) | (mask == 4)).float()
    et = (mask == 4).float()
    return torch.stack([wt, tc, et], dim=0)


if __name__ == "__main__":
    print("BRATS dataset module loaded")
