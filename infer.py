import os, sys, argparse
from pathlib import Path
import numpy as np
import torch
import nibabel as nib
from tqdm import tqdm
from models.components.nnunet import nnUNet
from data.brats_dataset import get_val_transforms

class InferenceEngine:
    def __init__(self, ckpt_path, device=None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=self.device)
        self.model = nnUNet(4, 3, 32).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        print(f"[INFO] Model loaded from {ckpt_path}")

    @torch.no_grad()
    def predict(self, nii_path, threshold=0.5):
        nii = nib.load(nii_path)
        img = nii.get_fdata().astype(np.float32)
        img = np.transpose(img, (2, 1, 0, 3))  # (D, H, W, 4)
        
        # Select middle slice
        slice_idx = img.shape[0] // 2
        img_2d = img[slice_idx].transpose(1, 0, 2)  # (H, W, 4)
        
        # Normalize each modality
        for i in range(4):
            p99 = np.percentile(img_2d[:,:,i][img_2d[:,:,i]>0], 99) if np.any(img_2d[:,:,i]>0) else 1
            img_2d[:,:,i] = np.clip(img_2d[:,:,i], 0, p99)
            if np.max(img_2d[:,:,i]) > 0:
                img_2d[:,:,i] = img_2d[:,:,i] / np.max(img_2d[:,:,i])
        
        # To tensor
        img_tensor = torch.from_numpy(img_2d).permute(2, 0, 1).float().unsqueeze(0).to(self.device)
        out = self.model(img_tensor)
        prob = torch.sigmoid(out).squeeze().cpu().numpy()
        
        mask = (prob > threshold).astype(np.uint8)
        return mask, prob

    def save_result(self, nii_path, mask, output_dir):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        mask_img = Image.fromarray((mask.transpose(1, 2, 0) * 255).astype(np.uint8))
        mask_img.save(output_dir / f"{Path(nii_path).stem}_mask.png")
        
        # Also save overlay
        orig_nii = nib.load(nii_path)
        orig_img = orig_nii.get_fdata()[:,:,orig_nii.shape[2]//2].transpose(1, 0, 2)
        
        print(f"Saved to {output_dir}")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--threshold", type=float, default=0.5)
    args = p.parse_args()
    
    eng = InferenceEngine(args.checkpoint)
    
    inp = Path(args.input)
    if inp.is_file():
        mask, prob = eng.predict(inp, args.threshold)
        eng.save_result(inp, mask, args.output)
    else:
        for f in tqdm(list(inp.glob("*.nii.gz"))):
            mask, prob = eng.predict(f, args.threshold)
            eng.save_result(f, mask, args.output)

if __name__ == "__main__":
    main()
