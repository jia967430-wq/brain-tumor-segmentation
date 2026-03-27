import os, sys, argparse
from pathlib import Path
import numpy as np
import torch
import nibabel as nib
from tqdm import tqdm
from models.components.nnunet import nnUNet

def calc_dice(pred, target, thresh=0.5, smooth=1e-6):
    pred_binary = (pred > thresh).float()
    target_binary = (target > 0.5).float()
    intersection = (pred_binary * target_binary).sum()
    dice = (2*intersection + smooth) / (pred_binary.sum() + target_binary.sum() + smooth)
    return torch.clamp(dice, 0, 1).item()

class Evaluator:
    def __init__(self, ckpt_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=self.device)
        self.model = nnUNet(4, 3, 32).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        best = ckpt.get("best_dice", "N/A")
        print("[INFO] Model loaded, best dice:", best)

    def evaluate(self, data_dir):
        data_dir = Path(data_dir)
        image_dir = data_dir / "training" / "images"
        mask_dir = data_dir / "training" / "masks"
        
        files = sorted(list(image_dir.glob("*.nii.gz")))
        print("[INFO] Evaluating samples:", len(files))
        
        dice_scores = []
        
        with torch.no_grad():
            for f in tqdm(files):
                nii = nib.load(f)
                img = nii.get_fdata().astype(np.float32)
                img = np.transpose(img, (2, 1, 0, 3))
                
                slice_idx = img.shape[0] // 2
                img_2d = img[slice_idx].transpose(1, 0, 2)
                
                for i in range(4):
                    data = img_2d[:,:,i]
                    nonzero = data[data > 0]
                    p99 = np.percentile(nonzero, 99) if len(nonzero) > 0 else 1
                    img_2d[:,:,i] = np.clip(data, 0, p99)
                    if np.max(img_2d[:,:,i]) > 0:
                        img_2d[:,:,i] = img_2d[:,:,i] / np.max(img_2d[:,:,i])
                
                img_t = torch.from_numpy(img_2d).permute(2, 0, 1).float().unsqueeze(0).to(self.device)
                
                mask_path = mask_dir / f.name
                mask_nii = nib.load(mask_path)
                mask = mask_nii.get_fdata().astype(np.float32)
                mask = np.transpose(mask, (2, 1, 0))
                mask_2d = mask[slice_idx].transpose(1, 0)
                
                wt = ((mask_2d == 1) | (mask_2d == 2) | (mask_2d == 4)).float()
                tc = ((mask_2d == 1) | (mask_2d == 4)).float()
                et = (mask_2d == 4).float()
                mask_t = torch.stack([wt, tc, et]).unsqueeze(0).to(self.device)
                
                out = self.model(img_t)
                dice = calc_dice(out, mask_t)
                dice_scores.append(dice)
        
        avg = np.mean(dice_scores)
        std = np.std(dice_scores)
        
        print("=" * 50)
        print("Evaluation Results")
        print("=" * 50)
        print("Average Dice:", round(avg, 4), "+/", round(std, 4))
        print("=" * 50)
        
        return avg, std

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", required=True)
    args = p.parse_args()
    
    ev = Evaluator(args.checkpoint)
    ev.evaluate(args.dataset)

if __name__ == "__main__":
    main()
