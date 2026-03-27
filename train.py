import os, sys, random, logging
from datetime import datetime
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import yaml
from models.components.nnunet import nnUNet
from models.losses import DiceCELoss
from data.brats_dataset import BRATSDataset, get_train_transforms, get_val_transforms

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed); print(f"[INFO] Seed set to {seed}")

def calc_dice(pred, target, thresh=0.5, smooth=1e-6):
    pred = pred.float(); target = target.float()
    pred_binary = (torch.sigmoid(pred) > thresh).float()
    target_binary = (target > 0.5).float()
    intersection = (pred_binary * target_binary).sum()
    dice = (2*intersection + smooth) / (pred_binary.sum() + target_binary.sum() + smooth)
    return torch.clamp(dice, 0, 1).item()

class Trainer:
    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        set_seed(config.get("seed", 42))
        self.log_dir = Path(config.get("logging",{}).get("log_dir","logs"))
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir = Path(config.get("logging",{}).get("checkpoint_dir","checkpoints"))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(self.log_dir/"tensorboard")
        print(f"[INFO] Device: {self.device}")
        self.model = self._create_model().to(self.device)
        print(f"[INFO] Params: {sum(p.numel() for p in self.model.parameters()):,}")
        self.criterion = DiceCELoss(0.5, 0.5)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=0.001, weight_decay=3e-5)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=250, eta_min=1e-6)
        self.train_loader, self.val_loader = self._create_dataloaders()
        self.best_dice = 0.0

    def _create_model(self):
        return nnUNet(in_channels=4, out_channels=3, base_filters=32)

    def _create_dataloaders(self):
        data_c = self.config.get("data",{}); train_c = self.config.get("training",{})
        train_tf = get_train_transforms((128,128)); val_tf = get_val_transforms((128,128))
        full_ds = BRATSDataset(data_c["root_dir"], "train", train_tf, (128,128))
        n = len(full_ds); vi = int(n * 0.2); ti = n - vi
        idx = list(range(n)); random.shuffle(idx)
        train_ds = Subset(full_ds, idx[:ti]); val_ds = Subset(full_ds, idx[ti:])
        print(f"[INFO] Dataset: {n} (Train:{ti}, Val:{vi})")
        return (DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=4),
                DataLoader(val_ds, batch_size=2, shuffle=False, num_workers=4))

    def train_epoch(self, ep):
        self.model.train(); tl, td = 0, 0
        for b in tqdm(self.train_loader, f"Ep{ep}"):
            im, mk = b["image"].to(self.device), b["mask"].to(self.device)
            self.optimizer.zero_grad(); out = self.model(im)
            loss = self.criterion(out, mk); loss.backward(); self.optimizer.step()
            tl += loss.item(); td += calc_dice(out, mk)
        return tl/len(self.train_loader), td/len(self.train_loader)

    def validate(self):
        self.model.eval(); vl, vd = 0, 0
        with torch.no_grad():
            for b in tqdm(self.val_loader, "Val"):
                im, mk = b["image"].to(self.device), b["mask"].to(self.device)
                out = self.model(im); loss = self.criterion(out, mk)
                vl += loss.item(); vd += calc_dice(out, mk)
        return vl/len(self.val_loader), vd/len(self.val_loader)

    def train(self):
        for ep in range(1, 251):
            tl, td = self.train_epoch(ep)
            vl, vd = self.validate()
            self.scheduler.step()
            print(f"Ep{ep} train: loss={tl:.4f} dice={td:.4f} val: loss={vl:.4f} dice={vd:.4f}")
            is_best = vd > self.best_dice
            if is_best: self.best_dice = vd
            ck = {"epoch":ep, "model":self.model.state_dict(), "best_dice":self.best_dice}
            if is_best: torch.save(ck, self.checkpoint_dir/"nnunet_best.pth")
        print(f"Best dice: {self.best_dice:.4f}")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(); p.add_argument("--config", default="configs/train_brats.yaml")
    cfg = yaml.safe_load(open(p.parse_args().config))
    Trainer(cfg).train()
