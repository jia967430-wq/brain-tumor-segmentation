import argparse
import csv
import json
import os
import random
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import binary_erosion, distance_transform_edt, label as cc_label
from torch.utils.data import DataLoader, Dataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_split_ids(split_file: Path, fold: int) -> Tuple[List[str], List[str]]:
    splits = json.loads(split_file.read_text(encoding="utf-8"))
    if fold < 0 or fold >= len(splits):
        raise ValueError(f"fold {fold} is out of range for {len(splits)} splits")
    return list(splits[fold]["train"]), list(splits[fold]["val"])


REGION_NAMES = ["WT", "TC", "ET"]


def normalize_modality(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    nz = x[x > 0]
    if nz.size == 0:
        return np.zeros_like(x, dtype=np.float32)

    p1 = np.percentile(nz, 1.0)
    p99 = np.percentile(nz, 99.0)
    np.clip(x, p1, p99, out=x)
    mu = float(nz.mean())
    std = float(nz.std() + 1e-6)
    x -= mu
    x /= std
    np.clip(x, -5.0, 5.0, out=x)
    x += 5.0
    x /= 10.0
    return x.astype(np.float32)


def seg_to_regions(seg: np.ndarray) -> np.ndarray:
    wt = np.logical_or(np.logical_or(seg == 1, seg == 2), seg == 4)
    tc = np.logical_or(seg == 1, seg == 4)
    et = seg == 4
    return np.stack([wt, tc, et], axis=0).astype(np.float32)


def compute_binary_hd95(pred: np.ndarray, gt: np.ndarray, spacing: Sequence[float]) -> float:
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    if pred.sum() == 0 and gt.sum() == 0:
        return 0.0
    if pred.sum() == 0 or gt.sum() == 0:
        return float("nan")

    pred_surface = np.logical_xor(pred, binary_erosion(pred, iterations=1, border_value=0))
    gt_surface = np.logical_xor(gt, binary_erosion(gt, iterations=1, border_value=0))
    if not pred_surface.any() or not gt_surface.any():
        return float("nan")

    try:
        dt_gt = distance_transform_edt(~gt_surface, sampling=spacing)
        dt_pred = distance_transform_edt(~pred_surface, sampling=spacing)
    except Exception:
        return float("nan")
    d1 = dt_gt[pred_surface]
    d2 = dt_pred[gt_surface]
    all_d = np.concatenate([d1, d2])
    if all_d.size == 0:
        return float("nan")
    return float(np.percentile(all_d, 95))


def remap_brats_label(seg: np.ndarray) -> np.ndarray:
    seg = seg.astype(np.int16, copy=False)
    if not np.any(seg == 4) and np.any(seg == 3):
        out = seg.copy()
        out[out == 3] = 4
        return out
    return seg


@dataclass
class CaseMeta:
    case_id: str
    image_paths: List[Path]
    label_path: Path
    spacing_xyz: Tuple[float, float, float]
    valid_slices: List[int]
    depth: int


def build_case_meta(raw_root: Path, case_ids: Sequence[str], min_fg: int = 12) -> Dict[str, CaseMeta]:
    out: Dict[str, CaseMeta] = {}
    img_dir = raw_root / "imagesTr"
    lab_dir = raw_root / "labelsTr"
    for cid in case_ids:
        label_path = lab_dir / f"{cid}.nii.gz"
        if not label_path.exists():
            continue
        seg_nii = nib.load(str(label_path))
        seg = remap_brats_label(np.asarray(seg_nii.dataobj))
        valid = []
        for z in range(seg.shape[2]):
            if int(np.count_nonzero(seg[:, :, z])) >= min_fg:
                valid.append(z)
        if not valid:
            valid = list(range(seg.shape[2]))

        image_paths = [img_dir / f"{cid}_{k:04d}.nii.gz" for k in range(4)]
        if not all(p.exists() for p in image_paths):
            continue
        spacing = seg_nii.header.get_zooms()[:3]
        out[cid] = CaseMeta(
            case_id=cid,
            image_paths=image_paths,
            label_path=label_path,
            spacing_xyz=(float(spacing[0]), float(spacing[1]), float(spacing[2])),
            valid_slices=valid,
            depth=int(seg.shape[2]),
        )
    return out


@dataclass
class CaseData:
    image: np.ndarray
    label: np.ndarray
    label_regions: np.ndarray
    spacing_xyz: Tuple[float, float, float]
    valid_slices: List[int]


@dataclass
class HardwareProfile:
    cpu_count: int
    cuda_available: bool
    gpu_name: str
    vram_gb: float


class CaseCache:
    def __init__(self, case_meta: Dict[str, CaseMeta], max_cases: int = 16):
        self.case_meta = case_meta
        self.max_cases = max(1, int(max_cases))
        self._cache: "OrderedDict[str, CaseData]" = OrderedDict()

    def _load_case(self, case_id: str) -> CaseData:
        meta = self.case_meta[case_id]
        channels: List[np.ndarray] = []
        for p in meta.image_paths:
            vol = np.asarray(nib.load(str(p)).dataobj).astype(np.float32)
            channels.append(normalize_modality(vol))
        image = np.stack(channels, axis=0)
        label = np.asarray(nib.load(str(meta.label_path)).dataobj).astype(np.int16)
        label = remap_brats_label(label)
        label_regions = seg_to_regions(label)
        return CaseData(
            image=image,
            label=label,
            label_regions=label_regions,
            spacing_xyz=meta.spacing_xyz,
            valid_slices=meta.valid_slices,
        )

    def get(self, case_id: str) -> CaseData:
        if case_id in self._cache:
            data = self._cache.pop(case_id)
            self._cache[case_id] = data
            return data
        data = self._load_case(case_id)
        self._cache[case_id] = data
        while len(self._cache) > self.max_cases:
            self._cache.popitem(last=False)
        return data


def build_25d_slice(image: np.ndarray, z: int) -> np.ndarray:
    depth = image.shape[-1]
    idx = [max(0, min(depth - 1, z - 1)), z, max(0, min(depth - 1, z + 1))]
    stacks = [image[:, :, :, zi] for zi in idx]
    x = np.concatenate(stacks, axis=0)
    return x.astype(np.float32)


def build_25d_regions(regions: np.ndarray, z: int) -> np.ndarray:
    depth = regions.shape[-1]
    idx = [max(0, min(depth - 1, z - 1)), z, max(0, min(depth - 1, z + 1))]
    stacks = [regions[:, :, :, zi] for zi in idx]
    y = np.max(np.stack(stacks, axis=0), axis=0)
    return y.astype(np.float32)


def detect_hardware(requested_device: str) -> HardwareProfile:
    cpu_count = int(os_cpu_count())
    cuda_available = bool(torch.cuda.is_available()) and requested_device != "cpu"
    if cuda_available:
        name = str(torch.cuda.get_device_name(0))
        vram = float(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3))
    else:
        name = "none"
        vram = 0.0
    return HardwareProfile(
        cpu_count=cpu_count,
        cuda_available=cuda_available,
        gpu_name=name,
        vram_gb=vram,
    )


def os_cpu_count() -> int:
    val = os.cpu_count()
    if val is None or val <= 0:
        return 4
    return int(val)


def suggest_runtime_defaults(args: argparse.Namespace, hw: HardwareProfile) -> None:
    if args.num_workers < 0:
        if hw.cuda_available:
            args.num_workers = max(2, min(8, hw.cpu_count // 2))
        else:
            args.num_workers = max(1, min(6, hw.cpu_count // 3))

    if args.batch_size <= 0:
        if hw.cuda_available:
            if hw.vram_gb >= 20:
                args.batch_size = 20
            elif hw.vram_gb >= 12:
                args.batch_size = 10
            elif hw.vram_gb >= 8:
                args.batch_size = 6
            else:
                args.batch_size = 4
        else:
            args.batch_size = 2

    if args.image_size <= 0:
        if hw.cuda_available and hw.vram_gb >= 12:
            args.image_size = 192
        elif hw.cuda_available:
            args.image_size = 160
        else:
            args.image_size = 128

    if args.cache_cases <= 0:
        if hw.cuda_available:
            args.cache_cases = 12
        else:
            args.cache_cases = 4

    if args.device == "cpu" and args.cache_cases > 6:
        args.cache_cases = 6

    if args.grad_accum_steps <= 0:
        args.grad_accum_steps = 1

    if args.device == "auto":
        args.device = "cuda" if hw.cuda_available else "cpu"


def print_runtime_plan(args: argparse.Namespace, hw: HardwareProfile) -> None:
    print(
        {
            "runtime": {
                "python": sys.executable,
                "cpu_count": hw.cpu_count,
                "cuda_available": hw.cuda_available,
                "gpu_name": hw.gpu_name,
                "vram_gb": round(hw.vram_gb, 2),
                "device": args.device,
                "batch_size": args.batch_size,
                "num_workers": args.num_workers,
                "image_size": args.image_size,
                "cache_cases": args.cache_cases,
                "amp": bool(args.amp),
                "grad_accum_steps": int(args.grad_accum_steps),
            }
        }
    )


def apply_augment(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if random.random() < 0.5:
        x = np.flip(x, axis=1).copy()
        y = np.flip(y, axis=1).copy()
    if random.random() < 0.5:
        x = np.flip(x, axis=2).copy()
        y = np.flip(y, axis=2).copy()

    k = random.randint(0, 3)
    if k > 0:
        x = np.rot90(x, k=k, axes=(1, 2)).copy()
        y = np.rot90(y, k=k, axes=(1, 2)).copy()

    if random.random() < 0.65:
        gain = 1.0 + random.uniform(-0.20, 0.20)
        bias = random.uniform(-0.08, 0.08)
        x = np.clip((x - 0.5) * gain + 0.5 + bias, 0.0, 1.0)

    if random.random() < 0.4:
        noise = np.random.normal(0.0, 0.02, size=x.shape).astype(np.float32)
        x = np.clip(x + noise, 0.0, 1.0)

    return x.astype(np.float32), y.astype(np.float32)


class SliceDataset(Dataset):
    def __init__(
        self,
        case_ids: Sequence[str],
        case_cache: CaseCache,
        steps_per_epoch: int,
        image_size: int,
        fg_prob: float,
        use_augment: bool,
        active_cases: int,
    ):
        self.case_ids = list(case_ids)
        self.case_cache = case_cache
        self.steps_per_epoch = int(steps_per_epoch)
        self.image_size = int(image_size)
        self.fg_prob = float(fg_prob)
        self.use_augment = bool(use_augment)
        if not self.case_ids:
            self.active_case_ids = []
        else:
            k = max(1, min(int(active_cases), len(self.case_ids)))
            self.active_case_ids = random.sample(self.case_ids, k=k)

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __getitem__(self, idx: int):
        del idx
        cid = random.choice(self.active_case_ids)
        case = self.case_cache.get(cid)

        if case.valid_slices and random.random() < self.fg_prob:
            z = random.choice(case.valid_slices)
        else:
            z = random.randint(0, case.image.shape[-1] - 1)

        x = build_25d_slice(case.image, z)
        y = build_25d_regions(case.label_regions, z)

        if self.use_augment:
            x, y = apply_augment(x, y)

        x_t = torch.from_numpy(x).float().unsqueeze(0)
        y_t = torch.from_numpy(y).float().unsqueeze(0)
        x_t = F.interpolate(x_t, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        y_t = F.interpolate(y_t, size=(self.image_size, self.image_size), mode="nearest")

        return {"image": x_t.squeeze(0), "target": y_t.squeeze(0)}


def append_jsonl(path: Path, row: Dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_last_epoch(history_path: Path) -> int:
    if not history_path.exists():
        return 0
    last = 0
    with open(history_path, "r", encoding="utf-8", errors="ignore") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                row = json.loads(ln)
                last = max(last, int(row.get("epoch", 0)))
            except Exception:
                continue
    return last


def backup_file_if_exists(path: Path) -> None:
    if not path.exists():
        return
    ts = time.strftime("%Y%m%d_%H%M%S")
    bak = path.with_suffix(path.suffix + f".bak_{ts}")
    path.rename(bak)


class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        groups = 8 if out_ch >= 8 else 1
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        out = self.act(out + identity)
        return out


class UNet2p5D(nn.Module):
    def __init__(self, in_ch: int = 12, out_ch: int = 3, base: int = 32):
        super().__init__()
        self.enc1 = ResidualBlock(in_ch, base)
        self.enc2 = ResidualBlock(base, base * 2)
        self.enc3 = ResidualBlock(base * 2, base * 4)
        self.enc4 = ResidualBlock(base * 4, base * 8)

        self.pool = nn.MaxPool2d(2)

        self.bottleneck = ResidualBlock(base * 8, base * 8)

        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = ResidualBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = ResidualBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = ResidualBlock(base * 2, base)

        self.head = nn.Conv2d(base, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(e4)

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class DiceFocalLoss(nn.Module):
    def __init__(self, class_weights: Sequence[float] = (1.0, 1.2, 1.5), gamma: float = 2.0):
        super().__init__()
        self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32).view(1, -1, 1, 1))
        self.gamma = float(gamma)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        smooth = 1e-6

        inter = (probs * target).sum(dim=(0, 2, 3))
        den = probs.sum(dim=(0, 2, 3)) + target.sum(dim=(0, 2, 3))
        dice = (2.0 * inter + smooth) / (den + smooth)
        cw = self.class_weights.view(-1).to(logits.device)
        dice_loss = 1.0 - (dice * cw).sum() / (cw.sum() + smooth)

        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        pt = torch.exp(-bce)
        focal = ((1.0 - pt) ** self.gamma) * bce
        focal = (focal * self.class_weights).mean()

        return 0.7 * dice_loss + 0.3 * focal


def dice_per_class_from_logits(logits: torch.Tensor, target: torch.Tensor) -> np.ndarray:
    probs = torch.sigmoid(logits)
    pred = (probs > 0.5).float()
    smooth = 1e-6
    inter = (pred * target).sum(dim=(0, 2, 3))
    den = pred.sum(dim=(0, 2, 3)) + target.sum(dim=(0, 2, 3))
    dice = (2 * inter + smooth) / (den + smooth)
    return dice.detach().cpu().numpy()


def remove_small_components(mask: np.ndarray, min_size: int) -> np.ndarray:
    if min_size <= 0:
        return mask.astype(np.uint8)
    lab, n = cc_label(mask.astype(np.uint8))
    if n == 0:
        return mask.astype(np.uint8)
    out = np.zeros_like(mask, dtype=np.uint8)
    for i in range(1, n + 1):
        comp = lab == i
        if int(comp.sum()) >= min_size:
            out[comp] = 1
    return out


def render_preview(
    out_path: Path,
    base_slice: np.ndarray,
    gt_regions: np.ndarray,
    pred_regions: np.ndarray,
    case_id: str,
    epoch: int,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for c, ax in enumerate(axes):
        ax.imshow(base_slice, cmap="gray")
        ax.contour(gt_regions[c], levels=[0.5], colors=["lime"], linewidths=1.2)
        ax.contour(pred_regions[c], levels=[0.5], colors=["red"], linewidths=1.0)
        ax.set_title(REGION_NAMES[c])
        ax.axis("off")
    fig.suptitle(f"case={case_id} epoch={epoch}  green=GT red=Pred")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def evaluate_casewise(
    model: nn.Module,
    case_cache: CaseCache,
    case_ids: Sequence[str],
    image_size: int,
    device: torch.device,
    hd95_stride: int,
    max_eval_slices: int,
    thresholds: Sequence[float],
    min_component_sizes: Sequence[int],
    tta: bool,
    vis_dir: Optional[Path],
    epoch: int,
    max_visual_cases: int,
) -> Dict[str, float]:
    model.eval()
    dices = []
    hd95s = []
    fg_gt_counts = np.zeros(3, dtype=np.int64)
    fg_pred_counts = np.zeros(3, dtype=np.int64)
    empty_pred_counts = np.zeros(3, dtype=np.int64)
    vis_saved = 0
    with torch.no_grad():
        for cid in case_ids:
            case = case_cache.get(cid)
            gt = case.label_regions

            depth = gt.shape[-1]
            if max_eval_slices > 0 and depth > max_eval_slices:
                use_idx = np.linspace(0, depth - 1, max_eval_slices).round().astype(int).tolist()
            else:
                use_idx = list(range(depth))
            pred_prob = np.zeros((3, gt.shape[1], gt.shape[2], depth), dtype=np.float32)
            for z in use_idx:
                x = build_25d_slice(case.image, z)
                x_t = torch.from_numpy(x).float().unsqueeze(0)
                x_t = F.interpolate(x_t, size=(image_size, image_size), mode="bilinear", align_corners=False).to(device)
                p = torch.sigmoid(model(x_t))
                if tta:
                    x_h = torch.flip(x_t, dims=[2])
                    p_h = torch.flip(torch.sigmoid(model(x_h)), dims=[2])
                    x_w = torch.flip(x_t, dims=[3])
                    p_w = torch.flip(torch.sigmoid(model(x_w)), dims=[3])
                    p = (p + p_h + p_w) / 3.0
                p = F.interpolate(p, size=(gt.shape[1], gt.shape[2]), mode="bilinear", align_corners=False)
                pred_prob[:, :, :, z] = p.squeeze(0).cpu().numpy()

            case_dice = []
            case_hd = []
            pred_regions = np.zeros_like(gt, dtype=np.uint8)
            for c in range(3):
                pr = (pred_prob[c] > thresholds[c]).astype(np.uint8)
                pr = remove_small_components(pr, min_size=min_component_sizes[c])
                tg = gt[c]
                pred_regions[c] = pr

                fg_gt_counts[c] += int(tg.sum() > 0)
                fg_pred_counts[c] += int(pr.sum() > 0)
                empty_pred_counts[c] += int(pr.sum() == 0)

                if max_eval_slices > 0 and depth > max_eval_slices:
                    mask = np.zeros_like(pr, dtype=np.uint8)
                    mask[:, :, use_idx] = 1
                    pr = pr * mask
                    tg = tg * mask
                inter = float((pr * tg).sum())
                den = float(pr.sum() + tg.sum())
                dice = (2 * inter + 1e-6) / (den + 1e-6)
                case_dice.append(dice)
                if hd95_stride > 1:
                    pr_h = pr[::hd95_stride, ::hd95_stride, ::hd95_stride]
                    tg_h = tg[::hd95_stride, ::hd95_stride, ::hd95_stride]
                    sp = tuple(float(s) * hd95_stride for s in case.spacing_xyz)
                else:
                    pr_h = pr
                    tg_h = tg
                    sp = case.spacing_xyz
                case_hd.append(compute_binary_hd95(pr_h, tg_h, spacing=sp))
            dices.append(case_dice)
            hd95s.append(case_hd)

            if vis_dir is not None and vis_saved < max_visual_cases:
                wt_sum = gt[0].sum(axis=(0, 1))
                best_z = int(np.argmax(wt_sum)) if wt_sum.size > 0 else depth // 2
                base = case.image[3, :, :, best_z]
                render_preview(
                    out_path=vis_dir / f"epoch_{epoch:04d}" / f"{cid}.png",
                    base_slice=base,
                    gt_regions=gt[:, :, :, best_z],
                    pred_regions=pred_regions[:, :, :, best_z],
                    case_id=cid,
                    epoch=epoch,
                )
                vis_saved += 1

    dice_arr = np.asarray(dices, dtype=np.float32)
    hd_arr = np.asarray(hd95s, dtype=np.float32)
    hd0 = float(np.nanmean(hd_arr[:, 0]))
    hd1 = float(np.nanmean(hd_arr[:, 1])) if np.isfinite(hd_arr[:, 1]).any() else float("nan")
    hd2 = float(np.nanmean(hd_arr[:, 2])) if np.isfinite(hd_arr[:, 2]).any() else float("nan")
    hd_mean_valid = float(np.nanmean(np.asarray([hd0, hd1, hd2], dtype=np.float32)))

    return {
        "dice_0": float(np.nanmean(dice_arr[:, 0])),
        "dice_1": float(np.nanmean(dice_arr[:, 1])),
        "dice_2": float(np.nanmean(dice_arr[:, 2])),
        "dice_mean": float(np.nanmean(dice_arr)),
        "hd95_0": hd0,
        "hd95_1": hd1,
        "hd95_2": hd2,
        "hd95_mean": hd_mean_valid,
        "gt_fg_rate_0": float(fg_gt_counts[0] / max(1, len(case_ids))),
        "gt_fg_rate_1": float(fg_gt_counts[1] / max(1, len(case_ids))),
        "gt_fg_rate_2": float(fg_gt_counts[2] / max(1, len(case_ids))),
        "pred_fg_rate_0": float(fg_pred_counts[0] / max(1, len(case_ids))),
        "pred_fg_rate_1": float(fg_pred_counts[1] / max(1, len(case_ids))),
        "pred_fg_rate_2": float(fg_pred_counts[2] / max(1, len(case_ids))),
        "pred_empty_rate_0": float(empty_pred_counts[0] / max(1, len(case_ids))),
        "pred_empty_rate_1": float(empty_pred_counts[1] / max(1, len(case_ids))),
        "pred_empty_rate_2": float(empty_pred_counts[2] / max(1, len(case_ids))),
    }


def add_stability_metrics_to_row(history_rows: Sequence[Dict], row: Dict, window: int = 5) -> None:
    if "val_dice_mean" not in row or "val_hd95_mean" not in row:
        return
    eval_rows = [r for r in history_rows if "val_dice_mean" in r and "val_hd95_mean" in r]
    eval_rows.append(row)
    tail = eval_rows[-max(2, int(window)):]
    dice_vals = np.asarray([float(r.get("val_dice_mean", np.nan)) for r in tail], dtype=np.float32)
    hd95_vals = np.asarray([float(r.get("val_hd95_mean", np.nan)) for r in tail], dtype=np.float32)
    row["val_dice_stab_mean"] = float(np.nanmean(dice_vals))
    row["val_dice_stab_std"] = float(np.nanstd(dice_vals))
    row["val_hd95_stab_mean"] = float(np.nanmean(hd95_vals))
    row["val_hd95_stab_std"] = float(np.nanstd(hd95_vals))


def _fmt_metric(v: Optional[float], nd: int = 4) -> str:
    if v is None:
        return "na"
    try:
        fv = float(v)
    except Exception:
        return "na"
    if np.isnan(fv):
        return "nan"
    return f"{fv:.{nd}f}"


def build_epoch_log_line(row: Dict, eval_now: bool = False) -> str:
    ep = int(row.get("epoch", -1))
    tr_loss = _fmt_metric(row.get("train_loss"), 4)
    tr_dice = _fmt_metric(row.get("train_dice_mean"), 4)
    lr = _fmt_metric(row.get("lr"), 6)
    et = _fmt_metric(row.get("epoch_time"), 1)

    src = row if eval_now else {}
    val_dice = _fmt_metric(src.get("val_dice_mean"), 4)
    val_hd95 = _fmt_metric(src.get("val_hd95_mean"), 3)
    hd95_stab_mean = _fmt_metric(src.get("val_hd95_stab_mean"), 3)
    hd95_stab_std = _fmt_metric(src.get("val_hd95_stab_std"), 3)

    return (
        f"[E{ep:04d}] "
        f"train_loss={tr_loss} train_dice={tr_dice} lr={lr} epoch_s={et} | "
        f"eval_now={'Y' if eval_now else 'N'} "
        f"val_dice={val_dice} val_hd95={val_hd95} "
        f"hd95_stab_mean={hd95_stab_mean} hd95_stab_std={hd95_stab_std}"
    )


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    hw = detect_hardware(args.device)
    suggest_runtime_defaults(args, hw)
    print_runtime_plan(args, hw)

    if args.device == "cuda" and not hw.cuda_available:
        args.device = "cpu"
        print("[warn] CUDA not available, falling back to CPU")

    if args.num_workers > 0 and args.device == "cpu":
        max_cpu_workers = max(1, min(6, os_cpu_count() // 2))
        if args.num_workers > max_cpu_workers:
            args.num_workers = max_cpu_workers

    raw_root = Path(args.raw_root)
    split_file = Path(args.splits_file)
    out_dir = Path(args.output_dir) / f"fold_{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / "history.jsonl"
    ckpt_last = out_dir / "last_model.pth"
    curves_path = out_dir / "curves.png"
    history_csv_path = out_dir / "history.csv"
    metrics_md_path = out_dir / "metrics_dashboard.md"

    if not args.resume:
        backup_file_if_exists(history_path)
        backup_file_if_exists(history_csv_path)
        backup_file_if_exists(metrics_md_path)
        backup_file_if_exists(curves_path)

    train_ids, val_ids = load_split_ids(split_file, args.fold)
    if args.max_train_cases > 0:
        train_ids = train_ids[: args.max_train_cases]
    if args.max_val_cases > 0:
        val_ids = val_ids[: args.max_val_cases]

    case_meta = build_case_meta(raw_root, train_ids + val_ids, min_fg=args.min_fg_pixels)
    train_ids = [x for x in train_ids if x in case_meta]
    val_ids = [x for x in val_ids if x in case_meta]

    train_meta = {k: case_meta[k] for k in train_ids}
    eval_meta = {k: case_meta[k] for k in train_ids + val_ids}
    train_cache = CaseCache(train_meta, max_cases=args.cache_cases)
    eval_cache = CaseCache(eval_meta, max_cases=max(args.cache_cases, 8))

    train_set = SliceDataset(
        case_ids=train_ids,
        case_cache=train_cache,
        steps_per_epoch=max(1, min(len(train_ids), args.active_train_cases) * args.items_per_case),
        image_size=args.image_size,
        fg_prob=args.fg_prob,
        use_augment=not args.no_augment,
        active_cases=args.active_train_cases,
    )
    loader_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": True,
        "num_workers": args.num_workers,
        "pin_memory": args.device == "cuda",
        "persistent_workers": args.num_workers > 0,
    }
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = max(2, args.prefetch_factor)
    train_loader = DataLoader(train_set, **loader_kwargs)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    model = UNet2p5D(in_ch=12, out_ch=3, base=args.base_filters).to(device)
    crit = DiceFocalLoss(class_weights=(args.w_wt, args.w_tc, args.w_et), gamma=args.focal_gamma).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.min_lr)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda" and args.amp))

    best = {"dice_mean": -1.0}
    t0 = time.time()
    start_epoch = 1

    if args.resume and ckpt_last.exists():
        ckpt = torch.load(ckpt_last, map_location=device)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt and ckpt["scaler"] is not None:
            scaler.load_state_dict(ckpt["scaler"])
        best = ckpt.get("best", best)
        start_epoch = int(ckpt.get("epoch", 0)) + 1

    start_epoch = max(start_epoch, load_last_epoch(history_path) + 1)

    eval_cases = val_ids[: max(1, min(len(val_ids), args.eval_cases))]
    history_rows: List[Dict[str, float]] = []

    effective_batch = int(args.batch_size * max(1, args.grad_accum_steps))

    for ep in range(start_epoch, args.epochs + 1):
        model.train()
        train_losses = []
        train_dices = []
        ep_start = time.time()
        opt.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(train_loader, start=1):
            x = batch["image"].to(device, non_blocking=True)
            y = batch["target"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda" and args.amp)):
                logits = model(x)
                loss = crit(logits, y) / max(1, args.grad_accum_steps)
            scaler.scale(loss).backward()
            do_step = (step_idx % max(1, args.grad_accum_steps) == 0) or (step_idx == len(train_loader))
            if do_step:
                if args.grad_clip > 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            train_losses.append(float(loss.item() * max(1, args.grad_accum_steps)))
            train_dices.append(dice_per_class_from_logits(logits.detach(), y.detach()))

        sched.step()
        train_dices = np.stack(train_dices, axis=0)
        train_dice_mean = float(np.nanmean(train_dices))
        row = {
            "epoch": ep,
            "train_loss": float(np.mean(train_losses)),
            "train_dice_mean": train_dice_mean,
            "lr": float(sched.get_last_lr()[0]),
            "epoch_time": float(time.time() - ep_start),
            "effective_batch": float(effective_batch),
        }

        eval_now = bool(ep % args.eval_every == 0 or ep == args.epochs)
        if eval_now:
            val = evaluate_casewise(
                model,
                eval_cache,
                eval_cases,
                args.image_size,
                device,
                args.hd95_stride,
                args.max_eval_slices,
                thresholds=(args.th_wt, args.th_tc, args.th_et),
                min_component_sizes=(args.min_cc_wt, args.min_cc_tc, args.min_cc_et),
                tta=args.val_tta,
                vis_dir=out_dir / "visuals",
                epoch=ep,
                max_visual_cases=args.max_visual_cases,
            )
            row.update({f"val_{k}": v for k, v in val.items()})
            add_stability_metrics_to_row(history_rows, row, window=args.stability_window)
            if val["dice_mean"] > best["dice_mean"]:
                best = dict(val)
                best["epoch"] = ep
                ckpt = {
                    "epoch": ep,
                    "model": model.state_dict(),
                    "args": vars(args),
                    "best": best,
                }
                torch.save(ckpt, out_dir / "best_model.pth")

        append_jsonl(history_path, row)
        history_rows.append(row)
        export_history_csv(history_rows, history_csv_path)
        export_curves(history_rows, curves_path)
        export_metrics_markdown(history_rows, metrics_md_path)

        torch.save(
            {
                "epoch": ep,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "scaler": scaler.state_dict() if (device.type == "cuda" and args.amp) else None,
                "best": best,
                "args": vars(args),
            },
            ckpt_last,
        )
        print(build_epoch_log_line(row, eval_now=eval_now), flush=True)

    total_time = time.time() - t0
    peak_vram_gb = None
    if device.type == "cuda":
        peak_vram_gb = float(torch.cuda.max_memory_allocated() / (1024 ** 3))

    summary = {
        "fold": args.fold,
        "train_cases": len(train_ids),
        "val_cases": len(val_ids),
        "eval_cases": len(eval_cases),
        "epochs": args.epochs,
        "total_time_sec": total_time,
        "mean_epoch_time_sec": total_time / max(1, args.epochs),
        "peak_vram_gb": peak_vram_gb,
        "best": best,
        "device": str(device),
        "start_epoch": start_epoch,
        "completed_epochs": max(0, args.epochs - start_epoch + 1),
        "stability_window": int(args.stability_window),
        "hardware": {
            "cpu_count": hw.cpu_count,
            "cuda_available": hw.cuda_available,
            "gpu_name": hw.gpu_name,
            "vram_gb": round(hw.vram_gb, 2),
            "runtime_device": str(device),
        },
    }

    if history_path.exists():
        rows = []
        with open(history_path, "r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rows.append(json.loads(ln))
                except Exception:
                    continue
        if rows:
            rows_eval = [r for r in rows if "val_dice_mean" in r and "val_hd95_mean" in r]
            tail = rows_eval[-10:]
            if tail:
                dices_t = np.asarray([float(x["val_dice_mean"]) for x in tail], dtype=np.float32)
                hd95_t = np.asarray([float(x["val_hd95_mean"]) for x in tail], dtype=np.float32)
                summary["tail10_dice_mean"] = float(np.nanmean(dices_t))
                summary["tail10_dice_std"] = float(np.nanstd(dices_t))
                summary["tail10_hd95_mean"] = float(np.nanmean(hd95_t))
                summary["tail10_hd95_std"] = float(np.nanstd(hd95_t))
                summary["latest"] = tail[-1]

    summary["artifacts"] = {
        "history_jsonl": str(history_path),
        "history_csv": str(history_csv_path),
        "metrics_dashboard_md": str(metrics_md_path),
        "curves_png": str(curves_path),
        "visuals_dir": str(out_dir / "visuals"),
        "best_model": str(out_dir / "best_model.pth"),
        "last_model": str(ckpt_last),
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("Saved:", out_dir / "summary.json")


def export_history_csv(rows: Sequence[Dict], out_csv: Path) -> None:
    if not rows:
        return
    keys: List[str] = []
    for row in rows:
        for k in row.keys():
            if k not in keys:
                keys.append(k)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def export_metrics_markdown(rows: Sequence[Dict], out_md: Path) -> None:
    eval_rows = [r for r in rows if "val_hd95_mean" in r]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 2.5D Training Metrics Dashboard",
        "",
        "| Epoch | Train Dice | Val Dice | Val HD95 | HD95 Stab Mean | HD95 Stab Std | ET Empty Rate |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in eval_rows[-30:]:
        lines.append(
            "| "
            + f"{int(r.get('epoch', -1))} | "
            + f"{_fmt_metric(r.get('train_dice_mean'), 4)} | "
            + f"{_fmt_metric(r.get('val_dice_mean'), 4)} | "
            + f"{_fmt_metric(r.get('val_hd95_mean'), 3)} | "
            + f"{_fmt_metric(r.get('val_hd95_stab_mean'), 3)} | "
            + f"{_fmt_metric(r.get('val_hd95_stab_std'), 3)} | "
            + f"{_fmt_metric(r.get('val_pred_empty_rate_2'), 3)} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def infer_effective_batch_size(args: argparse.Namespace, hw: HardwareProfile) -> int:
    if args.batch_size > 0:
        return int(args.batch_size)
    if hw.cuda_available:
        if hw.vram_gb >= 20:
            return 20
        if hw.vram_gb >= 12:
            return 10
        if hw.vram_gb >= 8:
            return 6
        return 4
    return 2


def export_curves(rows: Sequence[Dict], out_png: Path) -> None:
    if not rows:
        return
    epochs = [int(r.get("epoch", i + 1)) for i, r in enumerate(rows)]
    train_loss = [float(r.get("train_loss", np.nan)) for r in rows]
    train_dice = [float(r.get("train_dice_mean", np.nan)) for r in rows]
    val_dice = [float(r.get("val_dice_mean", np.nan)) if "val_dice_mean" in r else np.nan for r in rows]
    val_hd95 = [float(r.get("val_hd95_mean", np.nan)) if "val_hd95_mean" in r else np.nan for r in rows]
    lr = [float(r.get("lr", np.nan)) for r in rows]
    t_ep = [float(r.get("epoch_time", np.nan)) for r in rows]

    val_hd95_stab_std = [float(r.get("val_hd95_stab_std", np.nan)) if "val_hd95_stab_std" in r else np.nan for r in rows]

    pred_empty_et = [float(r.get("val_pred_empty_rate_2", np.nan)) if "val_pred_empty_rate_2" in r else np.nan for r in rows]

    fig, ax = plt.subplots(2, 4, figsize=(18, 8))

    ax[0, 0].plot(epochs, train_loss, color="#1f77b4")
    ax[0, 0].set_title("Train Loss")
    ax[0, 0].grid(alpha=0.25)

    ax[0, 1].plot(epochs, train_dice, color="#2ca02c", label="train")
    ax[0, 1].plot(epochs, val_dice, color="#d62728", label="val")
    ax[0, 1].set_title("Dice Mean")
    ax[0, 1].legend()
    ax[0, 1].grid(alpha=0.25)

    ax[0, 2].plot(epochs, val_hd95, color="#9467bd")
    ax[0, 2].set_title("Val HD95 Mean")
    ax[0, 2].grid(alpha=0.25)

    for ci in range(3):
        vals = [float(r.get(f"val_dice_{ci}", np.nan)) if f"val_dice_{ci}" in r else np.nan for r in rows]
        ax[1, 0].plot(epochs, vals, label=REGION_NAMES[ci])
    ax[1, 0].set_title("Val Dice by Region")
    ax[1, 0].legend()
    ax[1, 0].grid(alpha=0.25)

    for ci in range(3):
        vals = [float(r.get(f"val_hd95_{ci}", np.nan)) if f"val_hd95_{ci}" in r else np.nan for r in rows]
        ax[1, 1].plot(epochs, vals, label=REGION_NAMES[ci])
    ax[1, 1].set_title("Val HD95 by Region")
    ax[1, 1].legend()
    ax[1, 1].grid(alpha=0.25)

    ax[1, 2].plot(epochs, lr, label="lr", color="#ff7f0e")
    ax[1, 2].plot(epochs, t_ep, label="epoch_time", color="#17becf")
    ax[1, 2].set_title("LR and Epoch Time")
    ax[1, 2].legend()
    ax[1, 2].grid(alpha=0.25)

    ax[1, 3].plot(epochs, val_hd95_stab_std, label="hd95 stab std", color="#8c564b")
    ax[1, 3].set_title("HD95 Stability Std")
    ax[1, 3].legend()
    ax[1, 3].grid(alpha=0.25)

    ax[0, 3].plot(epochs, pred_empty_et, label="ET empty rate", color="#bcbd22")
    ax[0, 3].set_title("ET Empty Prediction Rate")
    ax[0, 3].legend()
    ax[0, 3].grid(alpha=0.25)

    for axis in ax.flat:
        axis.set_xlabel("Epoch")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Practical 2.5D slice segmentation baseline for BraTS")
    p.add_argument("--raw-root", default=r"D:\nnUNet_raw\Dataset001_BraTS")
    p.add_argument("--splits-file", default=r"D:\nnUNet_preprocessed\Dataset001_BraTS\splits_final.json")
    p.add_argument("--output-dir", default=r"D:\brain-tumor-segmentation\logs\2d_practical")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--stability-window", type=int, default=5, help="Window size for HD95/Dice stability statistics")
    p.add_argument("--eval-cases", type=int, default=12)
    p.add_argument("--max-train-cases", type=int, default=240)
    p.add_argument("--max-val-cases", type=int, default=60)
    p.add_argument("--items-per-case", type=int, default=10)
    p.add_argument("--active-train-cases", type=int, default=48, help="Number of train cases sampled for the current run")
    p.add_argument("--min-fg-pixels", type=int, default=12)
    p.add_argument("--image-size", type=int, default=192)
    p.add_argument("--base-filters", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=0, help="0 = auto-tune by hardware")
    p.add_argument("--num-workers", type=int, default=-1, help="-1 = auto-tune by hardware")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--hd95-stride", type=int, default=2, help="Downsample stride for HD95 evaluation to reduce memory")
    p.add_argument("--max-eval-slices", type=int, default=96, help="Cap per-case evaluated slices to keep memory/runtime bounded")
    p.add_argument("--fg-prob", type=float, default=0.8, help="Foreground slice sampling probability")
    p.add_argument("--cache-cases", type=int, default=16, help="Maximum in-memory case cache size")
    p.add_argument("--prefetch-factor", type=int, default=2)
    p.add_argument("--no-augment", action="store_true", help="Disable training augmentations")
    p.add_argument("--grad-clip", type=float, default=8.0)
    p.add_argument("--grad-accum-steps", type=int, default=1, help="Gradient accumulation steps to increase effective batch")
    p.add_argument("--focal-gamma", type=float, default=2.0)
    p.add_argument("--w-wt", type=float, default=1.0)
    p.add_argument("--w-tc", type=float, default=1.8)
    p.add_argument("--w-et", type=float, default=2.4)
    p.add_argument("--th-wt", type=float, default=0.45)
    p.add_argument("--th-tc", type=float, default=0.35)
    p.add_argument("--th-et", type=float, default=0.30)
    p.add_argument("--min-cc-wt", type=int, default=40)
    p.add_argument("--min-cc-tc", type=int, default=0)
    p.add_argument("--min-cc-et", type=int, default=0)
    p.add_argument("--val-tta", action="store_true", help="Enable horizontal+vertical TTA in validation")
    p.add_argument("--max-visual-cases", type=int, default=3, help="Validation preview images saved per eval epoch")
    return p


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    train(args)
