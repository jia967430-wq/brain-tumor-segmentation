import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


def _norm(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    p1 = np.percentile(x, 1)
    p99 = np.percentile(x, 99)
    x = np.clip(x, p1, p99)
    d = x.max() - x.min()
    if d < 1e-8:
        return np.zeros_like(x)
    return (x - x.min()) / d


def _overlay(base: np.ndarray, seg: np.ndarray) -> np.ndarray:
    base = _norm(base)
    rgb = np.stack([base, base, base], axis=-1)
    colors = {
        1: np.array([1.0, 0.85, 0.1], dtype=np.float32),
        2: np.array([0.2, 0.6, 1.0], dtype=np.float32),
        3: np.array([1.0, 0.2, 0.2], dtype=np.float32),
        4: np.array([1.0, 0.2, 0.2], dtype=np.float32),
    }
    alpha = 0.45
    for lb, c in colors.items():
        m = seg == lb
        if np.any(m):
            rgb[m] = (1 - alpha) * rgb[m] + alpha * c
    return np.clip(rgb, 0, 1)


def _best_slices(seg: np.ndarray):
    tumor = seg > 0
    if not np.any(tumor):
        return seg.shape[2] // 2, seg.shape[1] // 2, seg.shape[0] // 2
    z = int(np.argmax(tumor.sum(axis=(0, 1))))
    y = int(np.argmax(tumor.sum(axis=(0, 2))))
    x = int(np.argmax(tumor.sum(axis=(1, 2))))
    return z, y, x


def main() -> None:
    p = argparse.ArgumentParser(description="Create visual comparison PNG for one case")
    p.add_argument("--flair", required=True, help="FLAIR image path (.nii.gz)")
    p.add_argument("--pred", required=True, help="Pred segmentation path")
    p.add_argument("--gt", required=True, help="GT segmentation path")
    p.add_argument("--out", required=True, help="Output PNG path")
    args = p.parse_args()

    flair = nib.load(args.flair).get_fdata().astype(np.float32)
    pred = nib.load(args.pred).get_fdata().astype(np.int16)
    gt = nib.load(args.gt).get_fdata().astype(np.int16)
    if flair.shape != pred.shape or pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: flair={flair.shape}, pred={pred.shape}, gt={gt.shape}")

    z, y, x = _best_slices(gt)
    views = [
        (np.rot90(flair[:, :, z]), np.rot90(pred[:, :, z]), np.rot90(gt[:, :, z]), f"Axial z={z}"),
        (np.rot90(flair[:, y, :]), np.rot90(pred[:, y, :]), np.rot90(gt[:, y, :]), f"Coronal y={y}"),
        (np.rot90(flair[x, :, :]), np.rot90(pred[x, :, :]), np.rot90(gt[x, :, :]), f"Sagittal x={x}"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for j, (img, ps, gs, title) in enumerate(views):
        axes[0, j].imshow(_overlay(img, ps))
        axes[0, j].set_title(f"Pred | {title}")
        axes[0, j].axis("off")
        axes[1, j].imshow(_overlay(img, gs))
        axes[1, j].set_title(f"GT   | {title}")
        axes[1, j].axis("off")

    fig.suptitle("Top row: Prediction, Bottom row: Ground Truth", fontsize=12)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"written: {out}")


if __name__ == "__main__":
    main()
