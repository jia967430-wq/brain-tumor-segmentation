import argparse
import json
from pathlib import Path
from typing import Dict

import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_erosion, generate_binary_structure


def _to_bool(arr: np.ndarray, key: str) -> np.ndarray:
    if key == "WT":
        return arr > 0
    if key == "TC":
        return np.logical_or(arr == 1, arr == 3)
    if key == "ET":
        return arr == 3
    raise ValueError(key)


def _dice(pred: np.ndarray, gt: np.ndarray) -> float:
    inter = float(np.logical_and(pred, gt).sum())
    denom = float(pred.sum() + gt.sum())
    if denom == 0:
        return 1.0
    return 2.0 * inter / denom


def _surface(mask: np.ndarray) -> np.ndarray:
    if not np.any(mask):
        return mask
    struct = generate_binary_structure(3, 1)
    er = binary_erosion(mask, structure=struct, border_value=0)
    return np.logical_xor(mask, er)


def _hd95(pred: np.ndarray, gt: np.ndarray, spacing) -> float:
    if not np.any(pred) and not np.any(gt):
        return 0.0
    if not np.any(pred) or not np.any(gt):
        return float("inf")

    pred_s = _surface(pred)
    gt_s = _surface(gt)

    dt_gt = distance_transform_edt(~gt_s, sampling=spacing)
    dt_pred = distance_transform_edt(~pred_s, sampling=spacing)

    d_pred_to_gt = dt_gt[pred_s]
    d_gt_to_pred = dt_pred[gt_s]
    all_d = np.concatenate([d_pred_to_gt, d_gt_to_pred])
    return float(np.percentile(all_d, 95))


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate one predicted BraTS segmentation against GT label")
    p.add_argument("--pred", required=True, help="Predicted segmentation NIfTI (labels 0/1/2/3)")
    p.add_argument("--gt", required=True, help="Ground-truth label NIfTI (labels 0/1/2/3)")
    p.add_argument("--out", default=None, help="Optional JSON output path")
    args = p.parse_args()

    pred_nii = nib.load(args.pred)
    gt_nii = nib.load(args.gt)
    pred = pred_nii.get_fdata().astype(np.int16)
    gt = gt_nii.get_fdata().astype(np.int16)
    spacing = pred_nii.header.get_zooms()[:3]

    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred={pred.shape}, gt={gt.shape}")

    out: Dict[str, Dict[str, float]] = {}
    for key in ("WT", "TC", "ET"):
        pm = _to_bool(pred, key)
        gm = _to_bool(gt, key)
        out[key] = {
            "dice": _dice(pm, gm),
            "hd95_mm": _hd95(pm, gm, spacing),
            "pred_voxels": int(pm.sum()),
            "gt_voxels": int(gm.sum()),
        }

    payload = {
        "pred": str(Path(args.pred)),
        "gt": str(Path(args.gt)),
        "spacing_mm": [float(spacing[0]), float(spacing[1]), float(spacing[2])],
        "metrics": out,
    }

    print(json.dumps(payload, indent=2))
    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
