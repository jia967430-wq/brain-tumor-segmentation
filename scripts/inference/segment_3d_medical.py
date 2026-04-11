import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
from scipy import ndimage

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from scripts.common.env_utils import get_repo_root


@dataclass
class CaseInfo:
    case_id: str
    case_dir: Path
    modality_paths: List[Path]


def _repo_root() -> Path:
    return get_repo_root()


def _sanitize_case_id(raw: str) -> str:
    cid = re.sub(r"[^A-Za-z0-9_-]+", "_", raw.strip())
    return cid.strip("_") or "case"


def _list_nii_files(case_dir: Path) -> List[Path]:
    return sorted(
        [
            p
            for p in case_dir.iterdir()
            if p.is_file() and (p.name.lower().endswith(".nii") or p.name.lower().endswith(".nii.gz"))
        ]
    )


def _modality_from_name(name: str) -> Optional[int]:
    lower = name.lower()

    m = re.search(r"_000([0-3])\.nii(\.gz)?$", lower)
    if m:
        return int(m.group(1))

    tokens = [t for t in re.split(r"[_\-.]+", lower) if t]

    if any(t in {"t1n", "t1"} for t in tokens):
        return 0
    if any(t in {"t1c", "t1ce"} for t in tokens):
        return 1
    if any(t in {"t2w", "t2"} for t in tokens):
        return 2
    if any(t in {"t2f", "flair"} for t in tokens):
        return 3

    return None


def _discover_modalities(case_dir: Path) -> List[Path]:
    files = _list_nii_files(case_dir)
    if not files:
        raise FileNotFoundError(f"No NIfTI files found in {case_dir}")

    bucket: Dict[int, List[Path]] = {0: [], 1: [], 2: [], 3: []}
    for f in files:
        mid = _modality_from_name(f.name)
        if mid is not None:
            bucket[mid].append(f)

    missing = [k for k, v in bucket.items() if len(v) == 0]
    if missing:
        raise ValueError(
            f"Cannot detect all 4 modalities in {case_dir}. Missing channels: {missing}. "
            f"Supported names include *_0000..0003.nii.gz or BraTS-like t1n/t1c/t2w/t2f."
        )

    selected = [sorted(bucket[i])[0] for i in range(4)]
    return selected


def _load_case_infos(case_dir: Optional[Path], input_dir: Optional[Path]) -> List[CaseInfo]:
    if bool(case_dir) == bool(input_dir):
        raise ValueError("Provide exactly one of --case-dir or --input-dir")

    cases: List[CaseInfo] = []
    if case_dir is not None:
        cid = _sanitize_case_id(case_dir.name)
        cases.append(CaseInfo(cid, case_dir, _discover_modalities(case_dir)))
        return cases

    subdirs = sorted([p for p in input_dir.iterdir() if p.is_dir()])
    if not subdirs:
        raise FileNotFoundError(f"No case subdirectories found in {input_dir}")

    for d in subdirs:
        try:
            modalities = _discover_modalities(d)
            cid = _sanitize_case_id(d.name)
            cases.append(CaseInfo(cid, d, modalities))
        except Exception:
            continue

    if not cases:
        raise RuntimeError(f"No valid cases found in {input_dir}")
    return cases


def _copy_or_convert_to_niigz(src: Path, dst_niigz: Path) -> None:
    if src.name.lower().endswith(".nii.gz"):
        shutil.copy2(src, dst_niigz)
        return
    if src.name.lower().endswith(".nii"):
        img = nib.load(str(src))
        nib.save(img, str(dst_niigz))
        return
    raise ValueError(f"Unsupported input file: {src}")


def _prepare_staging(cases: Sequence[CaseInfo], staging_dir: Path) -> Tuple[List[List[str]], Dict[str, Path]]:
    staging_dir.mkdir(parents=True, exist_ok=True)
    list_of_lists: List[List[str]] = []
    flair_map: Dict[str, Path] = {}

    for c in cases:
        row: List[str] = []
        for idx, src in enumerate(c.modality_paths):
            dst = staging_dir / f"{c.case_id}_{idx:04d}.nii.gz"
            _copy_or_convert_to_niigz(src, dst)
            row.append(str(dst))
        flair_map[c.case_id] = c.modality_paths[3]
        list_of_lists.append(row)

    return list_of_lists, flair_map


def _parse_folds(folds: str) -> Union[Tuple[int, ...], Tuple[str, ...]]:
    text = folds.strip().lower()
    if text == "all":
        return ("all",)
    out = tuple(int(x.strip()) for x in folds.split(",") if x.strip())
    if not out:
        raise ValueError("--folds cannot be empty")
    return out


def _compute_volumes(seg_path: Path) -> Dict[str, float]:
    nii = nib.load(str(seg_path))
    seg = nii.get_fdata().astype(np.int16)
    spacing = nii.header.get_zooms()[:3]
    voxel_mm3 = float(np.prod(spacing))

    def vol_ml(mask: np.ndarray) -> float:
        return float(mask.sum() * voxel_mm3 / 1000.0)

    ncr = seg == 1
    ed = seg == 2
    # Some nnUNet outputs use consecutive labels {0,1,2,3} for BraTS classes.
    # Treat label 3 as ET when label 4 is absent.
    if np.any(seg == 4):
        et = seg == 4
        et_label = 4
    else:
        et = seg == 3
        et_label = 3
    wt = seg > 0
    tc = np.logical_or(seg == 1, seg == 4)
    if et_label == 3:
        tc = np.logical_or(seg == 1, seg == 3)

    return {
        "voxel_spacing_mm": [float(spacing[0]), float(spacing[1]), float(spacing[2])],
        "voxel_volume_mm3": voxel_mm3,
        "volumes_ml": {
            "WT": vol_ml(wt),
            "TC": vol_ml(tc),
            "ET": vol_ml(et),
            "NCR": vol_ml(ncr),
            "ED": vol_ml(ed),
        },
        "label_mapping": {"NCR": 1, "ED": 2, "ET": et_label},
    }


def _postprocess_labels(
    seg: np.ndarray,
    min_component_voxels: int = 0,
    keep_largest_per_label: bool = False,
) -> Tuple[np.ndarray, Dict[str, Dict[str, int]]]:
    out = seg.copy()
    stats: Dict[str, Dict[str, int]] = {}

    present_labels = sorted(int(x) for x in np.unique(out) if int(x) > 0)
    for lb in present_labels:
        mask = out == lb
        if not np.any(mask):
            stats[str(lb)] = {"components_before": 0, "components_after": 0, "removed_voxels": 0}
            continue

        cc, num = ndimage.label(mask)
        if num == 0:
            stats[str(lb)] = {"components_before": 0, "components_after": 0, "removed_voxels": 0}
            continue

        keep = np.zeros(num + 1, dtype=bool)
        keep[0] = False
        removed_voxels = 0

        sizes = np.bincount(cc.ravel(), minlength=num + 1)
        if keep_largest_per_label:
            largest = int(np.argmax(sizes[1:])) + 1
            keep[largest] = True
        else:
            keep[1:] = True

        if min_component_voxels > 0:
            for idx in range(1, num + 1):
                if sizes[idx] < min_component_voxels:
                    keep[idx] = False

        drop = ~keep[cc]
        removed_voxels = int(np.sum(mask & drop))
        out[mask & drop] = 0

        comps_after = 0
        if np.any(out == lb):
            _, comps_after = ndimage.label(out == lb)
        stats[str(lb)] = {
            "components_before": int(num),
            "components_after": int(comps_after),
            "removed_voxels": removed_voxels,
        }

    return out, stats


def _postprocess_segmentation_file(
    seg_path: Path,
    min_component_voxels: int = 0,
    keep_largest_per_label: bool = False,
) -> Dict[str, Dict[str, int]]:
    nii = nib.load(str(seg_path))
    seg = nii.get_fdata().astype(np.int16)
    pp_seg, stats = _postprocess_labels(
        seg,
        min_component_voxels=min_component_voxels,
        keep_largest_per_label=keep_largest_per_label,
    )
    if not np.array_equal(pp_seg, seg):
        nib.save(nib.Nifti1Image(pp_seg.astype(np.int16), nii.affine, nii.header), str(seg_path))
    return stats


def _normalize_img(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    if np.allclose(x.max(), x.min()):
        return np.zeros_like(x, dtype=np.float32)
    p1 = np.percentile(x, 1)
    p99 = np.percentile(x, 99)
    x = np.clip(x, p1, p99)
    x = (x - x.min()) / (x.max() - x.min() + 1e-8)
    return x


def _overlay_rgb(base: np.ndarray, seg: np.ndarray) -> np.ndarray:
    base = _normalize_img(base)
    rgb = np.stack([base, base, base], axis=-1)

    colors = {
        1: np.array([1.0, 0.85, 0.1], dtype=np.float32),
        2: np.array([0.2, 0.6, 1.0], dtype=np.float32),
        3: np.array([1.0, 0.2, 0.2], dtype=np.float32),
        4: np.array([1.0, 0.2, 0.2], dtype=np.float32),
    }
    alpha = 0.45
    for lb, color in colors.items():
        m = seg == lb
        if np.any(m):
            rgb[m] = (1 - alpha) * rgb[m] + alpha * color
    return np.clip(rgb, 0, 1)


def _make_preview(flair_path: Path, seg_path: Path, out_png: Path) -> None:
    img = nib.load(str(flair_path)).get_fdata().astype(np.float32)
    seg = nib.load(str(seg_path)).get_fdata().astype(np.int16)

    tumor = seg > 0
    if np.any(tumor):
        ax_idx = int(np.argmax(tumor.sum(axis=(0, 1))))
        cor_idx = int(np.argmax(tumor.sum(axis=(0, 2))))
        sag_idx = int(np.argmax(tumor.sum(axis=(1, 2))))
    else:
        ax_idx = img.shape[2] // 2
        cor_idx = img.shape[1] // 2
        sag_idx = img.shape[0] // 2

    views = [
        (np.rot90(img[:, :, ax_idx]), np.rot90(seg[:, :, ax_idx]), f"Axial z={ax_idx}"),
        (np.rot90(img[:, cor_idx, :]), np.rot90(seg[:, cor_idx, :]), f"Coronal y={cor_idx}"),
        (np.rot90(img[sag_idx, :, :]), np.rot90(seg[sag_idx, :, :]), f"Sagittal x={sag_idx}"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, (vimg, vseg, title) in zip(axes, views):
        ax.imshow(_overlay_rgb(vimg, vseg))
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


def run_inference(args: argparse.Namespace) -> None:
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    repo = _repo_root()
    model_folder = Path(args.model_folder) if args.model_folder else (
        repo / "nnUNet_results" / "Dataset001_BraTS" / "nnUNetTrainer__nnUNetPlans__3d_fullres"
    )
    if not model_folder.exists():
        raise FileNotFoundError(f"Model folder not found: {model_folder}")

    case_dir = Path(args.case_dir) if args.case_dir else None
    input_dir = Path(args.input_dir) if args.input_dir else None
    cases = _load_case_infos(case_dir, input_dir)

    out_root = Path(args.output_dir)
    seg_dir = out_root / "segmentations"
    rep_dir = out_root / "reports"
    prv_dir = out_root / "previews"
    seg_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    prv_dir.mkdir(parents=True, exist_ok=True)

    staging_base = Path(args.staging_dir) if args.staging_dir else Path(
        tempfile.mkdtemp(prefix="nnunet_staging_", dir=str(out_root))
    )
    staging_base.mkdir(parents=True, exist_ok=True)

    list_of_lists, flair_map = _prepare_staging(cases, staging_base)

    device = torch.device(args.device)
    predictor = nnUNetPredictor(
        tile_step_size=args.tile_step_size,
        use_gaussian=True,
        use_mirroring=not args.disable_tta,
        perform_everything_on_device=(device.type == "cuda"),
        device=device,
        verbose=args.verbose,
        allow_tqdm=True,
    )
    predictor.initialize_from_trained_model_folder(
        model_training_output_dir=str(model_folder),
        use_folds=_parse_folds(args.folds),
        checkpoint_name=args.checkpoint,
    )

    predictor.predict_from_files(
        list_of_lists_or_source_folder=list_of_lists,
        output_folder_or_list_of_truncated_output_files=str(seg_dir),
        save_probabilities=args.save_probabilities,
        overwrite=args.overwrite,
        num_processes_preprocessing=args.num_processes_preprocessing,
        num_processes_segmentation_export=args.num_processes_export,
    )

    run_summary = {
        "model_folder": str(model_folder),
        "checkpoint": args.checkpoint,
        "folds": args.folds,
        "num_cases": len(cases),
        "cases": [],
    }

    for c in cases:
        seg_path = seg_dir / f"{c.case_id}.nii.gz"
        if not seg_path.exists():
            continue

        post_stats: Optional[Dict[str, Dict[str, int]]] = None
        if args.postprocess_min_component_voxels > 0 or args.postprocess_keep_largest_per_label:
            post_stats = _postprocess_segmentation_file(
                seg_path,
                min_component_voxels=args.postprocess_min_component_voxels,
                keep_largest_per_label=args.postprocess_keep_largest_per_label,
            )

        report = _compute_volumes(seg_path)
        report["case_id"] = c.case_id
        report["segmentation_path"] = str(seg_path)
        report["postprocess"] = {
            "enabled": bool(post_stats is not None),
            "min_component_voxels": int(args.postprocess_min_component_voxels),
            "keep_largest_per_label": bool(args.postprocess_keep_largest_per_label),
            "stats": post_stats,
        }

        report_path = rep_dir / f"{c.case_id}_report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        preview_path = prv_dir / f"{c.case_id}_preview.png"
        _make_preview(flair_map[c.case_id], seg_path, preview_path)

        run_summary["cases"].append(
            {
                "case_id": c.case_id,
                "segmentation": str(seg_path),
                "report": str(report_path),
                "preview": str(preview_path),
                "WT_ml": report["volumes_ml"]["WT"],
                "TC_ml": report["volumes_ml"]["TC"],
                "ET_ml": report["volumes_ml"]["ET"],
                "postprocess": report["postprocess"],
            }
        )

    with open(out_root / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(run_summary, f, ensure_ascii=False, indent=2)

    if not args.keep_staging and not args.staging_dir:
        shutil.rmtree(staging_base, ignore_errors=True)

    print(f"Done. Cases: {len(run_summary['cases'])}")
    print(f"Outputs: {out_root}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Simple 3D medical image segmentation CLI (nnUNetv2 backend)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--case-dir", type=str, help="Single case directory with 4 modalities")
    src.add_argument("--input-dir", type=str, help="Batch directory with one subdirectory per case")

    p.add_argument("--output-dir", type=str, required=True, help="Output directory")
    p.add_argument(
        "--model-folder",
        type=str,
        default=None,
        help="Trained model folder. Default: nnUNet_results/Dataset001_BraTS/nnUNetTrainer__nnUNetPlans__3d_fullres",
    )
    p.add_argument("--folds", type=str, default="0", help="Folds for ensembling, e.g. 0 or 0,1,2,3,4 or all")
    p.add_argument("--checkpoint", type=str, default="checkpoint_best.pth", help="Checkpoint file name")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--tile-step-size", type=float, default=0.5)
    p.add_argument("--num-processes-preprocessing", type=int, default=2)
    p.add_argument("--num-processes-export", type=int, default=2)
    p.add_argument("--save-probabilities", action="store_true")
    p.add_argument("--disable-tta", action="store_true", help="Disable mirror test-time augmentation")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--staging-dir", type=str, default=None, help="Optional custom staging folder")
    p.add_argument("--keep-staging", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.add_argument(
        "--postprocess-min-component-voxels",
        type=int,
        default=0,
        help="Remove predicted connected components smaller than this voxel count (0 disables)",
    )
    p.add_argument(
        "--postprocess-keep-largest-per-label",
        action="store_true",
        help="Keep only largest connected component for each tumor label (1/2/4)",
    )
    return p


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    run_inference(args)
