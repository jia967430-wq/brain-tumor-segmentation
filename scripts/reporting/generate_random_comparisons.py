import argparse
import random
import subprocess
import sys
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description="Run random BraTS cases and generate prediction-vs-GT comparison PNGs")
    p.add_argument("--training-root", default=r"D:\BRATS2021\ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData")
    p.add_argument("--output-root", default=r"D:\brain-tumor-segmentation\outputs\random20")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--folds", default="0")
    p.add_argument("--checkpoint", default="checkpoint_final.pth")
    p.add_argument("--device", default="cuda")
    p.add_argument("--min-component-voxels", type=int, default=200)
    args = p.parse_args()

    train_root = Path(args.training_root)
    out_root = Path(args.output_root)
    seg_out = out_root / "segmentations"
    cmp_out = out_root / "comparisons"
    out_root.mkdir(parents=True, exist_ok=True)
    cmp_out.mkdir(parents=True, exist_ok=True)

    cases = []
    for d in sorted(train_root.iterdir()):
        if not d.is_dir():
            continue
        cid = d.name
        req = [
            d / f"{cid}-t1n.nii.gz",
            d / f"{cid}-t1c.nii.gz",
            d / f"{cid}-t2w.nii.gz",
            d / f"{cid}-t2f.nii.gz",
            d / f"{cid}-seg.nii.gz",
        ]
        if all(x.exists() for x in req):
            cases.append(d)

    if len(cases) < args.n:
        raise RuntimeError(f"Not enough valid cases: found {len(cases)}, need {args.n}")

    rng = random.Random(args.seed)
    picked = rng.sample(cases, args.n)

    py = sys.executable
    summary_lines = []
    for idx, case_dir in enumerate(picked, start=1):
        cid = case_dir.name
        print(f"[{idx}/{args.n}] infer {cid}")
        infer_cmd = [
            py,
            "scripts/inference/segment_3d_medical.py",
            "--case-dir",
            str(case_dir),
            "--output-dir",
            str(out_root),
            "--folds",
            args.folds,
            "--checkpoint",
            args.checkpoint,
            "--device",
            args.device,
            "--postprocess-min-component-voxels",
            str(args.min_component_voxels),
            "--overwrite",
        ]
        subprocess.run(infer_cmd, check=True)

        pred = seg_out / f"{cid}.nii.gz"
        gt = case_dir / f"{cid}-seg.nii.gz"
        flair = case_dir / f"{cid}-t2f.nii.gz"
        out_png = cmp_out / f"{cid}_compare.png"

        cmp_cmd = [
            py,
            "scripts/reporting/make_case_comparison.py",
            "--flair",
            str(flair),
            "--pred",
            str(pred),
            "--gt",
            str(gt),
            "--out",
            str(out_png),
        ]
        subprocess.run(cmp_cmd, check=True)
        summary_lines.append(cid)

    (out_root / "selected_cases.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"Done. PNGs: {cmp_out}")


if __name__ == "__main__":
    main()
