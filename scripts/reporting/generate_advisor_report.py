import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def nnunet_stats(csv_path: Path) -> dict:
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["dice_0", "dice_1", "dice_2", "hd95_mean", "epoch_time"]).copy()
    df["dice_mean"] = df[["dice_0", "dice_1", "dice_2"]].mean(axis=1)
    tail = df.tail(min(10, len(df)))

    return {
        "epochs": int(len(df)),
        "best_dice": float(df["dice_mean"].max()),
        "best_hd95": float(df["hd95_mean"].min()),
        "tail_dice_mean": float(tail["dice_mean"].mean()),
        "tail_dice_std": float(tail["dice_mean"].std(ddof=0)),
        "tail_hd95_mean": float(tail["hd95_mean"].mean()),
        "tail_hd95_std": float(tail["hd95_mean"].std(ddof=0)),
        "mean_epoch_time": float(df["epoch_time"].mean()),
    }


def practical25d_stats(history_csv: Path, summary_json: Path) -> dict:
    hist = pd.read_csv(history_csv)
    ev = hist.dropna(subset=["val_dice_mean", "val_hd95_mean"]).copy()
    summary = json.loads(summary_json.read_text(encoding="utf-8"))

    tail = ev.tail(min(10, len(ev))) if len(ev) > 0 else ev
    best = summary.get("best", {})

    return {
        "eval_points": int(len(ev)),
        "best_dice": float(best.get("dice_mean", np.nan)),
        "best_hd95": float(best.get("hd95_mean", np.nan)),
        "tail_dice_mean": float(tail["val_dice_mean"].mean()) if len(tail) else float("nan"),
        "tail_dice_std": float(tail["val_dice_mean"].std(ddof=0)) if len(tail) else float("nan"),
        "tail_hd95_mean": float(tail["val_hd95_mean"].mean()) if len(tail) else float("nan"),
        "tail_hd95_std": float(tail["val_hd95_mean"].std(ddof=0)) if len(tail) else float("nan"),
        "mean_epoch_time": float(summary.get("mean_epoch_time_sec", np.nan)),
    }


def quality_score(s: dict) -> float:
    # stability-first score: reward Dice, penalize HD95 level/variance and runtime
    dice = s.get("tail_dice_mean", np.nan)
    hd = s.get("tail_hd95_mean", np.nan)
    hd_std = s.get("tail_hd95_std", np.nan)
    tm = s.get("mean_epoch_time", np.nan)
    if any(np.isnan([dice, hd, hd_std, tm])):
        return float("nan")
    return float(dice - 0.15 * np.log1p(hd) - 0.08 * np.log1p(hd_std) - 0.03 * np.log1p(tm))


def main() -> None:
    p = argparse.ArgumentParser(description="Generate advisor-facing quality report")
    p.add_argument("--nnunet-csv", default=r"D:\brain-tumor-segmentation\logs\fold0_metrics.csv")
    p.add_argument("--practical-history", default=r"D:\brain-tumor-segmentation\logs\2d_practical\fold_0\history.csv")
    p.add_argument("--practical-summary", default=r"D:\brain-tumor-segmentation\logs\2d_practical\fold_0\summary.json")
    p.add_argument("--out-md", default=r"D:\brain-tumor-segmentation\docs\ADVISOR_REPORT.md")
    p.add_argument("--out-json", default=r"D:\brain-tumor-segmentation\logs\analysis\advisor_report.json")
    args = p.parse_args()

    nn = nnunet_stats(Path(args.nnunet_csv))
    p25 = practical25d_stats(Path(args.practical_history), Path(args.practical_summary))

    nn_score = quality_score(nn)
    p25_score = quality_score(p25)
    recommended = "nnUNet 3D" if (np.isnan(p25_score) or nn_score >= p25_score) else "2.5D Practical"

    report = {
        "nnunet": nn,
        "practical_25d": p25,
        "quality_score": {"nnunet": nn_score, "practical_25d": p25_score},
        "recommended_model_for_advisor": recommended,
        "selection_rule": "tail-window composite (dice_mean, hd95_mean, hd95_std, epoch_time)",
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md = f"""# Advisor Report

## Executive Judgment

- Recommended model for rigorous advisor review: **{recommended}**
- Selection basis: **tail-window stability + efficiency composite**, not single best epoch.

## Quantitative Snapshot

| Model | Tail Dice Mean | Tail Dice Std | Tail HD95 Mean | Tail HD95 Std | Mean Epoch Time (s) | Composite Score |
|---|---:|---:|---:|---:|---:|---:|
| nnUNet 3D (fold0) | {nn['tail_dice_mean']:.4f} | {nn['tail_dice_std']:.4f} | {nn['tail_hd95_mean']:.4f} | {nn['tail_hd95_std']:.4f} | {nn['mean_epoch_time']:.2f} | {nn_score:.4f} |
| 2.5D Practical (fold0) | {p25['tail_dice_mean']:.4f} | {p25['tail_dice_std']:.4f} | {p25['tail_hd95_mean']:.4f} | {p25['tail_hd95_std']:.4f} | {p25['mean_epoch_time']:.2f} | {p25_score:.4f} |

## Strict Critique (Advisor Perspective)

1. Full cross-fold benchmark is still incomplete; fold0-only conclusions remain limited.
2. HD95 remains the dominant risk metric; model quality claims must prioritize boundary stability over best Dice points.
3. 2.5D practical path demonstrates strong efficiency but still underperforms 3D on boundary fidelity.
4. Process robustness on Windows multiprocessing remains a reproducibility risk and should be explicitly documented.

## Action Items Before Final Defense/Release

1. Freeze model-choice criterion as tail-window composite and avoid best-point reporting.
2. Complete remaining folds (or clearly scope report as fold0-only with limitation statement).
3. Attach one experiment card per claimed result with command, seed, and artifact paths.
4. Keep a risk table (HD95 volatility, worker crash risk, data split sensitivity) in release docs.

Artifacts:
- JSON report: `{out_json}`
"""
    Path(args.out_md).write_text(md, encoding="utf-8")
    print("written:", args.out_md)
    print("written:", out_json)


if __name__ == "__main__":
    main()
