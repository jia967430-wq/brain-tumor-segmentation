import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_nnunet_summary(csv_path: Path) -> dict:
    df = pd.read_csv(csv_path)
    df["dice_mean"] = df[["dice_0", "dice_1", "dice_2"]].mean(axis=1)
    best_dice = df.loc[df["dice_mean"].idxmax()]
    best_hd = df.loc[df["hd95_mean"].idxmin()]
    tail = df.tail(10)
    return {
        "best_dice": float(best_dice["dice_mean"]),
        "best_dice_epoch": int(best_dice["epoch"]),
        "best_hd95": float(best_hd["hd95_mean"]),
        "best_hd95_epoch": int(best_hd["epoch"]),
        "mean_epoch_time": float(df["epoch_time"].dropna().mean()),
        "tail10_dice_mean": float(tail["dice_mean"].mean()),
        "tail10_dice_std": float(tail["dice_mean"].std()),
        "tail10_hd95_mean": float(tail["hd95_mean"].mean()),
        "tail10_hd95_std": float(tail["hd95_mean"].std()),
    }


def _load_history_rows(summary_path: Path) -> List[Dict]:
    folder = summary_path.parent
    csv_path = folder / "history.csv"
    jsonl_path = folder / "history.jsonl"
    rows: List[Dict] = []

    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
        return rows

    if jsonl_path.exists():
        with open(jsonl_path, "r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rows.append(json.loads(ln))
                except Exception:
                    continue
    return rows


def load_2d_summary(summary_path: Path) -> dict:
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    b = s.get("best", {})
    rows = _load_history_rows(summary_path)
    best_row = None
    if rows:
        val_rows = [r for r in rows if str(r.get("val_dice_mean", "")).strip() not in {"", "nan", "None"}]
        if val_rows:
            best_row = max(val_rows, key=lambda r: float(r.get("val_dice_mean", -1)))

    return {
        "best_dice": float(b.get("dice_mean", float("nan"))),
        "best_dice_epoch": int(b.get("epoch", -1)),
        "best_hd95": float(b.get("hd95_mean", float("nan"))),
        "best_hd95_epoch": int(b.get("epoch", -1)),
        "mean_epoch_time": float(s.get("mean_epoch_time_sec", float("nan"))),
        "peak_vram": s.get("peak_vram_gb"),
        "train_cases": s.get("train_cases"),
        "eval_cases": s.get("eval_cases"),
        "tail10_dice_mean": s.get("tail10_dice_mean"),
        "tail10_dice_std": s.get("tail10_dice_std"),
        "tail10_hd95_mean": s.get("tail10_hd95_mean"),
        "tail10_hd95_std": s.get("tail10_hd95_std"),
        "history_rows": rows,
        "best_row": best_row,
    }


def write_markdown(out_path: Path, nn: dict, b2d: dict, report_png: Path) -> None:
    gain = b2d["best_dice"] - nn["best_dice"]
    hd_gain = nn["best_hd95"] - b2d["best_hd95"]
    txt = f"""# 2.5D Slice Baseline vs nnUNet (3D)

## Headline Comparison

| Model | Best Dice Mean | Best HD95 | Tail-10 Dice Mean | Tail-10 HD95 Mean | Tail-10 HD95 Std | Mean Epoch Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| nnUNet 3D (fold0) | {nn['best_dice']:.4f} | {nn['best_hd95']:.4f} | {nn['tail10_dice_mean']:.4f} | {nn['tail10_hd95_mean']:.4f} | {nn['tail10_hd95_std']:.4f} | {nn['mean_epoch_time']:.2f} |
| 2.5D Slice Baseline | {b2d['best_dice']:.4f} | {b2d['best_hd95']:.4f} | {float(b2d.get('tail10_dice_mean', float('nan'))):.4f} | {float(b2d.get('tail10_hd95_mean', float('nan'))):.4f} | {float(b2d.get('tail10_hd95_std', float('nan'))):.4f} | {b2d['mean_epoch_time']:.2f} |

## Delta (2.5D - nnUNet)

- Dice delta: `{gain:+.4f}`
- HD95 delta (lower is better): `{hd_gain:+.4f}`

## Key Differences

- 3D nnUNet uses volumetric context and is generally stronger on boundary consistency and small structure continuity.
- 2D slice model is much lighter and more deployable on limited compute, with faster iteration and lower memory pressure.

## Pros and Cons

### nnUNet 3D
- **Pros**: better global spatial consistency, stronger boundary quality potential, standard medical segmentation baseline.
- **Cons**: heavy GPU/VRAM requirement, slower experimentation, longer convergence.

### 2.5D Slice Baseline
- **Pros**: low compute friendly, leverages neighbor-slice context, faster iteration than full 3D.
- **Cons**: still weaker global 3D consistency than volumetric models, HD95 volatility can remain high in hard ET boundaries.

## Notes on Fairness

- nnUNet metrics are from full volumetric pipeline (`logs/fold0_metrics.csv`).
- 2.5D baseline metrics are from practical slice-context validation subset (`logs/2d_practical/fold_0/summary.json`).
- This table includes stability terms (tail-10 mean/std), not only single best points.

## Visualization Artifacts

- Dashboard plot: `{report_png}`
"""
    out_path.write_text(txt, encoding="utf-8")


def write_json_report(out_path: Path, nn: dict, b2d: dict) -> None:
    report = {
        "nnunet": nn,
        "slice2d": {k: v for k, v in b2d.items() if k not in {"history_rows", "best_row"}},
        "delta": {
            "best_dice_2d_minus_nnunet": float(b2d["best_dice"] - nn["best_dice"]),
            "best_hd95_nnunet_minus_2d": float(nn["best_hd95"] - b2d["best_hd95"]),
            "epoch_time_2d_minus_nnunet": float(b2d["mean_epoch_time"] - nn["mean_epoch_time"]),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def write_dashboard_plot(out_png: Path, nn: dict, b2d: dict) -> None:
    rows = b2d.get("history_rows", [])

    fig, ax = plt.subplots(2, 2, figsize=(12, 8))

    models = ["nnUNet", "2.5D"]
    dice_vals = [nn["best_dice"], b2d["best_dice"]]
    hd95_vals = [nn["best_hd95"], b2d["best_hd95"]]
    speed_vals = [nn["mean_epoch_time"], b2d["mean_epoch_time"]]

    ax[0, 0].bar(models, dice_vals, color=["#4e79a7", "#59a14f"])
    ax[0, 0].set_title("Best Dice Mean")
    ax[0, 0].set_ylim(0, max(1.0, float(np.nanmax(dice_vals) * 1.1)))
    ax[0, 0].grid(alpha=0.2, axis="y")

    ax[0, 1].bar(models, hd95_vals, color=["#f28e2b", "#e15759"])
    ax[0, 1].set_title("Best HD95 (lower better)")
    ax[0, 1].grid(alpha=0.2, axis="y")

    ax[1, 0].bar(models, speed_vals, color=["#9c755f", "#76b7b2"])
    ax[1, 0].set_title("Mean Epoch Time (s)")
    ax[1, 0].grid(alpha=0.2, axis="y")

    if rows:
        def fnum(v):
            try:
                return float(v)
            except Exception:
                return np.nan

        ep = [int(float(r.get("epoch", i + 1))) for i, r in enumerate(rows)]
        vd = [fnum(r.get("val_dice_mean")) for r in rows]
        vh = [fnum(r.get("val_hd95_mean")) for r in rows]
        ax[1, 1].plot(ep, vd, label="val dice", color="#2ca02c")
        ax[1, 1].set_ylabel("Dice")
        ax_h = ax[1, 1].twinx()
        ax_h.plot(ep, vh, label="val hd95", color="#d62728")
        ax_h.set_ylabel("HD95")
        ax[1, 1].set_title("2.5D Validation Trend")
        ax[1, 1].grid(alpha=0.2)
    else:
        ax[1, 1].text(0.5, 0.5, "No 2.5D history available", ha="center", va="center")
        ax[1, 1].set_title("2.5D Validation Trend")
        ax[1, 1].axis("off")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Compare 2D slice baseline with nnUNet 3D metrics")
    p.add_argument("--nnunet-csv", default=r"D:\brain-tumor-segmentation\logs\fold0_metrics.csv")
    p.add_argument("--baseline2d-summary", default=r"D:\brain-tumor-segmentation\logs\2d_practical\fold_0\summary.json")
    p.add_argument("--out", default=r"D:\brain-tumor-segmentation\docs\COMPARISON_2D_vs_nnUNet.md")
    p.add_argument("--out-json", default=r"D:\brain-tumor-segmentation\logs\2d_practical\fold_0\comparison_report.json")
    p.add_argument("--out-png", default=r"D:\brain-tumor-segmentation\logs\2d_practical\fold_0\comparison_dashboard.png")
    args = p.parse_args()

    nn = load_nnunet_summary(Path(args.nnunet_csv))
    b2d = load_2d_summary(Path(args.baseline2d_summary))
    write_dashboard_plot(Path(args.out_png), nn, b2d)
    write_json_report(Path(args.out_json), nn, b2d)
    write_markdown(Path(args.out), nn, b2d, Path(args.out_png))
    print("written:", args.out)
    print("written:", args.out_json)
    print("written:", args.out_png)


if __name__ == "__main__":
    main()
