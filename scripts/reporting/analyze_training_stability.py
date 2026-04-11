import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def analyze_nnunet(csv_path: Path, out_json: Path):
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["hd95_mean", "epoch_time", "dice_0", "dice_1", "dice_2"]).copy()
    df["dice_mean"] = df[["dice_0", "dice_1", "dice_2"]].mean(axis=1)

    out = {
        "num_epochs": int(len(df)),
        "tail5": {},
        "tail8": {},
        "tail10": {},
        "tail12": {},
        "composite_best_windows": [],
    }

    for w in [5, 8, 10, 12]:
        if len(df) >= w:
            s = df.tail(w)
            out[f"tail{w}"] = {
                "dice_mean": float(s["dice_mean"].mean()),
                "dice_std": float(s["dice_mean"].std()),
                "hd95_mean": float(s["hd95_mean"].mean()),
                "hd95_std": float(s["hd95_mean"].std()),
                "epoch_time_mean": float(s["epoch_time"].mean()),
            }

    w = 8
    rows = []
    for i in range(w - 1, len(df)):
        s = df.iloc[i - w + 1 : i + 1]
        rows.append(
            {
                "epoch_end": int(s["epoch"].iloc[-1]),
                "dice_mean": float(s["dice_mean"].mean()),
                "dice_std": float(s["dice_mean"].std()),
                "hd95_mean": float(s["hd95_mean"].mean()),
                "hd95_std": float(s["hd95_mean"].std()),
                "time_mean": float(s["epoch_time"].mean()),
            }
        )
    win = pd.DataFrame(rows)
    for c in ["hd95_mean", "hd95_std", "time_mean", "dice_std"]:
        v = win[c]
        win[c + "_n"] = (v - v.min()) / (v.max() - v.min() + 1e-9)
    win["score"] = win["dice_mean"] - 0.18 * win["hd95_mean_n"] - 0.12 * win["hd95_std_n"] - 0.06 * win["time_mean_n"] - 0.04 * win["dice_std_n"]

    top = win.sort_values("score", ascending=False).head(5)
    out["composite_best_windows"] = top[["epoch_end", "score", "dice_mean", "dice_std", "hd95_mean", "hd95_std", "time_mean"]].to_dict(orient="records")

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("written:", out_json)


def main():
    p = argparse.ArgumentParser(description="Analyze training stability (plateau + HD95 volatility)")
    p.add_argument("--nnunet-csv", default=r"D:\brain-tumor-segmentation\logs\fold0_metrics.csv")
    p.add_argument("--out", default=r"D:\brain-tumor-segmentation\logs\analysis\nnunet_fold0_stability.json")
    args = p.parse_args()
    analyze_nnunet(Path(args.nnunet_csv), Path(args.out))


if __name__ == "__main__":
    main()
