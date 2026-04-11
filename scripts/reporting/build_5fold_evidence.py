import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


def parse_log(path: Path) -> Dict[int, Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    current_epoch: Optional[int] = None

    def nums(fragment: str) -> List[float]:
        m = re.findall(r"np\.float32\(([0-9]*\.?[0-9]+)\)", fragment)
        if m:
            return [float(x) for x in m]
        return [float(x) for x in re.findall(r"(?<![0-9])[0-9]*\.?[0-9]+(?![0-9])", fragment)]

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = re.search(r"Epoch\s+(\d+)", line)
            if m:
                current_epoch = int(m.group(1))
            if current_epoch is None:
                continue

            if "Pseudo dice" in line:
                v = nums(line.split("Pseudo dice", 1)[-1])
                if len(v) >= 3:
                    rows.append({"epoch": current_epoch, "dice_0": v[0], "dice_1": v[1], "dice_2": v[2]})
            elif "Mean HD95" in line:
                v = nums(line.split("Mean HD95", 1)[-1])
                if v:
                    rows.append({"epoch": current_epoch, "hd95_mean": v[-1]})
            elif "Epoch time" in line:
                m2 = re.search(r"Epoch time:\s+([0-9]+\.?[0-9]*)\s+s", line)
                if m2:
                    rows.append({"epoch": current_epoch, "epoch_time": float(m2.group(1))})

    merged: Dict[int, Dict[str, float]] = {}
    for r in rows:
        ep = int(r["epoch"])
        merged.setdefault(ep, {"epoch": ep})
        merged[ep].update({k: v for k, v in r.items() if k != "epoch"})
    return merged


def fold_summary(fold_dir: Path) -> Dict:
    logs = sorted(fold_dir.glob("training_log_*.txt"), key=lambda p: p.stat().st_mtime)
    if not logs:
        return {"status": "missing", "fold_dir": str(fold_dir)}

    merged: Dict[int, Dict[str, float]] = {}
    for lg in logs:
        parsed = parse_log(lg)
        for ep, row in parsed.items():
            merged.setdefault(ep, {"epoch": ep})
            merged[ep].update({k: v for k, v in row.items() if k != "epoch"})

    if not merged:
        return {
            "status": "started_no_metrics",
            "fold_dir": str(fold_dir),
            "num_logs": len(logs),
            "latest_log": logs[-1].name,
        }

    rows = [merged[e] for e in sorted(merged.keys())]
    for r in rows:
        if all(k in r for k in ("dice_0", "dice_1", "dice_2")):
            r["dice_mean"] = (r["dice_0"] + r["dice_1"] + r["dice_2"]) / 3

    dice_rows = [r for r in rows if "dice_mean" in r]
    hd_rows = [r for r in rows if "hd95_mean" in r]
    last10 = rows[-10:]

    best_dice = max(dice_rows, key=lambda x: x["dice_mean"]) if dice_rows else None
    best_hd = min(hd_rows, key=lambda x: x["hd95_mean"]) if hd_rows else None

    tail_d = [r["dice_mean"] for r in last10 if "dice_mean" in r]
    tail_h = [r["hd95_mean"] for r in last10 if "hd95_mean" in r]
    tail_t = [r["epoch_time"] for r in last10 if "epoch_time" in r]

    return {
        "status": "has_metrics",
        "fold_dir": str(fold_dir),
        "num_logs": len(logs),
        "latest_log": logs[-1].name,
        "epochs": len(rows),
        "latest_epoch": int(rows[-1]["epoch"]),
        "best_dice": None if best_dice is None else float(best_dice["dice_mean"]),
        "best_dice_epoch": None if best_dice is None else int(best_dice["epoch"]),
        "best_hd95": None if best_hd is None else float(best_hd["hd95_mean"]),
        "best_hd95_epoch": None if best_hd is None else int(best_hd["epoch"]),
        "tail_dice_mean": None if not tail_d else float(np.mean(tail_d)),
        "tail_dice_std": None if not tail_d else float(np.std(tail_d)),
        "tail_hd95_mean": None if not tail_h else float(np.mean(tail_h)),
        "tail_hd95_std": None if not tail_h else float(np.std(tail_h)),
        "tail_epoch_time_mean": None if not tail_t else float(np.mean(tail_t)),
        "checkpoint_best": (fold_dir / "checkpoint_best.pth").exists(),
        "checkpoint_final": (fold_dir / "checkpoint_final.pth").exists(),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Build 5-fold evidence status report")
    p.add_argument("--results-dir", default=r"D:\brain-tumor-segmentation\nnUNet_results\Dataset001_BraTS\nnUNetTrainer__nnUNetPlans__3d_fullres")
    p.add_argument("--out-json", default=r"D:\brain-tumor-segmentation\logs\analysis\five_fold_evidence.json")
    p.add_argument("--out-md", default=r"D:\brain-tumor-segmentation\docs\EVIDENCE_5FOLD.md")
    args = p.parse_args()

    base = Path(args.results_dir)
    report = {"folds": {}}
    has_metrics = 0
    has_final_ckpt = 0
    for fold in range(5):
        fs = fold_summary(base / f"fold_{fold}")
        report["folds"][str(fold)] = fs
        if fs.get("status") == "has_metrics":
            has_metrics += 1
            if fs.get("checkpoint_final"):
                has_final_ckpt += 1

    report["coverage"] = {
        "folds_with_metrics": has_metrics,
        "folds_with_final_checkpoint": has_final_ckpt,
        "five_fold_evidence_complete": has_final_ckpt == 5,
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 5-Fold Evidence Chain",
        "",
        f"- Folds with metrics: **{has_metrics}/5**",
        f"- Folds with final checkpoint: **{has_final_ckpt}/5**",
        f"- Evidence complete: **{'YES' if has_final_ckpt == 5 else 'NO'}**",
        "",
        "| Fold | Status | Epochs | Best Dice | Best HD95 | Tail Dice Mean | Tail HD95 Mean | best ckpt | final ckpt |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fold in range(5):
        fs = report["folds"][str(fold)]
        if fs.get("status") != "has_metrics":
            lines.append(f"| {fold} | {fs.get('status')} | - | - | - | - | - | - | - |")
            continue
        lines.append(
            "| "
            + f"{fold} | {fs.get('status')} | {fs.get('epochs')} | "
            + f"{(fs.get('best_dice') if fs.get('best_dice') is not None else float('nan')):.4f} | "
            + f"{(fs.get('best_hd95') if fs.get('best_hd95') is not None else float('nan')):.4f} | "
            + f"{(fs.get('tail_dice_mean') if fs.get('tail_dice_mean') is not None else float('nan')):.4f} | "
            + f"{(fs.get('tail_hd95_mean') if fs.get('tail_hd95_mean') is not None else float('nan')):.4f} | "
            + f"{str(fs.get('checkpoint_best'))} | {str(fs.get('checkpoint_final'))} |"
        )

    lines += ["", f"JSON artifact: `{out_json}`"]

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("written:", out_json)
    print("written:", out_md)


if __name__ == "__main__":
    main()
