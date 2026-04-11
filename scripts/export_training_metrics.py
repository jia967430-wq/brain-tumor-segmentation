import csv
import os
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from scripts.common.env_utils import get_repo_root


ROOT = get_repo_root()
DATASET_NAME = os.environ.get("NNUNET_DATASET_NAME", "Dataset001_BraTS")
CONFIG = os.environ.get("NNUNET_CONFIG", "3d_fullres")
TRAINER = os.environ.get("NNUNET_TRAINER", "nnUNetTrainer")
FOLD = int(os.environ.get("NNUNET_FOLD", "0"))

FOLD_DIR = ROOT / "nnUNet_results" / DATASET_NAME / f"{TRAINER}__nnUNetPlans__{CONFIG}" / f"fold_{FOLD}"
OUT_DIR = ROOT / "logs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def all_logs():
    logs = sorted(FOLD_DIR.glob("training_log_*.txt"), key=lambda p: p.stat().st_mtime)
    if not logs:
        raise FileNotFoundError("No training logs found")
    return logs


def parse_log(path):
    rows = []
    current_epoch = None

    def _extract_numbers(fragment):
        vals = [float(x) for x in re.findall(r"np\.float32\(([0-9]*\.?[0-9]+)\)", fragment)]
        if vals:
            return vals
        vals = [float(x) for x in re.findall(r"(?<![0-9])[0-9]*\.?[0-9]+(?![0-9])", fragment)]
        return vals

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = re.search(r"Epoch\s+(\d+)", line)
            if m:
                current_epoch = int(m.group(1))
                continue
            if current_epoch is None:
                continue

            if "train_loss" in line:
                m2 = re.search(r"train_loss\s+(-?[0-9]+\.[0-9]+)", line)
                if not m2:
                    continue
                v = float(m2.group(1))
                rows.append({"epoch": current_epoch, "train_loss": v})
            elif "val_loss" in line:
                m2 = re.search(r"val_loss\s+(-?[0-9]+\.[0-9]+)", line)
                if not m2:
                    continue
                v = float(m2.group(1))
                rows.append({"epoch": current_epoch, "val_loss": v})
            elif "Pseudo dice" in line:
                nums = _extract_numbers(line.split("Pseudo dice", 1)[-1])
                if len(nums) >= 3:
                    rows.append({"epoch": current_epoch, "dice_0": nums[0], "dice_1": nums[1], "dice_2": nums[2]})
            elif "Mean HD95" in line:
                nums = _extract_numbers(line.split("Mean HD95", 1)[-1])
                if nums:
                    rows.append({"epoch": current_epoch, "hd95_mean": nums[-1]})
            elif "HD95 per class" in line:
                nums = _extract_numbers(line.split("HD95 per class", 1)[-1])
                if len(nums) >= 3:
                    rows.append({"epoch": current_epoch, "hd95_0": nums[0], "hd95_1": nums[1], "hd95_2": nums[2]})
            elif "Epoch time" in line:
                m2 = re.search(r"Epoch time:\s+([0-9]+\.[0-9]+)\s+s", line)
                if not m2:
                    continue
                v = float(m2.group(1))
                rows.append({"epoch": current_epoch, "epoch_time": v})

    merged = {}
    for r in rows:
        e = r["epoch"]
        merged.setdefault(e, {"epoch": e})
        merged[e].update({k: v for k, v in r.items() if k != "epoch"})
    return merged


def merge_logs(logs):
    merged = {}
    for path in logs:
        by_epoch = parse_log(path)
        for epoch, metrics in by_epoch.items():
            merged.setdefault(epoch, {"epoch": epoch})
            merged[epoch].update({k: v for k, v in metrics.items() if k != "epoch"})
    return [merged[e] for e in sorted(merged.keys())]


def export_csv(rows, out_csv):
    cols = [
        "epoch",
        "train_loss",
        "val_loss",
        "dice_0",
        "dice_1",
        "dice_2",
        "hd95_mean",
        "hd95_0",
        "hd95_1",
        "hd95_2",
        "epoch_time",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def export_plot(rows, out_png):
    if not rows:
        raise RuntimeError("No rows to plot")

    epochs = [r["epoch"] for r in rows if "epoch_time" in r]
    times = [r.get("epoch_time") for r in rows if "epoch_time" in r]
    d_epochs = [r["epoch"] for r in rows if "dice_0" in r]
    d_mean = [
        (r["dice_0"] + r["dice_1"] + r["dice_2"]) / 3
        for r in rows
        if "dice_0" in r
    ]
    h_epochs = [r["epoch"] for r in rows if "hd95_mean" in r]
    h_mean = [r.get("hd95_mean") for r in rows if "hd95_mean" in r]
    train_losses = [r.get("train_loss") for r in rows if "train_loss" in r]
    train_epochs = [r["epoch"] for r in rows if "train_loss" in r]
    val_losses = [r.get("val_loss") for r in rows if "val_loss" in r]
    val_epochs = [r["epoch"] for r in rows if "val_loss" in r]

    fig, ax = plt.subplots(1, 4, figsize=(20, 4))
    ax[0].plot(epochs, times, marker="o")
    ax[0].set_title("Epoch Time (s)")
    ax[0].set_xlabel("Epoch")
    ax[0].set_ylabel("Seconds")
    ax[0].grid(True, alpha=0.3)

    ax[1].plot(d_epochs, d_mean, marker="o")
    ax[1].set_title("Mean Pseudo Dice")
    ax[1].set_xlabel("Epoch")
    ax[1].set_ylabel("Dice")
    ax[1].grid(True, alpha=0.3)

    ax[2].plot(h_epochs, h_mean, marker="o")
    ax[2].set_title("Mean HD95")
    ax[2].set_xlabel("Epoch")
    ax[2].set_ylabel("Distance")
    ax[2].grid(True, alpha=0.3)

    if train_epochs:
        ax[3].plot(train_epochs, train_losses, marker="o", label="train")
    if val_epochs:
        ax[3].plot(val_epochs, val_losses, marker="o", label="val")
    ax[3].set_title("Loss")
    ax[3].set_xlabel("Epoch")
    ax[3].set_ylabel("Loss")
    ax[3].grid(True, alpha=0.3)
    if train_epochs or val_epochs:
        ax[3].legend()

    fig.tight_layout()
    fig.savefig(out_png, dpi=140)


def main():
    logs = all_logs()
    rows = merge_logs(logs)
    if not rows:
        raise RuntimeError("Parsed zero metrics rows from training logs")

    suffix = "" if TRAINER == "nnUNetTrainer" and FOLD == 0 else f"_{TRAINER}_fold{FOLD}"
    csv_path = OUT_DIR / f"fold0_metrics{suffix}.csv"
    png_path = OUT_DIR / f"fold0_metrics{suffix}.png"
    export_csv(rows, csv_path)
    export_plot(rows, png_path)

    last = rows[-1]
    train_loss = last.get("train_loss")
    val_loss = last.get("val_loss")
    dice_mean = None
    if all(k in last for k in ("dice_0", "dice_1", "dice_2")):
        dice_mean = (last["dice_0"] + last["dice_1"] + last["dice_2"]) / 3
    hd95_mean = last.get("hd95_mean")

    print(f"logs parsed: {len(logs)}")
    print(f"latest log: {logs[-1]}")
    print(f"epochs exported: {len(rows)}")
    print(
        f"latest epoch: {last.get('epoch')} | train_loss={train_loss} val_loss={val_loss} "
        f"dice_mean={dice_mean} hd95_mean={hd95_mean}"
    )
    print(f"csv: {csv_path}")
    print(f"plot: {png_path}")


if __name__ == "__main__":
    main()
