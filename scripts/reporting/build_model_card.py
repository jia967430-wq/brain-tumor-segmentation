import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description="Build model card from advisor report and summaries")
    p.add_argument("--advisor-json", default=r"logs/analysis/advisor_report.json")
    p.add_argument("--out", default=r"docs/MODEL_CARD.md")
    args = p.parse_args()

    advisor_path = Path(args.advisor_json)
    if not advisor_path.is_absolute():
        advisor_path = Path.cwd() / advisor_path
    report = json.loads(advisor_path.read_text(encoding="utf-8"))

    nn = report.get("nnunet", {})
    p25 = report.get("practical_25d", {})
    rec = report.get("recommended_model_for_advisor", "unknown")

    text = f"""# Model Card

## Recommended Model

- **Selection**: {rec}
- **Policy**: tail-window stability first (Dice mean/std + HD95 mean/std + runtime)

## nnUNet 3D (fold0)

- Tail Dice Mean: {nn.get('tail_dice_mean')}
- Tail HD95 Mean: {nn.get('tail_hd95_mean')}
- Tail HD95 Std: {nn.get('tail_hd95_std')}
- Mean Epoch Time (s): {nn.get('mean_epoch_time')}

## 2.5D Practical (fold0)

- Tail Dice Mean: {p25.get('tail_dice_mean')}
- Tail HD95 Mean: {p25.get('tail_hd95_mean')}
- Tail HD95 Std: {p25.get('tail_hd95_std')}
- Mean Epoch Time (s): {p25.get('mean_epoch_time')}

## Risks

1. Cross-fold evidence incomplete.
2. HD95 instability still non-zero for both tracks.
3. Windows multiprocessing can affect reproducibility.
"""

    out = Path(args.out)
    if not out.is_absolute():
        out = Path.cwd() / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print("written:", out)


if __name__ == "__main__":
    main()
