import tempfile
from pathlib import Path

from scripts.export_training_metrics import parse_log


def test_parse_log_extracts_hd95_and_dice():
    td = Path(tempfile.mkdtemp())
    log = td / "training_log_test.txt"
    log.write_text(
        "\n".join(
            [
                "2026: Epoch 12",
                "train_loss -0.7000",
                "val_loss -0.7100",
                "Pseudo dice [np.float32(0.80), np.float32(0.81), np.float32(0.82)]",
                "Mean HD95 5.4321",
                "HD95 per class [np.float32(4.0), np.float32(5.0), np.float32(7.0)]",
                "Epoch time: 612.34 s",
            ]
        ),
        encoding="utf-8",
    )
    out = parse_log(log)
    r = out[12]
    assert abs(r["dice_0"] - 0.80) < 1e-6
    assert abs(r["hd95_mean"] - 5.4321) < 1e-6
    assert abs(r["epoch_time"] - 612.34) < 1e-6
