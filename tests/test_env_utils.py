from pathlib import Path

from scripts.env_utils import build_nnunet_env


def test_build_nnunet_env_includes_required_keys():
    root = Path("D:/brain-tumor-segmentation")
    env = build_nnunet_env(root)
    assert "nnUNet_raw" in env
    assert "nnUNet_preprocessed" in env
    assert "nnUNet_results" in env
    assert env["nnUNet_results"].endswith("nnUNet_results")
