import os
from pathlib import Path
from typing import Dict


def get_repo_root() -> Path:
    return Path(os.environ.get("BTS_REPO_ROOT", Path(__file__).resolve().parents[1]))


def build_nnunet_env(root: Path) -> Dict[str, str]:
    env = os.environ.copy()
    env.setdefault("nnUNet_raw", r"D:\nnUNet_raw")
    env.setdefault("nnUNet_preprocessed", r"D:\nnUNet_preprocessed")
    env.setdefault("nnUNet_results", str(root / "nnUNet_results"))
    return env
