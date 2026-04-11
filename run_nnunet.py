import argparse
import os
import subprocess
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parent))

from scripts.common.env_utils import build_nnunet_env, get_repo_root


def _run(cmd, env):
    print("\n" + "=" * 80)
    print("Running:", " ".join(cmd))
    print("=" * 80)
    r = subprocess.run(cmd, env=env)
    if r.returncode != 0:
        raise SystemExit(r.returncode)


def main():
    p = argparse.ArgumentParser(description="Unified nnUNet pipeline utility")
    p.add_argument("--dataset-id", default="001")
    p.add_argument("--dataset-name", default="Dataset001_BraTS")
    p.add_argument("--config", default="3d_fullres")
    p.add_argument("--fold", default="0")
    p.add_argument("--trainer", default="nnUNetTrainer")

    p.add_argument("--extract-fingerprint", action="store_true")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--preprocess", action="store_true")
    p.add_argument("--train", action="store_true")
    p.add_argument("--continue-train", action="store_true")
    p.add_argument("--predict", action="store_true")
    p.add_argument("--input", type=str, default=None)
    p.add_argument("--output", type=str, default=None)
    p.add_argument("--folds", default="0")
    p.add_argument("--checkpoint", default="checkpoint_best.pth")
    p.add_argument("--np", type=int, default=2, help="preprocess workers")
    args = p.parse_args()

    root = get_repo_root()
    env = build_nnunet_env(root)

    if args.extract_fingerprint:
        _run(["nnUNetv2_extract_fingerprint", "-d", args.dataset_id], env)

    if args.plan:
        _run(["nnUNetv2_plan_experiment", "-d", args.dataset_id], env)

    if args.preprocess:
        _run(["nnUNetv2_preprocess", "-d", args.dataset_id, "-c", args.config, "-np", str(args.np)], env)

    if args.train:
        cmd = ["nnUNetv2_train", args.dataset_id, args.config, str(args.fold), "-tr", args.trainer]
        if args.continue_train:
            cmd.append("--c")
        _run(cmd, env)

    if args.predict:
        if not args.input or not args.output:
            raise SystemExit("--predict requires --input and --output")
        _run(
            [
                "nnUNetv2_predict",
                "-i",
                args.input,
                "-o",
                args.output,
                "-d",
                args.dataset_id,
                "-c",
                args.config,
                "-f",
                *[x.strip() for x in args.folds.split(",") if x.strip()],
                "-chk",
                args.checkpoint,
            ],
            env,
        )

    if not any([
        args.extract_fingerprint,
        args.plan,
        args.preprocess,
        args.train,
        args.predict,
    ]):
        p.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
