import argparse
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(os.environ.get("BTS_REPO_ROOT", Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description="Run nnUNet HD95/efficiency ablation")
    parser.add_argument("--trainer", default="nnUNetTrainerDiceCE5e4")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--dataset", default="001")
    parser.add_argument("--config", default="3d_fullres")
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--n-proc-da", type=int, default=2)
    parser.add_argument("--hd95-every", type=int, default=1)
    parser.add_argument("--hd95-val-batches", type=int, default=20)
    parser.add_argument("--hd95-full-every", type=int, default=10)
    parser.add_argument("--num-tries", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    env = os.environ.copy()
    env["nnUNet_raw"] = env.get("nnUNet_raw", r"D:\nnUNet_raw")
    env["nnUNet_preprocessed"] = env.get("nnUNet_preprocessed", r"D:\nnUNet_preprocessed")
    env["nnUNet_results"] = str(ROOT / "nnUNet_results")
    env["nnUNet_n_proc_DA"] = str(args.n_proc_da)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NNUNET_NUM_EPOCHS"] = str(args.epochs)
    env["NNUNET_HD95_EVERY"] = str(args.hd95_every)
    env["NNUNET_HD95_VAL_BATCHES"] = str(args.hd95_val_batches)
    env["NNUNET_HD95_FULL_EVERY"] = str(args.hd95_full_every)

    base_cmd = [
        sys.executable,
        "-m",
        "nnunetv2.run.run_training",
        args.dataset,
        args.config,
        str(args.fold),
        "-tr",
        args.trainer,
    ]
    if args.resume:
        base_cmd.append("--c")

    print(
        "Env:",
        {
            "nnUNet_n_proc_DA": env["nnUNet_n_proc_DA"],
            "NNUNET_NUM_EPOCHS": env["NNUNET_NUM_EPOCHS"],
            "NNUNET_HD95_EVERY": env["NNUNET_HD95_EVERY"],
            "NNUNET_HD95_VAL_BATCHES": env["NNUNET_HD95_VAL_BATCHES"],
            "NNUNET_HD95_FULL_EVERY": env["NNUNET_HD95_FULL_EVERY"],
        },
    )

    n_proc_da = int(env["nnUNet_n_proc_DA"])
    tries_left = max(1, args.num_tries)
    while tries_left > 0:
        tries_left -= 1
        cmd = list(base_cmd)
        env["nnUNet_n_proc_DA"] = str(n_proc_da)
        print("\nRunning:", " ".join(cmd), f"(nnUNet_n_proc_DA={n_proc_da}, tries_left={tries_left})")
        p = subprocess.run(cmd, env=env)
        if p.returncode == 0:
            return
        if n_proc_da > 1:
            n_proc_da -= 1
            continue
        raise subprocess.CalledProcessError(p.returncode, cmd)


if __name__ == "__main__":
    main()
