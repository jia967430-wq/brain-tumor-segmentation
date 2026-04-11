import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from scripts.common.env_utils import get_repo_root


ROOT = get_repo_root()
DATASET_NAME = os.environ.get("NNUNET_DATASET_NAME", "Dataset001_BraTS")
CONFIG = os.environ.get("NNUNET_CONFIG", "3d_fullres")
TRAINER = os.environ.get("NNUNET_TRAINER", "nnUNetTrainer")
RES = ROOT / "nnUNet_results" / DATASET_NAME / f"{TRAINER}__nnUNetPlans__{CONFIG}"
STATE = ROOT / "logs" / "train_state.json"
STALE_WARN_SEC = 20 * 60
STALE_HARD_SEC = 35 * 60


def gpu_status():
    cmd = [
        "nvidia-smi",
        "--query-gpu=utilization.gpu,memory.used,memory.total",
        "--format=csv,noheader",
    ]
    try:
        out = subprocess.check_output(cmd, text=True, encoding="utf-8", errors="ignore").strip()
        return out
    except Exception:
        return "N/A"


def disk_status():
    try:
        out = subprocess.check_output(["wmic", "logicaldisk", "get", "size,freespace,caption"], text=True, encoding="utf-8", errors="ignore")
        return out.strip()
    except Exception:
        return "N/A"


def latest_log_for_fold(fold):
    d = RES / f"fold_{fold}"
    if not d.exists():
        return None
    logs = sorted(d.glob("training_log_*.txt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return logs[0] if logs else None


def parse_progress(log_path):
    if log_path is None or not log_path.exists():
        return {"epoch": None, "dice": None, "hd95": None, "line": "no log", "mtime": None}

    def _parse_float_list(fragment):
        vals = re.findall(r"np\.float32\(([0-9]*\.?[0-9]+)\)", fragment)
        if vals:
            return [float(x) for x in vals]
        vals = re.findall(r"(?<![0-9])[0-9]*\.?[0-9]+(?![0-9])", fragment)
        return [float(x) for x in vals]

    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    epoch = None
    dice = None
    hd95 = None
    best_line = "no metrics yet"

    tail = lines[-1000:]
    for ln in tail:
        m = re.search(r"Epoch\s+(\d+)", ln)
        if m:
            epoch = int(m.group(1))
            best_line = ln.strip()

        if "Pseudo dice" in ln:
            payload = ln.split("Pseudo dice", 1)[-1]
            parsed = _parse_float_list(payload)
            if parsed:
                dice = parsed[:3]
                best_line = ln.strip()

        if "Mean HD95" in ln:
            payload = ln.split("Mean HD95", 1)[-1]
            parsed = _parse_float_list(payload)
            if parsed:
                hd95 = parsed[-1]
                best_line = ln.strip()

        if "HD95 per class" in ln:
            best_line = ln.strip()

    mtime = log_path.stat().st_mtime
    return {"epoch": epoch, "dice": dice, "hd95": hd95, "line": best_line, "mtime": mtime}


def python_processes():
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-Command",
                "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress",
            ],
            text=True,
            encoding="utf-8",
            errors="ignore",
        ).strip()
        if not out:
            return []
        data = json.loads(out)
        if isinstance(data, dict):
            return [data]
        return data
    except Exception:
        return []


def is_pid_alive(pid):
    if not pid:
        return False
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-Command",
                f"if (Get-Process -Id {int(pid)} -ErrorAction SilentlyContinue) {{ '1' }} else {{ '0' }}",
            ],
            text=True,
            encoding="utf-8",
            errors="ignore",
        ).strip()
        return out == "1"
    except Exception:
        return False


def main():
    print("=== nnUNet Monitor ===")
    st = {}
    if STATE.exists():
        st = json.loads(STATE.read_text(encoding="utf-8-sig"))
        print("Current fold:", st.get("current_fold"))
        print("Completed folds:", st.get("completed_folds"))
        print("Last heartbeat:", st.get("last_heartbeat_at"))
        print("Active pid:", st.get("active_pid"))
    else:
        print("State file not found")

    active_fold = st.get("current_fold")
    active_pid = st.get("active_pid")
    active_alive = is_pid_alive(active_pid)

    now = time.time()
    for fold in range(5):
        log = latest_log_for_fold(fold)
        p = parse_progress(log)
        stale = None
        if p.get("mtime"):
            stale = int(now - p["mtime"])
        status = "OK"
        if stale is not None and stale > STALE_WARN_SEC:
            status = "WARN"
        if stale is not None and stale > STALE_HARD_SEC:
            status = "STALLED"
        if fold == active_fold and active_alive and status == "STALLED":
            status = "RUNNING(no-new-log)"
        print(
            f"fold {fold}: status={status} epoch={p.get('epoch')} dice={p.get('dice')} "
            f"hd95={p.get('hd95')} stale_s={stale} log={log.name if log else 'none'}"
        )
        if p.get("line"):
            print(f"  {p['line']}")

    procs = python_processes()
    print(f"\nPython processes: {len(procs)}")
    for p in procs[:6]:
        pid = p.get("ProcessId")
        cmd = (p.get("CommandLine") or "")[:180]
        print(f"  pid={pid} cmd={cmd}")

    print("\nGPU:", gpu_status())
    print("\nDisk:\n" + disk_status())

    if STATE.exists():
        now = datetime.now()
        stamp = now.strftime("%Y-%m-%d %H:%M:%S")
        log_path = ROOT / "logs" / "monitor_latest.txt"
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(f"[{stamp}] monitor snapshot\n")
            f.write(f"fold={active_fold} active_pid={active_pid} alive={active_alive}\n")
            for fold in range(5):
                log = latest_log_for_fold(fold)
                p = parse_progress(log)
                stale = None
                if p.get("mtime"):
                    stale = int(time.time() - p["mtime"])
                f.write(
                    f"fold={fold} epoch={p.get('epoch')} dice={p.get('dice')} hd95={p.get('hd95')} stale_s={stale} log={(log.name if log else 'none')}\n"
                )


if __name__ == "__main__":
    main()
