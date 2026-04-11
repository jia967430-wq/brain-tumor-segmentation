import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(os.environ.get("BTS_REPO_ROOT", Path(__file__).resolve().parents[2]))
RAW = Path(os.environ.get("nnUNet_raw", r"D:\nnUNet_raw"))
PRE = Path(os.environ.get("nnUNet_preprocessed", r"D:\nnUNet_preprocessed"))
RES = ROOT / "nnUNet_results"
STATE_DIR = ROOT / "logs"
STATE_DIR.mkdir(parents=True, exist_ok=True)


def _resolve_log_path(v: str, default_name: str) -> Path:
    raw = (v or "").strip()
    if not raw:
        return STATE_DIR / default_name
    p = Path(raw)
    return p if p.is_absolute() else (STATE_DIR / p)


STATE_PATH = _resolve_log_path(os.environ.get("NNUNET_STATE_FILE", ""), "train_state.json")
LOCK_PATH = _resolve_log_path(os.environ.get("NNUNET_LOCK_FILE", ""), "train.lock")
RUNNER_STDERR = _resolve_log_path(os.environ.get("NNUNET_RUNNER_STDERR", ""), "runner_stderr.log")

DATASET_ID = os.environ.get("NNUNET_DATASET_ID", "001")
DATASET_NAME = os.environ.get("NNUNET_DATASET_NAME", "Dataset001_BraTS")
CONFIG = os.environ.get("NNUNET_CONFIG", "3d_fullres")
TRAINER = os.environ.get("NNUNET_TRAINER", "nnUNetTrainer")

STALL_TIMEOUT_SEC = 3 * 60 * 60
POLL_SEC = 30
MAX_ATTEMPTS_PER_FOLD = 50


def parse_target_folds():
    folds_env = os.environ.get("NNUNET_FOLDS", "").strip()
    if folds_env:
        out = []
        for token in folds_env.split(","):
            token = token.strip()
            if not token:
                continue
            val = int(token)
            if val not in out:
                out.append(val)
        if not out:
            raise RuntimeError("NNUNET_FOLDS is empty after parsing")
        return out

    start_fold = int(os.environ.get("NNUNET_START_FOLD", "0"))
    end_fold = int(os.environ.get("NNUNET_END_FOLD", "4"))
    if start_fold > end_fold:
        raise RuntimeError("NNUNET_START_FOLD cannot be larger than NNUNET_END_FOLD")
    return list(range(start_fold, end_fold + 1))


def ensure_env():
    env = os.environ.copy()
    env["nnUNet_raw"] = str(RAW)
    env["nnUNet_preprocessed"] = str(PRE)
    env["nnUNet_results"] = str(RES)
    env["nnUNet_n_proc_DA"] = env.get("nnUNet_n_proc_DA", "2")
    env["NNUNET_HD95_EVERY"] = env.get("NNUNET_HD95_EVERY", "1")
    env["NNUNET_HD95_VAL_BATCHES"] = env.get("NNUNET_HD95_VAL_BATCHES", "20")
    env["NNUNET_HD95_FULL_EVERY"] = env.get("NNUNET_HD95_FULL_EVERY", "10")
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS", "1")
    env["MKL_NUM_THREADS"] = env.get("MKL_NUM_THREADS", "1")
    return env


def nnunet_module_cmd(*args):
    return [sys.executable, "-m", "nnunetv2.run.run_training", *args]


def preflight_env_or_die(state):
    code = (
        "import torch, sys; "
        "ok=torch.cuda.is_available(); "
        "print(f'python={sys.executable}'); "
        "print(f'torch={torch.__version__} cuda={ok}'); "
        "sys.exit(0 if ok else 3)"
    )
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    out = (p.stdout or "") + (p.stderr or "")
    log_event(state, "Preflight: " + out.strip().replace("\n", " | "))
    if p.returncode != 0:
        raise RuntimeError("CUDA unavailable in current interpreter. Abort.")


def load_state():
    if STATE_PATH.exists():
        with open(STATE_PATH, "r", encoding="utf-8-sig") as f:
            return json.load(f)
    return {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "precheck_done": False,
        "split_locked": False,
        "current_fold": 0,
        "completed_folds": [],
        "attempts": {},
        "fold_finished_once": {},
        "active_pid": None,
        "active_log": None,
        "last_epoch_seen": None,
        "last_heartbeat_at": None,
        "events": [],
    }


def save_state(state):
    with open(STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def log_event(state, msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    state["events"].append(line)
    state["last_heartbeat_at"] = ts
    save_state(state)


def acquire_lock():
    if LOCK_PATH.exists():
        try:
            pid = int(LOCK_PATH.read_text(encoding="utf-8").strip())
        except Exception:
            pid = None

        stale = True
        if pid:
            try:
                out = subprocess.check_output(
                    [
                        "powershell",
                        "-Command",
                        f"$p=Get-CimInstance Win32_Process -Filter \"ProcessId={pid}\"; if ($p) {{$p.CommandLine}}",
                    ],
                    text=True,
                    encoding="utf-8",
                    errors="ignore",
                    timeout=5,
                ).strip()
                if out and "train_nnunet_full.py" in out:
                    stale = False
            except Exception:
                stale = True

        if not stale:
            raise RuntimeError(f"Lock exists: {LOCK_PATH}. Another runner may be active.")

        try:
            LOCK_PATH.unlink()
        except Exception:
            raise RuntimeError(f"Lock exists but cannot be cleaned: {LOCK_PATH}")

    LOCK_PATH.write_text(str(os.getpid()), encoding="utf-8")


def release_lock():
    if LOCK_PATH.exists():
        LOCK_PATH.unlink()


def dataset_ready():
    strict = os.environ.get("NNUNET_STRICT_DATASET_CHECK", "0").strip() in {"1", "true", "True"}

    images = len(list((RAW / DATASET_NAME / "imagesTr").glob("*.nii.gz")))
    labels = len(list((RAW / DATASET_NAME / "labelsTr").glob("*.nii.gz")))
    pkl = len(list((PRE / DATASET_NAME / "nnUNetPlans_3d_fullres").glob("*.pkl")))
    seg = len(list((PRE / DATASET_NAME / "nnUNetPlans_3d_fullres").glob("*_seg.b2nd")))

    if strict and DATASET_NAME == "Dataset001_BraTS":
        return images == 5004 and labels == 1251 and pkl == 1251 and seg == 1251

    return images > 0 and labels > 0 and pkl > 0 and seg > 0


def split_file_path():
    return PRE / DATASET_NAME / "splits_final.json"


def latest_training_log(fold):
    fold_dir = RES / DATASET_NAME / f"{TRAINER}__nnUNetPlans__{CONFIG}" / f"fold_{fold}"
    if not fold_dir.exists():
        return None
    logs = sorted(fold_dir.glob("training_log_*.txt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return logs[0] if logs else None


def read_text(path):
    if path is None or not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="ignore")


def read_text_from_offset(path: Path, offset: int):
    if path is None or not path.exists():
        return ""
    try:
        with open(path, "rb") as f:
            f.seek(max(0, int(offset)))
            blob = f.read()
        return blob.decode("utf-8", errors="ignore")
    except Exception:
        return ""


def parse_last_epoch(log_text):
    matches = re.findall(r"Epoch\s+(\d+)", log_text)
    if not matches:
        return None
    return int(matches[-1])


def has_ram_worker_crash(log_text):
    keys = [
        "ArrayMemoryError",
        "background workers are no longer alive",
        "Unable to allocate",
    ]
    return any(k in log_text for k in keys)


def do_precheck_once(env, state):
    if state.get("precheck_done"):
        return
    log_event(state, "Precheck: verifying plans and dataset artifacts")
    plans = PRE / DATASET_NAME / "nnUNetPlans.json"
    preproc_dir = PRE / DATASET_NAME / "nnUNetPlans_3d_fullres"
    if not plans.exists() or not preproc_dir.exists():
        raise RuntimeError("Missing nnUNet plans/preprocessed directory")
    sp = split_file_path()
    if sp.exists() and not state.get("split_locked", False):
        sp.unlink()
        log_event(state, "Removed stale splits_final.json once to enforce fresh 5-fold split")
    state["split_locked"] = True

    state["precheck_done"] = True
    save_state(state)


def launch_train_process(env, fold):
    cmd = nnunet_module_cmd(
        DATASET_ID,
        CONFIG,
        str(fold),
        "-tr",
        TRAINER,
        "--c",
    )
    return subprocess.Popen(cmd, env=env)


def monitor_process(proc, fold, state, stderr_offset=0):
    last_log_mtime = None
    last_epoch_seen = None
    last_progress_ts = time.time()

    while True:
        rc = proc.poll()
        log_path = latest_training_log(fold)
        state["active_log"] = str(log_path) if log_path else None
        save_state(state)

        if log_path and log_path.exists():
            mtime = log_path.stat().st_mtime
            if last_log_mtime is None or mtime > last_log_mtime:
                last_log_mtime = mtime
                last_progress_ts = time.time()

            txt = read_text(log_path)
            ep = parse_last_epoch(txt)
            if ep is not None and (last_epoch_seen is None or ep > last_epoch_seen):
                last_epoch_seen = ep
                state["last_epoch_seen"] = ep
                log_event(state, f"Fold {fold} advanced to epoch {ep}")
                last_progress_ts = time.time()
        stalled = (time.time() - last_progress_ts) > STALL_TIMEOUT_SEC
        if stalled:
            log_event(state, f"Fold {fold} appears stalled > {STALL_TIMEOUT_SEC}s, terminating process")
            try:
                proc.kill()
            except Exception:
                pass
            return False, "stall"

        if rc is not None:
            if rc == 0:
                return True, "done"
            log_text = read_text(log_path) if log_path else ""
            stderr_text = read_text_from_offset(RUNNER_STDERR, stderr_offset)
            merged = log_text + "\n" + stderr_text
            if has_ram_worker_crash(merged):
                return False, "ram_worker"
            return False, f"rc_{rc}"

        time.sleep(POLL_SEC)


def train_fold(env, fold, state):
    attempts = state["attempts"].get(str(fold), 0)
    finished_once = state.get("fold_finished_once", {}).get(str(fold), False)

    while attempts < MAX_ATTEMPTS_PER_FOLD:
        attempts += 1
        state["attempts"][str(fold)] = attempts
        state["current_fold"] = fold
        save_state(state)

        log_event(state, f"Start fold {fold}, attempt {attempts}, nnUNet_n_proc_DA={env.get('nnUNet_n_proc_DA')}")
        stderr_offset = RUNNER_STDERR.stat().st_size if RUNNER_STDERR.exists() else 0
        proc = launch_train_process(env, fold)
        state["active_pid"] = proc.pid
        save_state(state)

        ok, reason = monitor_process(proc, fold, state, stderr_offset=stderr_offset)
        state["active_pid"] = None
        save_state(state)

        if ok:
            log_event(state, f"Fold {fold} finished successfully")
            state.setdefault("fold_finished_once", {})[str(fold)] = True
            save_state(state)
            return True

        if reason == "ram_worker":
            cur = int(env.get("nnUNet_n_proc_DA", "2"))
            if cur > 1:
                env["nnUNet_n_proc_DA"] = str(cur - 1)
                log_event(state, f"RAM worker crash detected; reduce nnUNet_n_proc_DA to {env['nnUNet_n_proc_DA']}")
                continue

        if finished_once:
            log_event(state, f"Fold {fold} already finished once; treating failure ({reason}) as non-fatal")
            return True

        log_event(state, f"Fold {fold} failed due to {reason}; retrying")
        time.sleep(10)

    return False


def main():
    acquire_lock()
    try:
        target_folds = parse_target_folds()
        env = ensure_env()
        state = load_state()
        state["target_folds"] = target_folds
        if state.get("current_fold") not in target_folds:
            state["current_fold"] = target_folds[0]
        state["completed_folds"] = [f for f in state.get("completed_folds", []) if f in target_folds]
        save_state(state)
        log_event(
            state,
            f"Runner config: dataset={DATASET_ID} config={CONFIG} trainer={TRAINER} nnUNet_n_proc_DA={env.get('nnUNet_n_proc_DA')} folds={target_folds}",
        )
        preflight_env_or_die(state)

        if not dataset_ready():
            raise RuntimeError("Dataset/preprocessed files are incomplete")

        do_precheck_once(env, state)

        for fold in target_folds:
            if fold in state.get("completed_folds", []):
                continue
            if os.environ.get("NNUNET_RUNNER_PAUSED", "0").strip() in {"1", "true", "True"}:
                log_event(state, "Runner paused by NNUNET_RUNNER_PAUSED=1")
                break
            ok = train_fold(env, fold, state)
            if not ok:
                log_event(state, f"Abort: fold {fold} exceeded retry budget")
                return 2
            state["completed_folds"].append(fold)
            save_state(state)

        log_event(state, "All folds completed")
        return 0
    finally:
        release_lock()


if __name__ == "__main__":
    raise SystemExit(main())
