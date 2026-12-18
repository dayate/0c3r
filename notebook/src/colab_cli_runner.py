import importlib.util
import os
import shutil
import subprocess
import sys
import time

DEFAULT_REPO_URL = "https://github.com/dayate/0c3r.git"
DEFAULT_REPO_DIR = "/content/Suba"
DEFAULT_SECRETS_PATH = "/content/.suba_secrets.env"
DEFAULT_RCLONE_CONF = "/tmp/.suba_rclone.conf"
DEFAULT_MOUNT_POINT = "/content/drive/MyDrive/duanju"


def _strip_quotes(val):
    v = str(val or "").strip()
    if len(v) >= 2 and ((v[0] == v[-1] == '"') or (v[0] == v[-1] == "'")):
        return v[1:-1]
    return v


def load_and_delete_secrets_file(path=DEFAULT_SECRETS_PATH, environ=None):
    """Load KEY=VALUE secrets into environment, disable Colab userdata, and delete the file."""
    env = os.environ if environ is None else environ
    env["SUBA_DISABLE_COLAB_USERDATA"] = "1"
    loaded_keys = []
    if not path or not os.path.isfile(path):
        return loaded_keys
    try:
        with open(path, encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                key = k.strip()
                val = _strip_quotes(v)
                if key and val:
                    env[key] = val
                    loaded_keys.append(key)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    return loaded_keys


def _has_cuda_ep():
    try:
        import onnxruntime as ort
        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


def ensure_runtime_deps(repo_dir=DEFAULT_REPO_DIR, repo_url=DEFAULT_REPO_URL, branch="main"):
    """Sync GitHub repo and install Suba GPU dependencies only if missing."""
    if os.path.isdir(os.path.join(repo_dir, ".git")):
        subprocess.run(["git", "-C", repo_dir, "fetch", "--depth", "1", "origin", branch], check=True)
        subprocess.run(["git", "-C", repo_dir, "reset", "--hard", "FETCH_HEAD"], check=True)
    else:
        subprocess.run(["git", "clone", "--depth", "1", "--branch", branch, repo_url, repo_dir], check=True)

    rev = subprocess.check_output(["git", "-C", repo_dir, "rev-parse", "--short", "HEAD"], text=True).strip()
    os.environ["SUBA_REPO_DIR"] = repo_dir
    src_dir = os.path.join(repo_dir, "notebook", "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    print(f"[cli-setup] repo siap di {repo_dir} ({branch}@{rev})", flush=True)

    need_pkgs = []
    for mod in ("rapidocr", "yaml", "PIL", "numpy", "tqdm"):
        if importlib.util.find_spec(mod) is None:
            need_pkgs.append(mod)
    need_ort = not _has_cuda_ep()

    if need_pkgs or need_ort:
        print("[cli-setup] menginstall dependensi GPU Suba...", flush=True)
        subprocess.run(
            [
                sys.executable, "-m", "pip", "install", "-q",
                "rapidocr", "nvidia-cudnn-cu13", "nvidia-cublas-cu12",
                "pyyaml", "Pillow", "numpy", "tqdm",
            ],
            check=True,
        )
        subprocess.run(
            [
                sys.executable, "-m", "pip", "install", "-q",
                "--force-reinstall", "--no-deps", "onnxruntime-gpu>=1.27",
            ],
            check=True,
        )
        if not _has_cuda_ep():
            raise RuntimeError("CUDAExecutionProvider tidak terdaftar setelah install onnxruntime-gpu")

    if not os.path.isdir("/usr/share/fonts/truetype/noto"):
        subprocess.run(
            "apt-get -qq update && apt-get -qq install -y fonts-noto-core fonts-dejavu-core",
            shell=True,
            check=False,
        )
    return rev


def _is_mounted(mount_point):
    target = os.path.abspath(mount_point)
    if os.path.ismount(target):
        return True
    try:
        with open("/proc/mounts", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and os.path.abspath(parts[1]) == target:
                    return True
    except OSError:
        pass
    return False


def mount_drive_rclone(
    remote="gdrive",
    drive_subpath="duanju",
    mount_point=DEFAULT_MOUNT_POINT,
    conf_path=DEFAULT_RCLONE_CONF,
    wait_s=20.0,
):
    """Mount a specific Google Drive folder via rclone FUSE without browser prompts."""
    if _is_mounted(mount_point):
        print(f"[drive-rclone] sudah ter-mount di {mount_point}", flush=True)
        return True

    if not os.path.isfile(conf_path):
        raise FileNotFoundError(f"Config rclone tidak ditemukan di {conf_path}")
    try:
        os.chmod(conf_path, 0o600)
    except OSError:
        pass

    if not shutil.which("rclone"):
        print("[drive-rclone] menginstall rclone di VM...", flush=True)
        r = subprocess.run("apt-get -qq update && apt-get -qq install -y rclone fuse3", shell=True)
        if r.returncode != 0 or not shutil.which("rclone"):
            subprocess.run("curl -fsSL https://rclone.org/install.sh | bash", shell=True, check=True)
    if not os.path.exists("/dev/fuse"):
        subprocess.run("apt-get -qq update && apt-get -qq install -y fuse3 || apt-get -qq install -y fuse", shell=True, check=False)
    if not os.path.exists("/dev/fuse"):
        raise RuntimeError("/dev/fuse tidak tersedia di VM Colab — gunakan --drive-mode drivemount")

    os.makedirs(mount_point, exist_ok=True)
    sub = str(drive_subpath or "").strip("/")
    remote_spec = f"{remote}:{sub}" if sub else f"{remote}:"
    log_path = "/tmp/suba_rclone.log"
    cmd = [
        "rclone", "mount",
        "--config", conf_path,
        remote_spec,
        mount_point,
        "--vfs-cache-mode", "writes",
        "--dir-cache-time", "30s",
        "--vfs-cache-max-age", "10m",
        "--allow-non-empty",
        "--daemon",
        "--log-file", log_path,
        "--log-level", "NOTICE",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"rclone mount gagal ({res.returncode}): {res.stderr or res.stdout}")

    deadline = time.monotonic() + float(wait_s or 20.0)
    while time.monotonic() < deadline:
        if _is_mounted(mount_point):
            try:
                os.listdir(mount_point)
                print(f"[drive-rclone] mount aktif: {remote_spec} -> {mount_point}", flush=True)
                return True
            except OSError:
                pass
        time.sleep(0.5)
    tail = ""
    if os.path.isfile(log_path):
        try:
            tail = open(log_path, encoding="utf-8", errors="replace").read()[-500:]
        except OSError:
            pass
    raise RuntimeError(f"rclone mount timeout menunggu {mount_point}. Log: {tail}")


def unmount_drive_rclone(mount_point=DEFAULT_MOUNT_POINT, conf_path=DEFAULT_RCLONE_CONF):
    """Flush VFS writes, unmount rclone, and delete temporary rclone config."""
    try:
        subprocess.run(["sync"], check=False)
        if _is_mounted(mount_point):
            r = subprocess.run(["fusermount", "-u", mount_point], capture_output=True, text=True)
            if r.returncode != 0:
                subprocess.run(["umount", mount_point], capture_output=True, text=True)
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and _is_mounted(mount_point):
                time.sleep(0.3)
    finally:
        if conf_path and os.path.exists(conf_path):
            try:
                os.remove(conf_path)
            except OSError:
                pass


def _fmt_eta(sec):
    s = max(0, int(round(float(sec or 0.0))))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def make_cli_progress_printer(interval_s=3.0):
    """Create clean single-line status/progress callbacks without raw \\r spam."""
    last_emit = {"t": 0.0, "desc": "", "n": -1}

    def _status_cb(info):
        stg = info.get("stage") or ""
        if stg == "done":
            print("[cli] Batch selesai.", flush=True)
            return
        print(
            f"[cli] [{info.get('series_idx', 0)}/{info.get('series_total', 0)}] "
            f"{info.get('series', '')} | stage={stg}",
            flush=True,
        )

    def _progress_cb(ev):
        now = time.monotonic()
        desc = str(ev.get("desc") or "")
        cur = int(ev.get("n") or 0)
        tot = int(ev.get("total") or 0)
        done = bool(ev.get("done"))
        if done and cur == 0 and tot == 0:
            return
        if not done:
            if cur == last_emit["n"] and desc == last_emit["desc"]:
                return
            if desc == last_emit["desc"] and (now - last_emit["t"]) < float(interval_s or 0.0):
                return
        last_emit["t"] = now
        last_emit["desc"] = desc
        last_emit["n"] = cur
        pct = int(round(100.0 * cur / tot)) if tot > 0 else 0
        post = str(ev.get("postfix") or "").strip()
        rate = float(ev.get("rate") or 0.0)
        spd = f"{(1.0 / rate):.1f}s/ep" if 0.0 < rate < 1.0 else (f"{rate:.1f} ep/s" if rate >= 1.0 else "")
        eta = f"ETA {_fmt_eta(ev.get('eta'))}" if (tot > cur and rate > 0.0) else ""
        parts = [f"[cli] {desc} {cur}/{tot} ({pct}%)"]
        if post:
            parts.append(post)
        if spd:
            parts.append(spd)
        if eta:
            parts.append(eta)
        print(" | ".join(parts), flush=True)

    return _progress_cb, _status_cb


def run_remote_batch(cfg):
    """Execute Suba Batch Mode inside the remote Colab VM."""
    secrets_path = cfg.get("secrets_path", DEFAULT_SECRETS_PATH)
    loaded = load_and_delete_secrets_file(secrets_path)
    if loaded:
        print(f"[cli-secrets] dimuat {len(loaded)} key dari file sementara (file dihapus)", flush=True)

    repo_dir = cfg.get("repo_dir", DEFAULT_REPO_DIR)
    src_dir = os.path.join(repo_dir, "notebook", "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    import nb_runtime

    ns = {"__name__": "__main__"}
    for key in ("BLUR_MODE", "TRANSLATE_PROVIDER", "OUTPUT_720P", "MAX_EPISODES", "DUANJU_ROOT", "EPISODES_DIR", "BASE_OUT_DIR"):
        if key in cfg and cfg[key] is not None:
            ns[key] = cfg[key]
    ns["AUTO_SYNC_SERIES"] = True

    nb_runtime.run_config(ns, profile="colab", repo_dir=repo_dir, src_dir=src_dir, shared_dir=os.path.join(src_dir, "shared"))
    nb_runtime._exec_shared_once(ns, "batch_runner.py", shared_dir=os.path.join(src_dir, "shared"))

    progress_cb, status_cb = make_cli_progress_printer(interval_s=float(cfg.get("progress_interval_s", 3.0)))
    summary = ns["run_batch_pipeline"](
        ns,
        selection=cfg.get("selection", "ALL_ACTIVE"),
        order=cfg.get("order", "series_first"),
        stages=cfg.get("stages"),
        auto_retry=bool(cfg.get("auto_retry", True)),
        clean_local=bool(cfg.get("clean_local", True)),
        include_done=bool(cfg.get("include_done", False)),
        progress_cb=progress_cb,
        status_cb=status_cb,
    )
    return summary
