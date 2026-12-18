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


def ensure_rclone_installed():
    """Ensure rclone binary is available on the Colab VM without installing fuse3."""
    existing = shutil.which("rclone")
    if existing:
        return existing
    print("[drive-rclone] menginstall rclone statis di VM...", flush=True)
    zip_path = "/tmp/rclone.zip"
    url = "https://downloads.rclone.org/rclone-current-linux-amd64.zip"
    r = subprocess.run(["curl", "-fsSL", "-A", "Mozilla/5.0", "-o", zip_path, url], capture_output=True, text=True)
    if r.returncode == 0 and os.path.isfile(zip_path):
        try:
            import zipfile
            with zipfile.ZipFile(zip_path) as zf:
                member = next(n for n in zf.namelist() if n.endswith("/rclone"))
                with zf.open(member) as src, open("/usr/local/bin/rclone", "wb") as dst:
                    shutil.copyfileobj(src, dst)
            os.chmod("/usr/local/bin/rclone", 0o755)
            return "/usr/local/bin/rclone"
        finally:
            try:
                os.remove(zip_path)
            except OSError:
                pass
    subprocess.run("apt-get -qq update && apt-get -qq install -y rclone", shell=True, check=True)
    return shutil.which("rclone") or "rclone"


def cleanup_rclone_conf(conf_path=DEFAULT_RCLONE_CONF):
    """Remove temporary rclone config from the Colab VM."""
    if conf_path and os.path.exists(conf_path):
        try:
            os.remove(conf_path)
        except OSError:
            pass


def unmount_drive_rclone(mount_point=DEFAULT_MOUNT_POINT, conf_path=DEFAULT_RCLONE_CONF):
    """Backward-compatible cleanup: unmount only if mounted, and delete temp rclone config."""
    try:
        if _is_mounted(mount_point):
            subprocess.run(["sync"], check=False)
            r = subprocess.run(["fusermount", "-u", mount_point], capture_output=True, text=True)
            if r.returncode != 0:
                subprocess.run(["umount", mount_point], capture_output=True, text=True)
    finally:
        cleanup_rclone_conf(conf_path)


def _rclone_base_spec(remote="gdrive", drive_subpath="duanju"):
    sub = str(drive_subpath or "").strip("/")
    return f"{remote}:{sub}" if sub else f"{remote}:"


def _rclone_lsd(conf_path, remote_dir):
    res = subprocess.run(
        ["rclone", "lsd", "--config", conf_path, remote_dir],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return []
    names = []
    for line in (res.stdout or "").splitlines():
        parts = line.strip().split(None, 4)
        if len(parts) == 5 and parts[4]:
            names.append(parts[4])
    return names


def _rclone_move_dir(conf_path, src_remote, dst_remote):
    if src_remote == dst_remote:
        return
    res = subprocess.run(
        ["rclone", "moveto", "--config", conf_path, src_remote, dst_remote],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        subprocess.run(
            ["rclone", "move", "--config", conf_path, "--delete-empty-src-dirs", src_remote, dst_remote],
            check=True,
        )


def _rclone_copy_dir(conf_path, src, dst):
    subprocess.run(
        ["rclone", "copy", "--config", conf_path, "--transfers", "4", "--checkers", "8", src, dst],
        check=True,
    )


def _rclone_discover_remote_series(conf_path, base_spec):
    in_map = {}
    for status in ("ON-PROGRESS", "WAITING", "DONE"):
        for name in _rclone_lsd(conf_path, f"{base_spec}/input/{status}"):
            in_map.setdefault(name, status)
    out_map = {}
    for status in ("ON-PROGRESS", "DONE"):
        for name in _rclone_lsd(conf_path, f"{base_spec}/output/{status}"):
            out_map.setdefault(name, status)
    order_rank = {"ON-PROGRESS": 0, "WAITING": 1, "DONE": 2}
    entries = [
        {"name": name, "in_status": in_st, "out_status": out_map.get(name)}
        for name, in_st in in_map.items()
    ]
    entries.sort(key=lambda e: (order_rank.get(e["in_status"], 9), e["name"].lower()))
    return entries


def _rclone_select_targets(remote_entries, selection, include_done=False):
    if selection == "ALL":
        return list(remote_entries)
    if selection == "ALL_ACTIVE" or not selection:
        return [
            e for e in remote_entries
            if e["in_status"] in ("ON-PROGRESS", "WAITING") or e.get("out_status") == "ON-PROGRESS"
        ]
    wanted = list(selection) if isinstance(selection, (list, tuple, set)) else [str(selection)]
    by_exact = {e["name"]: e for e in remote_entries}
    by_lower = {e["name"].lower(): e for e in remote_entries}
    picked = []
    seen = set()
    for w in wanted:
        e = by_exact.get(w) or by_lower.get(str(w).lower())
        if e and e["name"] not in seen:
            if include_done or e["in_status"] != "DONE":
                picked.append(e)
                seen.add(e["name"])
    return picked


def _ensure_local_duanju_dirs(local_root):
    for sub in (
        "input/WAITING", "input/ON-PROGRESS", "input/DONE",
        "output/ON-PROGRESS", "output/DONE",
    ):
        os.makedirs(os.path.join(local_root, sub), exist_ok=True)


def _rclone_pull_series(conf_path, base_spec, entry, local_root):
    _ensure_local_duanju_dirs(local_root)
    name = entry["name"]
    in_st = entry["in_status"]
    dst_in = os.path.join(local_root, "input", in_st, name)
    print(f"[drive-sync] pull input/{in_st}/{name} ...", flush=True)
    _rclone_copy_dir(conf_path, f"{base_spec}/input/{in_st}/{name}", dst_in)
    out_st = entry.get("out_status")
    if out_st:
        dst_out = os.path.join(local_root, "output", out_st, name)
        print(f"[drive-sync] pull output/{out_st}/{name} ...", flush=True)
        _rclone_copy_dir(conf_path, f"{base_spec}/output/{out_st}/{name}", dst_out)


def _read_source_folder_from_yaml(series_dir):
    ctx_path = os.path.join(series_dir, "drama_context.yaml")
    if not os.path.isfile(ctx_path):
        return None
    try:
        with open(ctx_path, encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s.startswith("source_folder_name:"):
                    val = s.split(":", 1)[1].strip()
                    return _strip_quotes(val)
    except OSError:
        pass
    return None


def _find_local_series_state(local_root, expected_name=None):
    in_cands = []
    for st in ("ON-PROGRESS", "WAITING", "DONE"):
        base = os.path.join(local_root, "input", st)
        if os.path.isdir(base):
            for name in sorted(os.listdir(base)):
                if os.path.isdir(os.path.join(base, name)):
                    in_cands.append((st, name))
    out_cands = []
    for st in ("ON-PROGRESS", "DONE"):
        base = os.path.join(local_root, "output", st)
        if os.path.isdir(base):
            for name in sorted(os.listdir(base)):
                if os.path.isdir(os.path.join(base, name)):
                    out_cands.append((st, name))

    def _pick(cands, check_yaml_root=None):
        if not cands:
            return None
        if expected_name:
            for st, nm in cands:
                if nm == expected_name:
                    return (st, nm)
            if check_yaml_root:
                for st, nm in cands:
                    if _read_source_folder_from_yaml(os.path.join(local_root, check_yaml_root, st, nm)) == expected_name:
                        return (st, nm)
        if len(cands) == 1:
            return cands[0]
        return None

    out_pair = _pick(out_cands, check_yaml_root="output")
    in_pair = _pick(in_cands)
    if in_pair is None and out_pair is not None:
        in_pair = _pick([(st, nm) for st, nm in in_cands if nm == out_pair[1]])
    return in_pair, out_pair


def _rclone_push_series_state(conf_path, base_spec, state_rec, local_root):
    in_pair, out_pair = _find_local_series_state(local_root, expected_name=state_rec.get("orig_name"))
    if in_pair is not None:
        cur_in_st, cur_in_nm = in_pair
        if (cur_in_st, cur_in_nm) != state_rec.get("remote_in"):
            old_st, old_nm = state_rec["remote_in"]
            _rclone_move_dir(
                conf_path,
                f"{base_spec}/input/{old_st}/{old_nm}",
                f"{base_spec}/input/{cur_in_st}/{cur_in_nm}",
            )
            state_rec["remote_in"] = (cur_in_st, cur_in_nm)
    if out_pair is not None:
        cur_out_st, cur_out_nm = out_pair
        old_out = state_rec.get("remote_out")
        if old_out is not None and (cur_out_st, cur_out_nm) != old_out:
            _rclone_move_dir(
                conf_path,
                f"{base_spec}/output/{old_out[0]}/{old_out[1]}",
                f"{base_spec}/output/{cur_out_st}/{cur_out_nm}",
            )
        local_out_dir = os.path.join(local_root, "output", cur_out_st, cur_out_nm)
        _rclone_copy_dir(conf_path, local_out_dir, f"{base_spec}/output/{cur_out_st}/{cur_out_nm}")
        state_rec["remote_out"] = (cur_out_st, cur_out_nm)
    label = (out_pair or in_pair or (None, state_rec.get("orig_name")))[1]
    in_lbl = in_pair[0] if in_pair else "-"
    out_lbl = out_pair[0] if out_pair else "-"
    print(f"[drive-sync] pushed {label} (in={in_lbl}, out={out_lbl})", flush=True)
    return in_pair, out_pair


def _clear_local_series_dirs(local_root, in_pair=None, out_pair=None):
    if in_pair:
        shutil.rmtree(os.path.join(local_root, "input", in_pair[0], in_pair[1]), ignore_errors=True)
    if out_pair:
        shutil.rmtree(os.path.join(local_root, "output", out_pair[0], out_pair[1]), ignore_errors=True)


def _wipe_local_duanju_staging(local_root):
    if os.path.isdir(local_root):
        shutil.rmtree(local_root, ignore_errors=True)
    _ensure_local_duanju_dirs(local_root)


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


def _init_colab_ns(cfg, repo_dir, src_dir):
    import nb_runtime
    ns = {"__name__": "__main__"}
    for key in ("BLUR_MODE", "TRANSLATE_PROVIDER", "OUTPUT_720P", "MAX_EPISODES", "DUANJU_ROOT", "EPISODES_DIR", "BASE_OUT_DIR"):
        if key in cfg and cfg[key] is not None:
            ns[key] = cfg[key]
    ns["AUTO_SYNC_SERIES"] = True
    nb_runtime.run_config(ns, profile="colab", repo_dir=repo_dir, src_dir=src_dir, shared_dir=os.path.join(src_dir, "shared"))
    nb_runtime._exec_shared_once(ns, "batch_runner.py", shared_dir=os.path.join(src_dir, "shared"))
    return ns


def _upload_batch_summary_if_present(conf_path, base_spec, local_root):
    sum_path = os.path.join(local_root, "output", "batch_summary_latest.json")
    if os.path.isfile(sum_path):
        subprocess.run(
            ["rclone", "copyto", "--config", conf_path, sum_path, f"{base_spec}/output/batch_summary_latest.json"],
            check=False,
        )


def _run_remote_batch_rclone(cfg, repo_dir, src_dir):
    conf_path = cfg.get("rclone_conf") or DEFAULT_RCLONE_CONF
    if not os.path.isfile(conf_path):
        raise FileNotFoundError(f"Config rclone tidak ditemukan di {conf_path}")
    ensure_rclone_installed()
    base_spec = _rclone_base_spec(cfg.get("rclone_remote", "gdrive"), cfg.get("rclone_subpath", "duanju"))
    local_root = cfg.get("DUANJU_ROOT") or DEFAULT_MOUNT_POINT
    _wipe_local_duanju_staging(local_root)

    remote_entries = _rclone_discover_remote_series(conf_path, base_spec)
    selection = cfg.get("selection", "ALL_ACTIVE")
    include_done = bool(cfg.get("include_done", False))
    targets = _rclone_select_targets(remote_entries, selection, include_done=include_done)
    if not targets:
        print(f"[drive-sync] Tidak ada series cocok untuk selection={selection!r}.", flush=True)
        return {"order": cfg.get("order", "series_first"), "stages": cfg.get("stages") or [], "series": [], "elapsed_s": 0.0}

    order = cfg.get("order", "series_first")
    stages = cfg.get("stages")
    auto_retry = bool(cfg.get("auto_retry", True))
    clean_local = bool(cfg.get("clean_local", True))
    progress_cb, raw_status_cb = make_cli_progress_printer(interval_s=float(cfg.get("progress_interval_s", 3.0)))

    if order == "stage_first":
        state_recs = []
        for entry in targets:
            _rclone_pull_series(conf_path, base_spec, entry, local_root)
            state_recs.append({
                "orig_name": entry["name"],
                "remote_in": (entry["in_status"], entry["name"]),
                "remote_out": (entry["out_status"], entry["name"]) if entry.get("out_status") else None,
            })
        ns = _init_colab_ns(cfg, repo_dir, src_dir)
        rec_by_orig = {r["orig_name"]: r for r in state_recs}
        last_seen = {}

        def _stage_status_cb(info):
            raw_status_cb(info)
            s_name = info.get("series") or ""
            stg = info.get("stage") or ""
            if s_name and stg and last_seen.get(s_name) != stg:
                prev_stg = last_seen.get(s_name)
                last_seen[s_name] = stg
                if prev_stg:
                    rec = rec_by_orig.get(s_name) or next((r for r in state_recs if r.get("cur_name") == s_name), None)
                    if rec:
                        try:
                            _, out_p = _rclone_push_series_state(conf_path, base_spec, rec, local_root)
                            if out_p:
                                rec["cur_name"] = out_p[1]
                        except Exception as ex:
                            print(f"[drive-sync] PERINGATAN checkpoint {s_name}: {ex}", flush=True)

        try:
            return ns["run_batch_pipeline"](
                ns,
                selection=[e["name"] for e in targets],
                order=order,
                stages=stages,
                auto_retry=auto_retry,
                clean_local=clean_local,
                include_done=include_done,
                progress_cb=progress_cb,
                status_cb=_stage_status_cb,
            )
        finally:
            for rec in state_recs:
                try:
                    in_p, out_p = _rclone_push_series_state(conf_path, base_spec, rec, local_root)
                    _clear_local_series_dirs(local_root, in_p, out_p)
                except Exception as ex:
                    print(f"[drive-sync] PERINGATAN final push {rec.get('orig_name')}: {ex}", flush=True)
            _upload_batch_summary_if_present(conf_path, base_spec, local_root)

    # series_first: pull & process one series at a time to minimize Colab SSD usage
    t0 = time.monotonic()
    combined_series = []
    combined_warnings = []
    last_stages = stages or []
    for idx, entry in enumerate(targets, 1):
        _wipe_local_duanju_staging(local_root)
        _rclone_pull_series(conf_path, base_spec, entry, local_root)
        ns = _init_colab_ns(cfg, repo_dir, src_dir)
        state_rec = {
            "orig_name": entry["name"],
            "remote_in": (entry["in_status"], entry["name"]),
            "remote_out": (entry["out_status"], entry["name"]) if entry.get("out_status") else None,
        }
        last_stg = {"v": ""}

        def _series_status_cb(info):
            patched = dict(info)
            patched["series_idx"] = idx
            patched["series_total"] = len(targets)
            raw_status_cb(patched)
            stg = info.get("stage") or ""
            if stg and stg != last_stg["v"]:
                prev = last_stg["v"]
                last_stg["v"] = stg
                if prev:
                    try:
                        _rclone_push_series_state(conf_path, base_spec, state_rec, local_root)
                    except Exception as ex:
                        print(f"[drive-sync] PERINGATAN checkpoint {entry['name']}: {ex}", flush=True)

        try:
            sub_res = ns["run_batch_pipeline"](
                ns,
                selection=[entry["name"]],
                order="series_first",
                stages=stages,
                auto_retry=auto_retry,
                clean_local=clean_local,
                include_done=include_done,
                progress_cb=progress_cb,
                status_cb=_series_status_cb,
            )
            combined_series.extend(sub_res.get("series") or [])
            combined_warnings.extend(sub_res.get("warnings") or [])
            if sub_res.get("stages"):
                last_stages = sub_res["stages"]
        finally:
            try:
                in_p, out_p = _rclone_push_series_state(conf_path, base_spec, state_rec, local_root)
                _clear_local_series_dirs(local_root, in_p, out_p)
            except Exception as ex:
                print(f"[drive-sync] PERINGATAN final push {entry['name']}: {ex}", flush=True)
            _upload_batch_summary_if_present(conf_path, base_spec, local_root)

    return {
        "order": order,
        "stages": last_stages,
        "series": combined_series,
        "warnings": combined_warnings,
        "elapsed_s": time.monotonic() - t0,
    }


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

    if cfg.get("drive_mode") == "rclone":
        return _run_remote_batch_rclone(cfg, repo_dir, src_dir)

    ns = _init_colab_ns(cfg, repo_dir, src_dir)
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
