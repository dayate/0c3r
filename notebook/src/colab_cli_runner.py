import importlib.util
import os
import shutil
import subprocess
import sys
import time
import warnings

DEFAULT_REPO_URL = "https://github.com/dayate/0c3r.git"
DEFAULT_REPO_DIR = "/content/Suba"
DEFAULT_SECRETS_PATH = "/content/.suba_secrets.env"
DEFAULT_RCLONE_CONF = "/tmp/.suba_rclone.conf"
DEFAULT_MOUNT_POINT = "/content/drive/MyDrive/duanju"
PROG_PREFIX = "@@SUBA_PROG@@"
PROG_CLEAR = "@@SUBA_PROG_CLEAR@@"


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


def ensure_runtime_deps(repo_dir=DEFAULT_REPO_DIR, repo_url=DEFAULT_REPO_URL, branch="main", enable_asr=True):
    """Sync GitHub repo and install Suba GPU dependencies only if missing."""
    quiet_cli = os.environ.get("SUBA_VERBOSE") != "1"
    if os.path.isdir(os.path.join(repo_dir, ".git")):
        subprocess.run(["git", "-C", repo_dir, "fetch", "-q", "--depth", "1", "origin", branch], check=True)
        subprocess.run(["git", "-C", repo_dir, "reset", "-q", "--hard", "FETCH_HEAD"], check=True)
    else:
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", branch, repo_url, repo_dir], check=True)

    rev = subprocess.check_output(["git", "-C", repo_dir, "rev-parse", "--short", "HEAD"], text=True).strip()
    os.environ["SUBA_REPO_DIR"] = repo_dir
    src_dir = os.path.join(repo_dir, "notebook", "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    print(f"[cli-setup] repo siap di {repo_dir} ({branch}@{rev})", flush=True)

    need_pkgs = []
    check_mods = ["rapidocr", "yaml", "PIL", "numpy", "tqdm"]
    if enable_asr:
        check_mods.append("funasr")
    for mod in check_mods:
        if importlib.util.find_spec(mod) is None:
            need_pkgs.append(mod)
    need_ort = not _has_cuda_ep()

    def _pip_install(pkg_args):
        uv_bin = shutil.which("uv")
        if uv_bin:
            res = subprocess.run([uv_bin, "pip", "install", "--system", "-q"] + list(pkg_args))
            if res.returncode == 0:
                return
        subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + list(pkg_args), check=True)

    apt_proc = None
    if not os.path.isdir("/usr/share/fonts/truetype/noto"):
        apt_kwargs = {"shell": True}
        if quiet_cli:
            apt_kwargs["stdout"] = subprocess.DEVNULL
            apt_kwargs["stderr"] = subprocess.DEVNULL
        apt_proc = subprocess.Popen(
            "apt-get -qq update && apt-get -qq install -y fonts-noto-core fonts-dejavu-core",
            **apt_kwargs,
        )

    try:
        if need_pkgs or need_ort:
            print("[cli-setup] menginstall dependensi GPU Suba...", flush=True)
            pkgs = [
                "rapidocr", "nvidia-cudnn-cu13", "nvidia-cublas-cu12",
                "pyyaml", "Pillow", "numpy", "tqdm",
            ]
            if enable_asr:
                pkgs.extend(["funasr", "soundfile"])
            _pip_install(pkgs)
            _pip_install(["--force-reinstall", "--no-deps", "onnxruntime-gpu>=1.27"])
            if not _has_cuda_ep():
                raise RuntimeError("CUDAExecutionProvider tidak terdaftar setelah install onnxruntime-gpu")
    finally:
        if apt_proc is not None:
            rc_apt = apt_proc.wait()
            if rc_apt not in (0, None):
                print(f"[cli-setup] PERINGATAN: apt-get font exit code {rc_apt}", flush=True)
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


def _extract_drive_series_id(item):
    if not isinstance(item, dict):
        return ""
    props = item.get("properties") if isinstance(item.get("properties"), dict) else {}
    sid = str(props.get("hgdl_series_id") or "").strip()
    if sid:
        return sid
    nm = str(item.get("name") or "").strip()
    if "_" in nm:
        pref = nm.split("_", 1)[0]
        if pref.isdigit() and len(pref) >= 15:
            return pref
    return ""


def _drive_discover_remote_series(client, base_folder_id):
    in_root = client.find_child(base_folder_id, "input", folders_only=True)
    out_root = client.find_child(base_folder_id, "output", folders_only=True)

    in_map = {}
    in_by_sid = {}
    if in_root:
        for status in ("ON-PROGRESS", "WAITING", "DONE"):
            st_folder = client.find_child(in_root["id"], status, folders_only=True)
            if not st_folder:
                continue
            for f in client.list_children(st_folder["id"], folders_only=True):
                sid = _extract_drive_series_id(f)
                # Deduplicate by canonical series_id (priority: ON-PROGRESS > WAITING > DONE)
                if sid and sid in in_by_sid:
                    continue
                if sid:
                    in_by_sid[sid] = f["name"]
                in_map.setdefault(f["name"], (status, f["id"], st_folder["id"], sid))

    out_map = {}
    out_by_sid = {}
    if out_root:
        for status in ("ON-PROGRESS", "DONE"):
            st_folder = client.find_child(out_root["id"], status, folders_only=True)
            if not st_folder:
                continue
            for f in client.list_children(st_folder["id"], folders_only=True):
                sid = _extract_drive_series_id(f)
                if sid and sid not in out_by_sid:
                    out_by_sid[sid] = (status, f["id"], st_folder["id"])
                out_map.setdefault(f["name"], (status, f["id"], st_folder["id"]))

    order_rank = {"ON-PROGRESS": 0, "WAITING": 1, "DONE": 2}
    entries = []
    for name, (in_st, in_id, in_pid, sid) in in_map.items():
        out_info = out_map.get(name) or (out_by_sid.get(sid) if sid else None)
        entries.append({
            "name": name,
            "series_id": sid,
            "in_status": in_st,
            "in_id": in_id,
            "in_parent_id": in_pid,
            "out_status": out_info[0] if out_info else None,
            "out_id": out_info[1] if out_info else None,
            "out_parent_id": out_info[2] if out_info else None,
        })
    entries.sort(key=lambda e: (order_rank.get(e["in_status"], 9), e["name"].lower()))
    return entries


def _drive_select_targets(remote_entries, selection, include_done=False):
    sel_upper = selection.strip().upper() if isinstance(selection, str) else None
    if sel_upper == "ALL":
        return list(remote_entries)
    if sel_upper == "ALL_WAITING":
        return [e for e in remote_entries if e["in_status"] == "WAITING"]
    if sel_upper == "ALL_ACTIVE" or not selection:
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


def _drive_pull_series(client, entry, local_root, stages=None, output_format=None, keep_per_episode_mkv=False):
    _ensure_local_duanju_dirs(local_root)
    name = entry["name"]
    in_st = entry["in_status"]
    t0 = time.monotonic()
    dst_in = os.path.join(local_root, "input", in_st, name)
    print(f"  [drive] pull {in_st}/{name} ...", flush=True)
    n_in = client.download_tree(entry["in_id"], dst_in)
    n_out = 0
    out_st = entry.get("out_status")
    if out_st and entry.get("out_id"):
        dst_out = os.path.join(local_root, "output", out_st, name)
        skip_out_dirs = None
        if str(output_format or "").lower() == "softsub" and not keep_per_episode_mkv:
            skip_out_dirs = {"episodes_hardsub_id", "merged"}
        elif stages:
            st_set = set(stages)
            if not ({"render", "merge_vid"} & st_set):
                skip_out_dirs = {"episodes_hardsub_id", "merged"}
        try:
            n_out = client.download_tree(entry["out_id"], dst_out, skip_dirs=skip_out_dirs)
        except TypeError:
            n_out = client.download_tree(entry["out_id"], dst_out)
    dt = time.monotonic() - t0
    print(f"  [drive] pull selesai: {n_in} input, {n_out} output ({_fmt_dur(dt)})", flush=True)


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


def _local_has_review_files(local_out_dir):
    if not local_out_dir:
        return False
    per_ep = os.path.join(local_out_dir, "per_episode")
    if not os.path.isdir(per_ep):
        return False
    try:
        return any(fn.endswith("_review.json") for fn in os.listdir(per_ep))
    except OSError:
        return False


def _remote_merged_has_video(client, out_id):
    if not out_id or not callable(getattr(client, "find_child", None)) or not callable(getattr(client, "list_children", None)):
        return False
    try:
        merged_dir = client.find_child(out_id, "merged", folders_only=True)
        if not merged_dir or not merged_dir.get("id"):
            return False
        suffixes = (" - Full ID Softsub.mkv", "_id_softsub.mkv", " - Full ID Hardsub.mp4", "_id_hardsub.mp4")
        exact = {"merged_all_episodes_id_softsub.mkv", "merged_all_episodes_id_hardsub.mp4"}
        for item in client.list_children(merged_dir["id"], folders_only=False) or []:
            name = str(item.get("name") or "")
            if name not in exact and not name.endswith(suffixes):
                continue
            if "size" in item:
                try:
                    if int(item.get("size") or 0) <= 0:
                        continue
                except (TypeError, ValueError):
                    continue
            return True
    except Exception:
        return False
    return False


def _snapshot_local_tree(directory, ignore_logs=False):
    snap = {}
    if not directory or not os.path.isdir(directory):
        return snap
    skip_suffixes = (".tmp", ".part", ".wav", ".pyc")
    for cur, dirs, files in os.walk(directory):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("__pycache__", "chunks")]
        for fn in files:
            if fn.startswith(".") or fn.lower().endswith(skip_suffixes):
                continue
            full_p = os.path.join(cur, fn)
            rel_p = os.path.relpath(full_p, directory).replace("\\", "/")
            if ignore_logs and os.path.basename(rel_p) == "log-colab.txt":
                continue
            try:
                st = os.stat(full_p)
                snap[rel_p] = (st.st_size, st.st_mtime_ns)
            except OSError:
                continue
    return snap


def _find_remote_merged_video_item(client, out_id, local_out_dir=""):
    if not out_id:
        return None
    merged_folder = client.find_child(out_id, "merged", folders_only=True)
    if not merged_folder:
        return None
    children = client.list_children(merged_folder["id"], folders_only=False)
    folder_mime = "application/vnd.google-apps.folder"
    vids = [
        item for item in (children or ())
        if item.get("mimeType") != folder_mime
        and str(item.get("name") or "").lower().endswith((".mkv", ".mp4"))
        and item.get("id")
    ]
    if not vids:
        return None
    local_names = set()
    if local_out_dir:
        local_merged = os.path.join(local_out_dir, "merged")
        if os.path.isdir(local_merged):
            for fn in os.listdir(local_merged):
                if fn.lower().endswith((".mkv", ".mp4")):
                    local_names.add(fn)

    def _score(item):
        nm = str(item.get("name") or "")
        low = nm.lower()
        return (
            1 if (local_names and nm in local_names) else 0,
            1 if low.endswith(".mkv") else 0,
            1 if "softsub" in low else 0,
            1 if "full id" in low else 0,
            nm,
        )

    best = max(vids, key=_score)
    return str(best["name"]), str(best["id"])


def _drive_push_series_state(client, base_folder_id, state_rec, local_root, checkpoint=False):
    in_pair, out_pair = _find_local_series_state(local_root, expected_name=state_rec.get("orig_name"))
    target_in_st = in_pair[0] if in_pair else None
    target_out_st = out_pair[0] if out_pair else None
    local_out_dir = (
        os.path.join(local_root, "output", out_pair[0], out_pair[1])
        if out_pair is not None else ""
    )
    old_in = state_rec.get("remote_in")
    old_out = state_rec.get("remote_out")
    was_done = bool((old_in and old_in[0] == "DONE") or (old_out and old_out[0] == "DONE"))
    local_demoting = (target_in_st == "ON-PROGRESS") or (target_out_st == "ON-PROGRESS")
    preserved_done = False
    if (
        was_done
        and local_demoting
        and not _local_has_review_files(local_out_dir)
        and _remote_merged_has_video(client, state_rec.get("out_id"))
    ):
        if target_in_st == "ON-PROGRESS":
            target_in_st = "DONE"
        if target_out_st == "ON-PROGRESS":
            target_out_st = "DONE"
        preserved_done = True

    cur_snap = _snapshot_local_tree(local_out_dir, ignore_logs=True) if local_out_dir else {}
    need_in_move = bool(
        in_pair is not None
        and (target_in_st, in_pair[1]) != state_rec.get("remote_in")
        and state_rec.get("in_id")
    )
    need_out_move = bool(
        out_pair is not None
        and state_rec.get("out_id")
        and old_out is not None
        and (target_out_st, out_pair[1]) != old_out
    )
    if (
        checkpoint
        and not need_in_move
        and not need_out_move
        and state_rec.get("out_id")
        and state_rec.get("last_out_snap") is not None
        and cur_snap == state_rec.get("last_out_snap")
    ):
        return in_pair, out_pair

    sid = str(state_rec.get("series_id") or "").strip()
    if not sid and in_pair is not None:
        in_dir_local = os.path.join(local_root, "input", in_pair[0], in_pair[1])
        sj = os.path.join(in_dir_local, "series.json")
        if os.path.isfile(sj):
            try:
                with open(sj, encoding="utf-8") as f:
                    sdata = json.load(f)
                cand = str((sdata or {}).get("id") or (sdata or {}).get("series_id") or "").strip()
                if cand.isdigit() and len(cand) >= 10:
                    sid = cand
                    state_rec["series_id"] = sid
            except Exception:
                pass
    in_props = {"hgdl_series_id": sid, "hgdl_kind": "input"} if sid else None
    out_props = {"hgdl_series_id": sid, "hgdl_kind": "output"} if sid else None

    if need_in_move:
        _, cur_in_nm = in_pair
        in_root_id = client.ensure_folder(base_folder_id, "input")
        dst_parent_id = client.ensure_folder(in_root_id, target_in_st)
        moved_in = client.move_rename_folder(
            state_rec["in_id"],
            state_rec.get("in_parent_id"),
            dst_parent_id,
            cur_in_nm,
            properties=in_props,
        )
        if isinstance(moved_in, dict) and moved_in.get("id"):
            state_rec["in_id"] = moved_in["id"]
        state_rec["remote_in"] = (target_in_st, cur_in_nm)
        state_rec["in_parent_id"] = dst_parent_id

    t0 = time.monotonic()
    uploaded = 0
    if out_pair is not None:
        _, cur_out_nm = out_pair
        out_root_id = client.ensure_folder(base_folder_id, "output")
        dst_parent_id = client.ensure_folder(out_root_id, target_out_st)
        out_id = state_rec.get("out_id")
        if need_out_move:
            moved_out = client.move_rename_folder(
                out_id,
                state_rec.get("out_parent_id"),
                dst_parent_id,
                cur_out_nm,
                properties=out_props,
            )
            if isinstance(moved_out, dict) and moved_out.get("id"):
                out_id = moved_out["id"]
        elif not out_id:
            out_id = client.ensure_folder(dst_parent_id, cur_out_nm, properties=out_props)
        state_rec["out_id"] = out_id
        state_rec["out_parent_id"] = dst_parent_id
        state_rec["remote_out"] = (target_out_st, cur_out_nm)
        uploaded = client.upload_tree(local_out_dir, out_id)
        state_rec["last_out_snap"] = cur_snap

    label = (out_pair or in_pair or (None, state_rec.get("orig_name")))[1]
    if preserved_done:
        print(f"  [drive] preserve DONE untuk {label} (merged video sudah ada di Drive)", flush=True)
    in_lbl = target_in_st if in_pair else "-"
    out_lbl = target_out_st if out_pair else "-"
    dt = time.monotonic() - t0
    print(f"  [drive] push {label} -> in={in_lbl}, out={out_lbl} ({uploaded} file, {_fmt_dur(dt)})", flush=True)
    if state_rec.get("out_id") and (target_out_st == "DONE" or not checkpoint):
        try:
            mv = _find_remote_merged_video_item(client, state_rec["out_id"], local_out_dir=local_out_dir)
            if mv:
                mv_name, mv_id = mv
                mv_url = f"https://drive.google.com/file/d/{mv_id}/view"
                print(f"  [drive] url {label} | {mv_name} -> {mv_url}", flush=True)
        except Exception:
            pass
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


def _fmt_dur(sec):
    s = max(0.0, float(sec or 0.0))
    if s < 60.0:
        return f"{s:.1f}s"
    total_s = int(round(s))
    m, rem_s = divmod(total_s, 60)
    if m < 60:
        return f"{m}m {rem_s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {rem_s:02d}s"


def _render_progress_bar(cur, tot, width=20, ascii_only=False):
    ratio = (float(cur) / float(tot)) if tot > 0 else 0.0
    ratio = max(0.0, min(1.0, ratio))
    filled = int(round(ratio * width))
    fill_ch = "#" if ascii_only else "█"
    empty_ch = "-" if ascii_only else "░"
    return "[" + (fill_ch * filled) + (empty_ch * (width - filled)) + "]"


def _write_stream_only(line):
    stream = sys.stdout
    if getattr(stream, "_suba_debug_tee", False):
        stream = getattr(stream, "_stream", stream)
    stream.write(line)
    stream.flush()


def _truncate_postfix(post, limit=36):
    s = str(post or "").strip()
    if len(s) <= limit:
        return s
    return s[: max(1, limit - 3)] + "..."


def make_cli_progress_printer(interval_s=3.0, live_progress=False, milestone_interval_s=15.0):
    """Create clean live-bar (TTY) or milestone-log (non-TTY) status/progress callbacks."""
    state_by_desc = {}

    def _status_cb(info):
        stg = info.get("stage") or ""
        if os.environ.get("SUBA_STRUCTURED_TELEMETRY") == "1":
            import json as _json
            print(
                "[suba-telemetry] " + _json.dumps(
                    {
                        "event": "stage",
                        "stage": stg,
                        "series": info.get("series") or "",
                        "series_idx": info.get("series_idx", 0),
                        "series_total": info.get("series_total", 0),
                    },
                    ensure_ascii=True,
                ),
                flush=True,
            )
        if stg == "done":
            print("[cli] Batch selesai.", flush=True)
            return
        if live_progress:
            print(f"  -> stage: {stg}", flush=True)
            return
        print(
            f"[cli] [{info.get('series_idx', 0)}/{info.get('series_total', 0)}] "
            f"{info.get('series', '')} | stage={stg}",
            flush=True,
        )

    def _progress_cb(ev):
        now = time.monotonic()
        desc = str(ev.get("desc") or "").strip()
        cur = int(ev.get("n") or 0)
        tot = int(ev.get("total") or 0)
        done = bool(ev.get("done"))
        if done and cur == 0 and tot == 0:
            return
        st = state_by_desc.setdefault(desc, {"t": 0.0, "n": -1, "done": False, "milestone": -1})
        if done:
            if st["done"]:
                return
            st["done"] = True
        elif cur == st["n"]:
            return

        pct = int(round(100.0 * cur / tot)) if tot > 0 else 0
        post = _truncate_postfix(ev.get("postfix"))
        rate = float(ev.get("rate") or 0.0)
        spd = f"{(1.0 / rate):.1f}s/ep" if 0.0 < rate < 1.0 else (f"{rate:.1f} ep/s" if rate >= 1.0 else "")
        eta = f"ETA {_fmt_eta(ev.get('eta'))}" if (tot > cur and rate > 0.0) else ""

        if live_progress:
            if done:
                _write_stream_only(f"{PROG_CLEAR}\n")
                return
            min_dt = float(interval_s if interval_s is not None else 1.0)
            if min_dt > 0.0 and (now - st["t"]) < min_dt:
                return
            st["t"] = now
            st["n"] = cur
            bar = _render_progress_bar(cur, tot, width=20, ascii_only=False)
            tail = [x for x in (spd, eta, post) if x]
            line = f"{PROG_PREFIX}  {desc:<10} {bar} {pct:3d}%  {cur}/{tot}"
            if tail:
                line += " | " + " | ".join(tail)
            _write_stream_only(line + "\n")
            return

        if not done:
            if cur == 0 and float(interval_s or 0.0) > 0.0:
                return
            min_dt = float(interval_s or 0.0)
            if min_dt > 0.0:
                gate_dt = max(min_dt, float(milestone_interval_s or 15.0))
                ms = pct // 25
                if ms <= st["milestone"] and (now - st["t"]) < gate_dt:
                    return
                st["milestone"] = max(st["milestone"], ms)

        st["t"] = now
        st["n"] = cur
        parts = [f"[cli] {desc} {cur}/{tot} ({pct}%)"]
        if post and not done:
            parts.append(post)
        if done and ev.get("elapsed") is not None:
            parts.append(_fmt_dur(ev.get("elapsed")))
        elif spd:
            parts.append(spd)
        if eta and not done:
            parts.append(eta)
        if os.environ.get("SUBA_STRUCTURED_TELEMETRY") == "1":
            import json as _json
            print(
                "[suba-telemetry] " + _json.dumps(
                    {
                        "event": "progress",
                        "desc": desc,
                        "cur": cur,
                        "total": tot,
                        "pct": pct,
                    },
                    ensure_ascii=True,
                ),
                flush=True,
            )
        print(" | ".join(parts), flush=True)

    return _progress_cb, _status_cb


def _init_colab_ns(cfg, repo_dir, src_dir):
    import nb_runtime
    ns = {"__name__": "__main__"}
    overrides = {}
    for key in (
        "BLUR_MODE", "TRANSLATE_PROVIDER", "OUTPUT_720P", "MAX_EPISODES",
        "ENABLE_FUNASR_VERIFY", "OUTPUT_FORMAT", "SOFTSUB_CODEC", "HARDSUB_SOURCE", "KEEP_PER_EPISODE_MKV",
        "DUANJU_ROOT", "EPISODES_DIR", "BASE_OUT_DIR",
    ):
        if key in cfg and cfg[key] is not None:
            overrides[key] = cfg[key]
    ns.update(overrides)
    ns["AUTO_SYNC_SERIES"] = True
    nb_runtime.run_config(ns, profile="colab", repo_dir=repo_dir, src_dir=src_dir, shared_dir=os.path.join(src_dir, "shared"))
    # Badan cell_01_config menimpa sebagian nilai (mis. ENABLE_FUNASR_VERIFY=False)
    # dan apply profil preserve_overrides melewatkannya, jadi override CLI
    # harus diterapkan ulang setelah config selesai.
    ns.update(overrides)
    nb_runtime._exec_shared_once(ns, "batch_runner.py", shared_dir=os.path.join(src_dir, "shared"))
    return ns


def _upload_batch_summary_if_present(client, base_folder_id, local_root):
    sum_path = os.path.join(local_root, "output", "batch_summary_latest.json")
    if os.path.isfile(sum_path):
        try:
            out_root_id = client.ensure_folder(base_folder_id, "output")
            client.upload_file(sum_path, out_root_id, remote_name="batch_summary_latest.json")
        except Exception:
            pass


def _make_drive_client_from_env(drive_id=None):
    from shared.gdrive_api import GDriveClient
    cid = os.environ.get("GDRIVE_CLIENT_ID", "").strip()
    csec = os.environ.get("GDRIVE_CLIENT_SECRET", "").strip()
    rtok = os.environ.get("GDRIVE_REFRESH_TOKEN", "").strip()
    if not (cid and csec and rtok):
        raise RuntimeError("GDRIVE_CLIENT_ID/GDRIVE_CLIENT_SECRET/GDRIVE_REFRESH_TOKEN tidak ditemukan di env.")
    return GDriveClient(cid, csec, rtok, drive_id=drive_id)


def _run_remote_batch_drive_api(cfg, repo_dir, src_dir):
    drive_id = str(cfg.get("drive_id") or os.environ.get("GDRIVE_DRIVE_ID") or "").strip() or None
    client = _make_drive_client_from_env(drive_id=drive_id)
    subpath = str(cfg.get("rclone_subpath", "duanju") or "duanju").strip("/")
    base_folder_id = client.resolve_path(subpath, create=False, drive_id=drive_id)
    if not base_folder_id:
        raise FileNotFoundError(f"Folder Google Drive '{subpath}' tidak ditemukan.")
    local_root = cfg.get("DUANJU_ROOT") or DEFAULT_MOUNT_POINT
    _wipe_local_duanju_staging(local_root)

    remote_entries = _drive_discover_remote_series(client, base_folder_id)
    selection = cfg.get("selection", "ALL_ACTIVE")
    include_done = bool(cfg.get("include_done", False))
    targets = _drive_select_targets(remote_entries, selection, include_done=include_done)
    if not targets:
        print(f"[drive-api] Tidak ada series cocok untuk selection={selection!r}.", flush=True)
        return {"order": cfg.get("order", "series_first"), "stages": cfg.get("stages") or [], "series": [], "elapsed_s": 0.0}

    order = cfg.get("order", "series_first")
    stages = cfg.get("stages")
    auto_retry = bool(cfg.get("auto_retry", True))
    clean_local = bool(cfg.get("clean_local", True))
    live_progress = os.environ.get("SUBA_LIVE_PROGRESS") == "1"
    default_iv = 1.0 if live_progress else 15.0
    progress_cb, raw_status_cb = make_cli_progress_printer(
        interval_s=float(cfg.get("progress_interval_s", default_iv)),
        live_progress=live_progress,
    )
    stage_lbl = ", ".join(stages) if stages else "calibrate, ocr, translate, render, merge_srt, merge_vid"
    asr_lbl = "ON" if cfg.get("ENABLE_FUNASR_VERIFY", True) else "OFF"
    fmt_lbl = str(cfg.get("OUTPUT_FORMAT", "softsub")).upper()
    if fmt_lbl == "HARDSUB":
        fmt_lbl = f"HARDSUB({cfg.get('HARDSUB_SOURCE', 'ocr')})"
    print(
        f"\n[cli] Suba Batch CLI | {len(targets)} series | order={order} | "
        f"fmt={fmt_lbl} | provider={cfg.get('TRANSLATE_PROVIDER', 'auto')} | ASR={asr_lbl}",
        flush=True,
    )
    print(f"[cli] Stages: {stage_lbl}", flush=True)

    def _init_rec(entry):
        out_snap = None
        if entry.get("out_status"):
            pulled_out = os.path.join(local_root, "output", entry["out_status"], entry["name"])
            if os.path.isdir(pulled_out):
                out_snap = _snapshot_local_tree(pulled_out, ignore_logs=True)
        return {
            "orig_name": entry["name"],
            "series_id": entry.get("series_id") or _extract_drive_series_id(entry),
            "remote_in": (entry["in_status"], entry["name"]),
            "in_id": entry["in_id"],
            "in_parent_id": entry["in_parent_id"],
            "remote_out": (entry["out_status"], entry["name"]) if entry.get("out_status") else None,
            "out_id": entry.get("out_id"),
            "out_parent_id": entry.get("out_parent_id"),
            "last_out_snap": out_snap,
        }

    if order == "stage_first":
        state_recs = []
        for entry in targets:
            _drive_pull_series(
                client, entry, local_root, stages=stages,
                output_format=cfg.get("OUTPUT_FORMAT", "softsub"),
                keep_per_episode_mkv=bool(cfg.get("KEEP_PER_EPISODE_MKV", False)),
            )
            state_recs.append(_init_rec(entry))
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
                if prev_stg and prev_stg != "extract":
                    rec = rec_by_orig.get(s_name) or next((r for r in state_recs if r.get("cur_name") == s_name), None)
                    if rec:
                        try:
                            _, out_p = _drive_push_series_state(client, base_folder_id, rec, local_root, checkpoint=True)
                            if out_p:
                                rec["cur_name"] = out_p[1]
                        except Exception as ex:
                            print(f"[drive-api] PERINGATAN checkpoint {s_name}: {ex}", flush=True)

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
                    in_p, out_p = _drive_push_series_state(client, base_folder_id, rec, local_root)
                    _clear_local_series_dirs(local_root, in_p, out_p)
                except Exception as ex:
                    print(f"[drive-api] PERINGATAN final push {rec.get('orig_name')}: {ex}", flush=True)
            _upload_batch_summary_if_present(client, base_folder_id, local_root)

    # series_first: pull & process one series at a time to minimize Colab SSD usage
    t0 = time.monotonic()
    combined_series = []
    combined_warnings = []
    last_stages = stages or []
    for idx, entry in enumerate(targets, 1):
        _wipe_local_duanju_staging(local_root)
        _drive_pull_series(
            client, entry, local_root, stages=stages,
            output_format=cfg.get("OUTPUT_FORMAT", "softsub"),
            keep_per_episode_mkv=bool(cfg.get("KEEP_PER_EPISODE_MKV", False)),
        )
        ns = _init_colab_ns(cfg, repo_dir, src_dir)
        state_rec = _init_rec(entry)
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
                if prev and prev != "extract":
                    try:
                        _drive_push_series_state(client, base_folder_id, state_rec, local_root, checkpoint=True)
                    except Exception as ex:
                        print(f"[drive-api] PERINGATAN checkpoint {entry['name']}: {ex}", flush=True)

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
                print_summary=False,
                emit_done=False,
                series_index_offset=idx - 1,
                series_total_override=len(targets),
            )
            combined_series.extend(sub_res.get("series") or [])
            combined_warnings.extend(sub_res.get("warnings") or [])
            if sub_res.get("stages"):
                last_stages = sub_res["stages"]
        finally:
            try:
                in_p, out_p = _drive_push_series_state(client, base_folder_id, state_rec, local_root)
                _clear_local_series_dirs(local_root, in_p, out_p)
            except Exception as ex:
                print(f"[drive-api] PERINGATAN final push {entry['name']}: {ex}", flush=True)
            _upload_batch_summary_if_present(client, base_folder_id, local_root)

    raw_status_cb({"series_idx": len(targets), "series_total": len(targets), "series": "", "stage": "done", "order": order})
    summary = {
        "order": order,
        "stages": last_stages,
        "series": combined_series,
        "warnings": combined_warnings,
        "elapsed_s": time.monotonic() - t0,
    }
    try:
        import batch_runner as _br
        _br._print_batch_summary(summary)
    except Exception:
        pass
    return summary


def run_remote_batch(cfg):
    """Execute Suba Batch Mode inside the remote Colab VM."""
    cfg = dict(cfg or {})
    if cfg.get("community_preset"):
        cfg["OUTPUT_FORMAT"] = "softsub"
        cfg["SOFTSUB_CODEC"] = "srt"
        cfg["ENABLE_FUNASR_VERIFY"] = True
        cfg["OUTPUT_720P"] = False
        cfg["BLUR_MODE"] = "none"
        cfg["KEEP_PER_EPISODE_MKV"] = False
    if cfg.get("structured_telemetry"):
        os.environ["SUBA_STRUCTURED_TELEMETRY"] = "1"
    os.environ["SUBA_CLI_MODE"] = "1"
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("PYTHONWARNINGS", "ignore::SyntaxWarning")
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    verbose = bool(cfg.get("verbose", False))
    os.environ["SUBA_VERBOSE"] = "1" if verbose else "0"
    live_progress = bool(cfg.get("live_progress", False)) and not verbose
    os.environ["SUBA_LIVE_PROGRESS"] = "1" if live_progress else "0"

    secrets_path = cfg.get("secrets_path", DEFAULT_SECRETS_PATH)
    loaded = load_and_delete_secrets_file(secrets_path)
    if loaded:
        print(f"[cli-secrets] dimuat {len(loaded)} key dari file sementara (file dihapus)", flush=True)

    repo_dir = cfg.get("repo_dir", DEFAULT_REPO_DIR)
    src_dir = os.path.join(repo_dir, "notebook", "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    if cfg.get("drive_mode") in ("rclone", "drive_api"):
        return _run_remote_batch_drive_api(cfg, repo_dir, src_dir)

    ns = _init_colab_ns(cfg, repo_dir, src_dir)
    default_iv = 1.0 if live_progress else 15.0
    progress_cb, status_cb = make_cli_progress_printer(
        interval_s=float(cfg.get("progress_interval_s", default_iv)),
        live_progress=live_progress,
    )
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
