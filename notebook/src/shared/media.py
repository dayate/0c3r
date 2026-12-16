import hashlib
import json
import os
import re
import shutil
import subprocess


def probe(path):
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height:format=duration", "-of", "json", path],
        capture_output=True, text=True)
    try:
        info = json.loads(r.stdout)
        st = info.get("streams") or [{}]
        return (float(info.get("format", {}).get("duration", 0.0)),
                int(st[0].get("width", 0)), int(st[0].get("height", 0)))
    except Exception:
        return 0.0, 0, 0


def has_nvenc():
    if not shutil.which("nvidia-smi"):
        return False
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
        if r.returncode != 0 or "GPU" not in r.stdout:
            return False
        enc = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                             capture_output=True, text=True).stdout
        return "h264_nvenc" in enc
    except Exception:
        return False


_SHAPE_CACHE = {}


def _frame_shape(vid_path):
    if vid_path in _SHAPE_CACHE:
        return _SHAPE_CACHE[vid_path]
    _, w, h = probe(vid_path)
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", vid_path, "-frames:v", "1",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                       capture_output=True)
    n = len(r.stdout)
    if w and h and w * h * 3 == n:
        shape = (w, h)
    elif w and h and h * w * 3 == n:
        shape = (h, w)
    else:
        raise RuntimeError(f"ukuran frame tidak dikenali ({n} bytes): {vid_path}")
    _SHAPE_CACHE[vid_path] = shape
    return shape


def series_local_slug(drama_name):
    """Build deterministic filesystem-safe slug for per-series local disk isolation."""
    name = str(drama_name or "").strip()
    if not name:
        return ""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")[:48] or "series"
    digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
    return f"{safe}_{digest}"


def local_episodes_dir(local_dir=None, drama_name=None):
    """Return isolated local episodes directory per series (flat when DRAMA_NAME is empty)."""
    ld = local_dir if local_dir is not None else globals().get("LOCAL_DIR", "/content/suba_local")
    dn = drama_name if drama_name is not None else globals().get("DRAMA_NAME", "")
    slug = series_local_slug(dn)
    return os.path.join(ld, "episodes", slug) if slug else os.path.join(ld, "episodes")


def cleanup_local_episodes(local_dir=None, drama_name=None):
    """Remove only the isolated local episode cache for a given series."""
    ld = local_dir if local_dir is not None else globals().get("LOCAL_DIR", "/content/suba_local")
    dn = drama_name if drama_name is not None else globals().get("DRAMA_NAME", "")
    slug = series_local_slug(dn)
    if not ld or not slug:
        return False, 0
    parent = os.path.abspath(os.path.join(ld, "episodes"))
    target = os.path.abspath(os.path.join(parent, slug))
    if os.path.dirname(target) != parent or not os.path.isdir(target):
        return False, 0
    freed = 0
    for root, _dirs, files in os.walk(target):
        for fn in files:
            try:
                freed += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    shutil.rmtree(target, ignore_errors=True)
    return (not os.path.exists(target)), freed


def resolve_video_path(vid_path):
    fn = globals().get("local_episode_path")
    if callable(fn):
        try:
            cand = fn(vid_path)
            if cand and os.path.exists(cand):
                return cand
        except Exception:
            pass
    return vid_path


def scratch_dir(*parts):
    local_base = globals().get("LOCAL_DIR")
    work_base = globals().get("WORK_DIR") or "."
    for base in (local_base, work_base):
        if not base:
            continue
        target = os.path.join(base, *parts) if parts else base
        try:
            os.makedirs(target, exist_ok=True)
            return target
        except OSError:
            continue
    return work_base
