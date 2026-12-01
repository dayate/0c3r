import json
import os
import shutil
import subprocess


def probe(path):
    """Baca (durasi_detik, lebar, tinggi) stream video pertama via ffprobe."""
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
    """True jika GPU NVIDIA tersedia dan ffmpeg mendukung h264_nvenc."""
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
    """Lebar, tinggi frame asli yang dikeluarkan ffmpeg rawvideo (cached)."""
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


def resolve_video_path(vid_path):
    """Pakai salinan lokal di LOCAL_DIR/episodes kalau ada (hindari FUSE Drive)."""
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
    """Direktori scratch cepat di disk lokal (LOCAL_DIR, fallback WORK_DIR)."""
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

