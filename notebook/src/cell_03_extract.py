import glob, json, os, re, shutil, subprocess, time

from tqdm import tqdm

if "dlog" not in globals():
    def dlog(msg):
        return None

LOCAL_DIR = globals().get("LOCAL_DIR", "/content/suba_local")

# @include srt_utils.py
# @include media.py
# @include fingerprints.py

LOCAL_EPISODES_DIR = local_episodes_dir()
_ocr_fingerprint = ocr_fingerprint
_whisper_fingerprint = whisper_fingerprint


def local_episode_path(vid_path):
    return os.path.join(local_episodes_dir(), os.path.basename(vid_path))


def copy_episode_to_local(vid_path):
    dst = local_episode_path(vid_path)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(vid_path):
            return dst
    except OSError:
        pass
    shutil.copyfile(vid_path, dst)
    return dst


def _extract_skip_meta(stem):
    ep_json = os.path.join(PER_EP_DIR, f"{stem}_ocr.json")
    if not os.path.exists(ep_json):
        return False, None
    try:
        with open(ep_json, encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return False, None
    if payload.get("fingerprint") != _ocr_fingerprint():
        return False, None
    if globals().get("WHISPER_ENABLED", False):
        ok = bool(payload.get("whisper_applied")) and payload.get("whisper_fingerprint") == _whisper_fingerprint()
        return ok, (payload if ok else None)
    return True, payload


def _extract_skip(stem):
    return _extract_skip_meta(stem)[0]


def _quick_video_dur(vid_path):
    stem = os.path.splitext(os.path.basename(vid_path))[0]
    ep_json = os.path.join(PER_EP_DIR, f"{stem}_ocr.json")
    if os.path.exists(ep_json):
        try:
            with open(ep_json, encoding="utf-8") as f:
                payload = json.load(f)
            dur = float(payload.get("duration") or 0.0)
            if dur > 0.0:
                return dur
        except Exception:
            pass
    return probe(vid_path)[0]


def extract_episode(vid_path, i=None, total=None, bar=None):
    stem = os.path.splitext(os.path.basename(vid_path))[0]
    tag = f"{i}/{total} " if i is not None else ""
    skip, payload = _extract_skip_meta(stem)
    if skip:
        dur = float((payload or {}).get("duration") or 0.0)
        vw = int((payload or {}).get("width") or 0)
        vh = int((payload or {}).get("height") or 0)
        if dur <= 0.0 or vw <= 0 or vh <= 0:
            dur, vw, vh = probe(vid_path)
        dlog(f"[extract] {tag}{stem}: skip (ocr+whisper ada, config sama)")
        if bar is not None:
            bar.set_postfix_str(f"{stem} skip", refresh=False)
        return vid_path, dur, vw, vh
    dur, vw, vh = probe(vid_path)
    local_vid = copy_episode_to_local(vid_path)
    dlog(f"  [extract] {tag}{stem} | {dur:.1f}s {vw}x{vh}")
    if bar is not None:
        bar.set_postfix_str(f"{stem} {dur:.0f}s {vw}x{vh}", refresh=False)
    return local_vid, dur, vw, vh


if MAX_EPISODES != 0 and callable(globals().get("ensure_series_on_progress")):
    ensure_series_on_progress("extract")

EPISODES_DIR = resolve_existing_path(EPISODES_DIR)
videos = list_episode_videos(EPISODES_DIR, MAX_EPISODES)
_ext_note = ""
if MAX_EPISODES > 0 and not videos:
    if not os.path.isdir(EPISODES_DIR):
        _in_root = resolve_existing_path(os.path.join(str(globals().get("DUANJU_ROOT") or ""), "input"))
        _sug = []
        if _in_root and os.path.isdir(_in_root):
            try:
                _sug = sorted(d for d in os.listdir(_in_root) if not d.startswith("."))[:8]
            except OSError:
                pass
        _diag = "folder tidak ada" + (f"; tersedia di input/: {_sug}" if _sug else "")
    else:
        try:
            _isi = sorted(n for n in os.listdir(EPISODES_DIR) if not n.startswith("."))[:8]
        except OSError:
            _isi = []
        _diag = f"isi folder: {_isi}" if _isi else "folder kosong"
    dlog(f"  [extract] PERINGATAN: 0 video di {EPISODES_DIR} ({_diag})")
    _ext_note = f" | PERINGATAN: 0 video di {EPISODES_DIR} ({_diag})"
if MAX_EPISODES > 0 and globals().get("AUTO_DRAMA_CONTEXT", True) and callable(globals().get("refresh_drama_context")):
    _prev_ep_dir = EPISODES_DIR
    refresh_drama_context(auto_extract=True)
    if os.path.abspath(EPISODES_DIR) != os.path.abspath(_prev_ep_dir):
        EPISODES_DIR = resolve_existing_path(EPISODES_DIR)
        videos = list_episode_videos(EPISODES_DIR, MAX_EPISODES)
if MAX_EPISODES > 0 and "preflight" in globals():
    _total_dur = sum(_quick_video_dur(v) for v in videos)
    preflight(total_durasi_video_detik=_total_dur)
dlog(f"[extract] {len(videos)} episode (maks {MAX_EPISODES})")

_t_ext0 = time.time()
_ext_bar = tqdm(videos, desc="[extract]", total=len(videos), mininterval=1.0)
for i, vid_path in enumerate(_ext_bar, 1):
    _ext_bar.set_postfix_str(os.path.basename(vid_path), refresh=False)
    extract_episode(vid_path, i, len(videos), bar=_ext_bar)

_dt_ext = time.time() - _t_ext0
if "STAGE_TIMES" in globals():
    STAGE_TIMES["extract"] = _dt_ext
print(f"[extract] selesai: {len(videos)} episode, {_dt_ext:.1f} dtk{_ext_note}", flush=True)
