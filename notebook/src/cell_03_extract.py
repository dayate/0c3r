"""Cell 4 — Extract Info & Copy ke Disk Lokal (tanpa tulis frame JPG).

Cell OCR sekarang membaca frame langsung via pipe rawvideo ffmpeg (E4), jadi
tahap Extract hanya memeriksa info video (durasi, resolusi) dan menyalin
episode ke LOCAL_DIR/episodes/ (FUSE Drive lambat untuk decode berulang).
"""
import glob, json, os, re, shutil, subprocess, time

from tqdm.auto import tqdm

if "dlog" not in globals():
    def dlog(msg):
        return None

LOCAL_DIR = globals().get("LOCAL_DIR", "/content/suba_local")
LOCAL_EPISODES_DIR = os.path.join(LOCAL_DIR, "episodes")

# @include srt_utils.py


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


def local_episode_path(vid_path):
    """Path salinan lokal episode di LOCAL_DIR/episodes/."""
    return os.path.join(LOCAL_EPISODES_DIR, os.path.basename(vid_path))


def copy_episode_to_local(vid_path):
    """Copy episode ke disk lokal (sekali; skip kalau sudah ada ukuran sama)."""
    os.makedirs(LOCAL_EPISODES_DIR, exist_ok=True)
    dst = local_episode_path(vid_path)
    try:
        if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(vid_path):
            return dst
    except OSError:
        pass
    shutil.copyfile(vid_path, dst)
    return dst


def _ocr_fingerprint():
    return {"profile": globals().get("PROFILE", "colab"),
            "ocr": globals().get("OCR_ENGINE", "rapidocr3-gpu"),
            "fps": FPS, "roi": list(ROI), "min_conf": MIN_CONF, "upscale": UPSCALE,
            "max_width": MAX_WIDTH, "gate": TEXT_GATE, "gate_min": TEXT_GATE_MIN_BRIGHT,
            "dedupe": float(globals().get("FRAME_DEDUPE_THRESHOLD", 2.0)),
            "batch": BATCH_SIZE}


def _whisper_fingerprint():
    return {
        "profile": globals().get("PROFILE", "colab"),
        "model": WHISPER_MODEL,
        "lang": WHISPER_LANG,
        "vad_mode": "per-chunk",
        "condition_on_previous_text": False,
        "temperature": globals().get("WHISPER_TEMPERATURES", [0.0, 0.2, 0.4]),
        "beam_size": WHISPER_BEAM,
        "word_timestamps": True,
        "no_speech_max": globals().get("NO_SPEECH_MAX", 0.5),
        "drop_repeat_asr": globals().get("DROP_REPEAT_ASR", 3),
        "drop_failed_asr": 1,
        "chunk_seconds": CHUNK_SECONDS,
        "rescan_step": RESCAN_STEP,
        "rescan_pad": RESCAN_PAD,
        "rescan_upscale": RESCAN_UPSCALE,
        "rescan_min_dur": RESCAN_MIN_DUR,
        "credit_filter": 1,
    }


def _extract_skip(stem):
    ep_json = os.path.join(PER_EP_DIR, f"{stem}_ocr.json")
    if not os.path.exists(ep_json):
        return False
    try:
        with open(ep_json, encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return False
    if payload.get("fingerprint") != _ocr_fingerprint():
        return False
    return bool(payload.get("whisper_applied")) and \
        payload.get("whisper_fingerprint") == _whisper_fingerprint()


def extract_episode(vid_path, i=None, total=None, bar=None):
    """Baca info video (durasi, resolusi) + copy ke disk lokal bila perlu."""
    stem = os.path.splitext(os.path.basename(vid_path))[0]
    tag = f"{i}/{total} " if i is not None else ""
    dur, vw, vh = probe(vid_path)
    if _extract_skip(stem):
        dlog(f"[extract] {tag}{stem}: skip (ocr+whisper ada, config sama)")
        if bar is not None:
            bar.set_postfix_str(f"{stem} skip")
        return vid_path, dur, vw, vh
    local_vid = copy_episode_to_local(vid_path)
    dlog(f"  [extract] {tag}{stem} | {dur:.1f}s {vw}x{vh}")
    if bar is not None:
        bar.set_postfix_str(f"{stem} {dur:.0f}s {vw}x{vh}")
    return local_vid, dur, vw, vh


# ========================= tahap 1: Extract (probe + copy lokal) =========================
exts = (".mp4", ".mkv", ".webm", ".mov", ".avi")
videos = sorted([p for p in glob.glob(os.path.join(EPISODES_DIR, "*")) if p.lower().endswith(exts)],
                key=natural_key)[:MAX_EPISODES]
if MAX_EPISODES > 0 and "preflight" in globals():
    _total_dur = sum(probe(v)[0] for v in videos)
    preflight(total_durasi_video_detik=_total_dur)
dlog(f"[extract] {len(videos)} episode (maks {MAX_EPISODES})")

_t_ext0 = time.time()
_ext_bar = tqdm(videos, desc="[extract]", total=len(videos))
for i, vid_path in enumerate(_ext_bar, 1):
    _ext_bar.set_postfix_str(os.path.basename(vid_path))
    extract_episode(vid_path, i, len(videos), bar=_ext_bar)

_dt_ext = time.time() - _t_ext0
if "STAGE_TIMES" in globals():
    STAGE_TIMES["extract"] = _dt_ext
print(f"[extract] selesai: {len(videos)} episode, {_dt_ext:.1f} dtk", flush=True)
