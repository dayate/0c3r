import argparse
import difflib
import glob
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor

from tqdm.auto import tqdm

sys.stdout.reconfigure(encoding="utf-8")

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_SHARED_PARENT = os.path.join(BASE_DIR, "notebook", "src")
if _SHARED_PARENT not in sys.path:
    sys.path.insert(0, _SHARED_PARENT)

from shared.srt_utils import (
    natural_key, fmt_srt_time, write_srt, write_json_atomic,
    list_files_by_suffix, list_episode_videos, resolve_existing_path,
)
from shared.validate import (
    has_mandarin, _wrap_text, _is_credit_line, _wrap_field, _split_segment,
    normalize_segments, validate_segments, assert_valid_segments, collect_non_mandarin,
)
from shared.namecard import is_name_card as _shared_is_name_card
from shared.zh_norm import to_simplified, clean_zh_for_match, zh_match_score
from shared.drama_context import (
    load_or_build_drama_context, build_whisper_initial_prompt,
    build_translate_system_prompt, is_whisper_prompt_leak,
)
from shared.multisub import (
    cluster_frame_detections, track_chunk_clusters, classify_episode_tracks,
    detect_dialog_band, clean_dialog_ocr_text, is_drop_translation,
    is_llm_meta_comment, is_unverified_single_char_noise,
    merge_consecutive_duplicate_id, build_ass_content,
    can_drop_source_zh, is_latin_ocr_noise, detect_batch_alignment_shift,
)
from shared.media import (
    uniform_audio_args, probe_streams, stream_sig, softsub_video_sig, plan_softsub_merge,
    pick_merge_target_sig, normalize_video_for_merge,
    probe_exact_duration, find_noto_sans_fonts,
    build_ffmetadata_chapters, mux_softsub_mkv,
)
INPUT_DIR = os.path.join(BASE_DIR, "input")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
PER_EP_DIR = os.path.join(OUTPUT_DIR, "per_episode")
HARDSUB_DIR = os.path.join(OUTPUT_DIR, "hardsub")
MERGED_DIR = os.path.join(OUTPUT_DIR, "merged")
WORK_DIR = os.path.join(BASE_DIR, "work")
FRAME_DIR = os.path.join(WORK_DIR, "frames")
CHUNK_DIR = os.path.join(WORK_DIR, "chunks")
CACHE_DIR = os.path.join(WORK_DIR, "cache")
TR_CACHE_PATH = os.path.join(OUTPUT_DIR, "translation_cache.json")
LOG_FILE = os.path.join(BASE_DIR, "log.txt")


def _set_io_dirs(input_dir, output_dir, work_dir=None):
    global INPUT_DIR, OUTPUT_DIR, PER_EP_DIR, HARDSUB_DIR, MERGED_DIR, WORK_DIR, \
        FRAME_DIR, CHUNK_DIR, CACHE_DIR, TR_CACHE_PATH
    INPUT_DIR = resolve_existing_path(input_dir)
    OUTPUT_DIR = output_dir
    PER_EP_DIR = os.path.join(OUTPUT_DIR, "per_episode")
    HARDSUB_DIR = os.path.join(OUTPUT_DIR, "hardsub")
    MERGED_DIR = os.path.join(OUTPUT_DIR, "merged")
    TR_CACHE_PATH = os.path.join(OUTPUT_DIR, "translation_cache.json")
    if work_dir is not None:
        WORK_DIR = work_dir
        FRAME_DIR = os.path.join(WORK_DIR, "frames")
        CHUNK_DIR = os.path.join(WORK_DIR, "chunks")
        CACHE_DIR = os.path.join(WORK_DIR, "cache")


def _load_config():
    p = os.path.join(BASE_DIR, "suba_config.json")
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


CFG = _load_config()
CHUNK_SECONDS = int(CFG.get("MAX_CHUNK_DURATION") or CFG.get("CHUNK_SECONDS") or 600)
MAX_EPISODES = int(CFG.get("MAX_EPISODES") or 0)

def load_profiles():
    import yaml
    with open(os.path.join(BASE_DIR, "profiles.yaml"), encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    defaults = data.get("defaults") or {}
    out = {}
    for name, prof in (data.get("profiles") or {}).items():
        merged = dict(defaults)
        merged.update(prof or {})
        out[name] = merged
    return out


def apply_profile(name):
    global PROFILE, FPS, ROI, MIN_CONF, UPSCALE, MAX_WIDTH, BATCH_SIZE, MIN_DUR
    global WHISPER_MODEL, WHISPER_BEAM, BLUR_MODE, BLUR_RADIUS, BLUR_TIME_PAD, ALWAYS_BLUR
    global OCR_ENGINE, CRF
    profiles = load_profiles()
    if name not in profiles:
        raise ValueError(
            f"profil '{name}' tidak ada di profiles.yaml "
            f"(ada: {', '.join(sorted(profiles))})")
    p = profiles[name]
    PROFILE = name
    OCR_ENGINE = p.get("ocr_engine") or "rapidocr1-cpu"
    FPS = float(CFG.get("FPS") or p.get("fps") or 0.5)
    ROI = tuple(p.get("roi") or (0.05, 0.62, 0.95, 0.93))
    MIN_CONF = float(CFG.get("MIN_CONF") or p.get("min_conf") or 0.65)
    UPSCALE = int(CFG.get("UPSCALE") or p.get("upscale") or 2)
    MAX_WIDTH = int(CFG.get("MAX_WIDTH") or p.get("max_width") or 1080)
    BATCH_SIZE = int(CFG.get("BATCH_SIZE") or p.get("batch_size") or 8)
    MIN_DUR = float(CFG.get("MIN_DUR") or p.get("min_dur") or 0.35)
    WHISPER_MODEL = CFG.get("WHISPER_MODEL") or p.get("whisper_model") or "small"
    WHISPER_BEAM = int(CFG.get("WHISPER_BEAM") or p.get("whisper_beam") or 1)
    BLUR_MODE = CFG.get("BLUR_MODE") or p.get("blur_mode") or "none"
    BLUR_RADIUS = int(CFG.get("BLUR_RADIUS") or p.get("blur_radius") or 20)
    BLUR_TIME_PAD = float(CFG.get("BLUR_TIME_PAD") or p.get("blur_time_pad") or 0.4)
    ALWAYS_BLUR = bool(CFG.get("ALWAYS_BLUR", p.get("always_blur", True)))
    CRF = int(CFG.get("CRF") or p.get("crf") or 23)


PROFILE = CFG.get("profile") or "pc"
OCR_ENGINE = "rapidocr1-cpu"
FPS = float(CFG.get("FPS") or 0.5)
ROI = (0.05, 0.62, 0.95, 0.93)
MIN_CONF = 0.65
UPSCALE = 2
MAX_WIDTH = 1080
BATCH_SIZE = 8
MIN_DUR = 0.35
WHISPER_MODEL = CFG.get("WHISPER_MODEL") or "small"
WHISPER_BEAM = int(CFG.get("WHISPER_BEAM") or 1)
BLUR_MODE = "none"
BLUR_RADIUS = 20
BLUR_TIME_PAD = 0.4
CRF = int(CFG.get("CRF") or 23)
ALWAYS_BLUR = True
OUTPUT_720P = False
DYNAMIC_MAX_BOX = 8
try:
    apply_profile(PROFILE)
except Exception:
    PROFILE = "pc"

WHISPER_LANG = "zh"
WHISPER_MAX_SHIFT = 1.5

RESCAN_STEP = 0.25
RESCAN_PAD = 0.2
RESCAN_UPSCALE = 4
RESCAN_MIN_DUR = 0.2
WHISPER_TEMPERATURES = [0.0, 0.2, 0.4]
NO_SPEECH_MAX = 0.5
DROP_REPEAT_ASR = 3

TEXT_GATE = True
TEXT_GATE_MIN_BRIGHT = 0.05
FRAME_DEDUPE_THRESHOLD = 2.0
PASSTHROUGH_MIN_LEN = 5
TRANSLATE_BISECT_MIN = 10
DRAMA_CONTEXT = {}
MULTI_SUBTITLE = False
NAMECARD_MODE = "drop"
SUB_POS_MODE = "below_zh"
LLAMA_CHUNK = 25
DIALOG_BAND = None
OVERLAY_ROI = (0.05, 0.15, 0.95, 0.55)
OVERLAY_MAX_EPS = 3

BLUR_PAD_X = 0.02
BLUR_PAD_Y = 0.012
PROGRESS_PCT = 10
FONT_NAME = "Arial"

CF_ACCOUNT_ID = (os.environ.get("CF_ACCOUNT_ID") or "").strip()
CF_API_URL = (
    f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/v1/chat/completions"
    if CF_ACCOUNT_ID else ""
)
CF_MODELS = [
    "@cf/aisingapore/gemma-sea-lion-v4-27b-it",
    "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
]
LLAMA_MODEL = CF_MODELS[0]
LLAMA_MAX_TOKENS = 4096
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
GEMINI_MODELS = [
    "gemini-3.1-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-3.8-flash",
]
TIPROUTER_URL = "https://api.ciprouter.com/v1/chat/completions"
STEP_MODEL = "step-3.7-flash"
TRANSLATE_CHUNK = 300
TRANSLATE_TIMEOUT = 60
TRANSLATE_RETRY_DELAY = 8
GLOSSARY_FILE = os.path.join(BASE_DIR, "glossary", "default.yaml")
_DEFAULT_ROLE_WORDS = ("总裁", "董事长", "总经理", "副总裁", "集团", "董事", "总裁夫人")


def load_glossary(path=None):
    p = path or GLOSSARY_FILE
    if p and not os.path.isabs(p):
        p = os.path.join(BASE_DIR, p)
    if p and os.path.exists(p):
        import yaml
        with open(p, encoding="utf-8") as f:
            g = yaml.safe_load(f) or {}
        return (dict(g.get("names") or {}),
                dict(g.get("overrides") or {}),
                tuple(g.get("role_words") or _DEFAULT_ROLE_WORDS))
    return {}, {}, _DEFAULT_ROLE_WORDS


GLOSSARY_NAMES, NAME_OVERRIDES, ROLE_WORDS = load_glossary(GLOSSARY_FILE)
try:
    import hashlib as _hl
    with open(GLOSSARY_FILE, "rb") as _gf:
        GLOSSARY_HASH = _hl.sha256(_gf.read()).hexdigest()[:16]
except Exception:
    GLOSSARY_HASH = "default"

MAX_OUTPUT_MB = 0

log = logging.getLogger("suba")


_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def strip_ansi(text):
    return _ANSI_RE.sub("", text)


class _CleanFileHandler(logging.FileHandler):
    def emit(self, record):
        msg = self.format(record)
        try:
            self.stream.write(strip_ansi(msg) + self.terminator)
            self.flush()
        except Exception:
            self.handleError(record)


def setup_logging():
    for d in (INPUT_DIR, PER_EP_DIR, HARDSUB_DIR, MERGED_DIR, FRAME_DIR, CHUNK_DIR, CACHE_DIR):
        os.makedirs(d, exist_ok=True)
    fmt = logging.Formatter("[%(asctime)s] %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fh = _CleanFileHandler(LOG_FILE, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    sh.setLevel(logging.WARNING)
    log.addHandler(fh)
    log.addHandler(sh)
    logging.getLogger("RapidOCR").setLevel(logging.ERROR)


def is_name_card(text, bbox=None, **kw):
    kw.setdefault("role_words", globals().get("ROLE_WORDS", ()))
    return _shared_is_name_card(text, bbox, **kw)


def drop_name_cards(segs):
    kept, dropped = [], 0
    for s in segs:
        if is_name_card(s):
            dropped += 1
            continue
        kept.append(s)
    return kept, dropped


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
        log.warning("ffprobe gagal baca %s: %s", path, (r.stderr or "").strip()[:200])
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


_engine = None


def _silence_rapidocr():
    _lg = logging.getLogger("RapidOCR")
    _lg.setLevel(logging.ERROR)
    for _h in _lg.handlers:
        try:
            _h.setLevel(logging.ERROR)
        except Exception:
            pass


def get_engine():
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _engine = RapidOCR()
        _silence_rapidocr()
    return _engine


def fingerprint():
    return {"profile": PROFILE, "ocr": OCR_ENGINE,
            "fps": FPS, "roi": list(ROI), "min_conf": MIN_CONF, "upscale": UPSCALE,
            "max_width": MAX_WIDTH, "gate": TEXT_GATE, "gate_min": TEXT_GATE_MIN_BRIGHT,
            "dedupe": float(globals().get("FRAME_DEDUPE_THRESHOLD", 2.0)),
            "batch": BATCH_SIZE,
            "multi_subtitle": bool(globals().get("MULTI_SUBTITLE", False)),
            "namecard_mode": str(globals().get("NAMECARD_MODE", "drop")),
            "dialog_band": list(globals().get("DIALOG_BAND")) if globals().get("DIALOG_BAND") else None,
            "overlay_roi": list(globals().get("OVERLAY_ROI")) if globals().get("OVERLAY_ROI") else None,
            "dialog_band_strict": 2}


_SHAPE_CACHE = {}


def _frame_shape(vid_path):
    cached = _SHAPE_CACHE.get(vid_path)
    if cached:
        return cached
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", vid_path, "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        capture_output=True)
    n = len(r.stdout)
    _, w, h = probe(vid_path)
    if w and h and w * h * 3 == n:
        shape = (w, h)
    elif w and h and h * w * 3 == n:
        shape = (h, w)
    else:
        raise RuntimeError(f"ukuran frame tidak dikenali ({n} bytes): {vid_path}")
    _SHAPE_CACHE[vid_path] = shape
    return shape


def grab_frame(vid_path, t):
    import numpy as np

    w, h = _frame_shape(vid_path)
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", vid_path,
                        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "pipe:1"], capture_output=True)
    if len(r.stdout) < w * h * 3:
        return None
    return np.frombuffer(r.stdout[:w * h * 3], np.uint8).reshape(h, w, 3)


def load_crop(frame, do_upscale=True):
    import numpy as np
    from PIL import Image

    img = Image.fromarray(frame)
    w, h = img.size
    if MAX_WIDTH and w > MAX_WIDTH:
        img = img.resize((MAX_WIDTH, int(h * MAX_WIDTH / w)), Image.LANCZOS)
        w, h = img.size
    crop = img.crop((int(w * ROI[0]), int(h * ROI[1]), int(w * ROI[2]), int(h * ROI[3])))
    cw, ch = crop.size

    a = np.asarray(crop, dtype=np.uint8)
    gate = True
    if TEXT_GATE:
        mx = a.max(axis=2)
        mn = a.min(axis=2)
        bright = ((mx > 235) & ((mx - mn) < 40)).mean() * 100
        gate = bool(bright >= TEXT_GATE_MIN_BRIGHT)

    if do_upscale and gate and UPSCALE > 1:
        arr = np.asarray(crop.resize((cw * UPSCALE, ch * UPSCALE), Image.LANCZOS))
    else:
        arr = a
    return arr, w, h, cw, ch, gate


def _bbox(quads, up, cw, ch):
    xs = [float(p[0]) / up for q in quads for p in q]
    ys = [float(p[1]) / up for q in quads for p in q]
    x0 = ROI[0] + (min(xs) / cw) * (ROI[2] - ROI[0])
    x1 = ROI[0] + (max(xs) / cw) * (ROI[2] - ROI[0])
    y0 = ROI[1] + (min(ys) / ch) * (ROI[3] - ROI[1])
    y1 = ROI[1] + (max(ys) / ch) * (ROI[3] - ROI[1])
    clamp = lambda v: round(min(1.0, max(0.0, v)), 4)
    return [clamp(x0), clamp(y0), clamp(x1), clamp(y1)]


def ocr_batch(engine, frames):
    results = [("", None)] * len(frames)
    metas, crops = [], []
    for i, (arr, cw, ch) in enumerate(frames):
        boxes, _ = engine.text_detector(arr)
        if boxes is None or len(boxes) < 1:
            continue
        boxes = engine.sorted_boxes(boxes)
        cl = engine.get_crop_img_list(arr, boxes)
        metas.append((i, len(crops), len(cl), boxes))
        crops.extend(cl)

    if not crops:
        return results

    rec, _ = engine.text_recognizer(crops)
    for i, base, n, boxes in metas:
        texts, quads = [], []
        for k in range(n):
            txt = str(rec[base + k][0]).strip()
            if txt and float(rec[base + k][1]) >= MIN_CONF:
                texts.append(txt)
                quads.append(boxes[k])
        if texts:
            results[i] = (" ".join(texts), _bbox(quads, UPSCALE, frames[i][1], frames[i][2]))
    return results


def ocr_batch_clusters(engine, frames):
    results = [[] for _ in frames]
    metas, crops = [], []
    for i, (arr, cw, ch) in enumerate(frames):
        boxes, _ = engine.text_detector(arr)
        if boxes is None or len(boxes) < 1:
            continue
        boxes = engine.sorted_boxes(boxes)
        cl = engine.get_crop_img_list(arr, boxes)
        metas.append((i, len(crops), len(cl), boxes))
        crops.extend(cl)

    if not crops:
        return results

    rec, _ = engine.text_recognizer(crops)
    nc_mode = globals().get("NAMECARD_MODE", "overlay")
    rwords = globals().get("ROLE_WORDS", ())
    for i, base, n, boxes in metas:
        txts = [str(rec[base + k][0]).strip() for k in range(n)]
        scores = [float(rec[base + k][1]) for k in range(n)]
        results[i] = cluster_frame_detections(
            txts, scores, boxes, UPSCALE, frames[i][1], frames[i][2], ROI,
            min_conf=MIN_CONF, namecard_mode=nc_mode, role_words=rwords,
        )
    return results


def _frame_sig(arr):
    return arr[::16, ::16].tobytes()


def ocr_chunk(vid_path, start, dur, out_json):
    import numpy as np

    w, h = _frame_shape(vid_path)
    nbytes = w * h * 3
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
           "-i", vid_path, "-vf", f"fps={FPS}", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "pipe:1"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    engine = get_engine()
    multi = bool(globals().get("MULTI_SUBTITLE", True))
    parsed = []
    buf = []
    prev_sig, prev_out = None, []
    nframes = 0
    t_read = 0.0
    t_loop = time.time()

    def flush():
        nonlocal prev_out
        if not buf:
            return
        outs = (ocr_batch_clusters(engine, [(b[0], b[1], b[2]) for b in buf])
                if any(b[5] for b in buf) else [[] for _ in buf])
        for (_arr, _cw, _ch, fw, fh, gate), clusters in zip(buf, outs):
            out = list(clusters) if gate else []
            parsed.append(out)
            prev_out = out
        buf.clear()

    try:
        while True:
            t0 = time.time()
            raw = p.stdout.read(nbytes)
            t_read += time.time() - t0
            if len(raw) < nbytes:
                break
            nframes += 1
            arr, fw, fh, cw, ch, gate = load_crop(
                np.frombuffer(raw, np.uint8).reshape(h, w, 3), do_upscale=False)
            sig = _frame_sig(arr)
            if prev_sig is not None and sig == prev_sig:
                flush()
                parsed.append(list(prev_out) if gate else [])
                continue
            prev_sig = sig
            if gate and UPSCALE > 1:
                from PIL import Image as _I_lp
                arr = np.asarray(_I_lp.fromarray(arr).resize((cw * UPSCALE, ch * UPSCALE), _I_lp.LANCZOS))
            buf.append((arr, cw, ch, fw, fh, gate))
            if len(buf) >= BATCH_SIZE:
                flush()
        flush()
    finally:
        p.stdout.close()
        rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg decode gagal: {os.path.basename(vid_path)} "
                           f"chunk {start:.0f}s")
    t_extract = t_read
    t_ocr = time.time() - t_loop - t_read

    segs = track_chunk_clusters(parsed, start, dur, FPS, MIN_DUR)

    write_json_atomic(out_json, {"start": start, "end": start + dur, "frames": nframes,
                                 "fingerprint": fingerprint(), "segments": segs})
    log.info("[ocr] chunk %s..%ss frames=%d berteks=%d segmen=%d decode=%.1fs ocr=%.1fs",
             f"{start:.0f}", f"{start + dur:.0f}", nframes,
             sum(1 for p_ in parsed if p_), len(segs), t_extract, t_ocr)
    return segs, t_extract, t_ocr


def _merge_boxes(boxes):
    if not boxes:
        return None
    x0 = max(0.0, min(b[0] for b in boxes))
    y0 = max(0.0, min(b[1] for b in boxes))
    x1 = min(1.0, max(b[2] for b in boxes))
    y1 = min(1.0, max(b[3] for b in boxes))
    if x1 <= x0 or y1 <= y0:
        return None
    return [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]


def extract_segments(vid_path, dur):
    stem = os.path.splitext(os.path.basename(vid_path))[0]
    cdir = os.path.join(CHUNK_DIR, stem)
    os.makedirs(cdir, exist_ok=True)
    fp = fingerprint()
    segs, totals = [], {"extract": 0.0, "ocr": 0.0}

    starts = []
    s = 0.0
    while s < max(dur, 0.1):
        starts.append(s)
        s += CHUNK_SECONDS

    for start in starts:
        cend = min(start + CHUNK_SECONDS, dur if dur > 0 else start + CHUNK_SECONDS)
        cpath = os.path.join(cdir, f"chunk_{int(start):06d}.json")
        data = None
        if os.path.exists(cpath):
            try:
                with open(cpath, encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("fingerprint") != fp:
                    log.info("[ocr] chunk %s tidak cocok config, ulang", os.path.basename(cpath))
                    data = None
            except Exception:
                data = None
        if data is None:
            got, te, to = ocr_chunk(vid_path, start, cend - start, cpath)
            segs.extend(got)
            totals["extract"] += te
            totals["ocr"] += to
        else:
            log.info("[ocr] chunk %s sudah ada, dilewati", os.path.basename(cpath))
            segs.extend(data.get("segments", []))

    segs.sort(key=lambda x: x["start"])
    segs, trk_info = classify_episode_tracks(
        segs,
        dialog_band_override=DIALOG_BAND,
        multi_subtitle=bool(globals().get("MULTI_SUBTITLE", False)),
        namecard_mode=globals().get("NAMECARD_MODE", "drop"),
        ctx_names=GLOSSARY_NAMES,
        role_words=ROLE_WORDS,
    )
    log.info("[ocr] track_counts=%s bg_drop=%d", trk_info["counts"], trk_info["dropped_bg"])
    return segs, totals


_cpu_model = None


def _whisper_fingerprint():
    return {
        "profile": PROFILE,
        "model": WHISPER_MODEL,
        "lang": WHISPER_LANG,
        "vad_mode": "per-chunk",
        "condition_on_previous_text": False,
        "temperature": WHISPER_TEMPERATURES,
        "beam_size": WHISPER_BEAM,
        "word_timestamps": True,
        "no_speech_max": NO_SPEECH_MAX,
        "drop_repeat_asr": DROP_REPEAT_ASR,
        "drop_failed_asr": 1,
        "chunk_seconds": CHUNK_SECONDS,
        "rescan_step": RESCAN_STEP,
        "rescan_pad": RESCAN_PAD,
        "rescan_upscale": RESCAN_UPSCALE,
        "rescan_min_dur": RESCAN_MIN_DUR,
        "credit_filter": 1,
        "prompt_leak_filter": 1,
        "track_aware": 1,
    }


def _extract_audio(vid_path, wav_path):
    if os.path.exists(wav_path):
        return wav_path
    os.makedirs(os.path.dirname(wav_path), exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", vid_path, "-vn", "-ac", "1",
         "-ar", "16000", wav_path],
        check=True, capture_output=True)
    return wav_path


def _load_wav_array(path):
    import numpy as np

    with wave.open(path, "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if sampwidth == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"sampwidth WAV tidak didukung: {sampwidth}")
    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)
    return np.ascontiguousarray(audio, dtype=np.float32)


def _preload_cublas():
    try:
        import ctypes
        import glob as _glob
        import sysconfig
        base = sysconfig.get_paths().get("purelib", "")
        for pat in (os.path.join(base, "nvidia", "cublas", "lib", "libcublas.so.12"),
                    os.path.join(base, "nvidia", "cudnn", "lib", "libcudnn.so.9"),
                    "/usr/local/cuda/lib64/libcublas.so.12"):
            for path in _glob.glob(pat):
                try:
                    ctypes.CDLL(path)
                    return True
                except Exception:
                    continue
    except Exception:
        pass
    return False


def _get_model(force_cpu=False):
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    _preload_cublas()
    from faster_whisper import WhisperModel
    if force_cpu:
        log.info("[whisper] pakai CPU int8 (fallback libcublas)")
        return WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    try:
        import torch
        has_cuda = bool(torch.cuda.is_available())
    except Exception:
        has_cuda = False
    if has_cuda:
        return WhisperModel(WHISPER_MODEL, device="cuda", compute_type="float16")
    log.info("[whisper] GPU tidak tersedia, pakai CPU int8")
    return WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")


def _transcribe_intervals(model, audio, start):
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    opts = VadOptions(threshold=0.5, min_speech_duration_ms=0,
                      max_speech_duration_s=30, min_silence_duration_ms=160,
                      speech_pad_ms=400)
    speech = get_speech_timestamps(audio, vad_options=opts, sampling_rate=16000)
    out = []
    n_nospeech = 0
    _ctx = globals().get("DRAMA_CONTEXT") or {"names": globals().get("GLOSSARY_NAMES") or {}}
    init_prompt = build_whisper_initial_prompt(_ctx)
    for iv in speech:
        s0 = iv["start"] / 16000.0
        chunk = audio[iv["start"]:iv["end"]]
        segments, _info = model.transcribe(
            chunk, language=WHISPER_LANG, vad_filter=False,
            condition_on_previous_text=False, temperature=WHISPER_TEMPERATURES,
            beam_size=WHISPER_BEAM, word_timestamps=True,
            initial_prompt=(init_prompt or None))
        for seg in segments:
            nsp = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
            if nsp > NO_SPEECH_MAX:
                n_nospeech += 1
                continue
            seg_text = str(seg.text).strip()
            if is_whisper_prompt_leak(seg_text, _ctx):
                continue
            words = []
            for w in (seg.words or []):
                words.append({"start": round(start + s0 + float(w.start), 3),
                              "end": round(start + s0 + float(w.end), 3),
                              "word": str(w.word).strip()})
            out.append({
                "start": round(start + s0 + float(seg.start), 3),
                "end": round(start + s0 + float(seg.end), 3),
                "text": seg_text,
                "words": words,
                "avg_logprob": float(getattr(seg, "avg_logprob", 0.0) or 0.0),
                "no_speech_prob": nsp,
            })
    return out, n_nospeech


def _transcribe_chunk(model, wav_path, start, dur):
    global _cpu_model
    if _cpu_model is not None:
        model = _cpu_model
    tmp = wav_path + f".chunk{int(start)}.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
         "-i", wav_path, tmp],
        check=True, capture_output=True)
    try:
        audio = _load_wav_array(tmp)
        try:
            out, n_nospeech = _transcribe_intervals(model, audio, start)
        except RuntimeError as e:
            if "cublas" not in str(e).lower() and "libcublas" not in str(e).lower():
                raise
            log.warning("[whisper] libcublas.so.12 tidak ditemukan di GPU, "
                        "fallback ke CPU int8")
            _cpu_model = _get_model(force_cpu=True)
            out, n_nospeech = _transcribe_intervals(_cpu_model, audio, start)
        if n_nospeech:
            log.info("[whisper] chunk %.0fs: %d segmen dibuang "
                     "(no_speech_prob > %s)", start, n_nospeech, NO_SPEECH_MAX)
        return out
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _overlap(a_start, a_end, b_start, b_end):
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _similarity(a, b):
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def fuse_segments(ocr_segs, whisper_segs):
    fused = []
    used_whisper = set()
    stats = {"timing_fixed": 0, "whisper_only": 0, "conflict": 0, "ocr_only": 0}

    dialog_ocr = [o for o in ocr_segs if (o.get("track") or "dialog") == "dialog"]
    overlay_ocr = [o for o in ocr_segs if (o.get("track") or "dialog") != "dialog"]

    for o in dialog_ocr:
        o_start, o_end = float(o["start"]), float(o["end"])
        overlapping = []
        for wi, w in enumerate(whisper_segs):
            if _overlap(o_start, o_end, float(w["start"]), float(w["end"])) > 0:
                overlapping.append((wi, w))
        if not overlapping:
            if is_unverified_single_char_noise(o.get("text_zh", "")):
                continue
            fused.append({**o, "track": o.get("track") or "dialog", "source": "ocr",
                          "conflict": False, "timing_unverified": True})
            stats["ocr_only"] += 1
            continue
        for wi, _w in overlapping:
            used_whisper.add(wi)
        word_times = []
        whisper_texts = []
        for _wi, w in overlapping:
            whisper_texts.append(w.get("text", ""))
            for wd in (w.get("words") or []):
                if _overlap(o_start, o_end, wd["start"], wd["end"]) > 0:
                    word_times.append((wd["start"], wd["end"]))
        whisper_text = " ".join(whisper_texts).strip()
        conflict = False
        if whisper_text and zh_match_score(o.get("text_zh", ""), whisper_text) < 0.5:
            conflict = True
            stats["conflict"] += 1
        new_start, new_end = o_start, o_end
        if not conflict and word_times:
            ws = min(t[0] for t in word_times)
            we = max(t[1] for t in word_times)
            new_start = max(o_start - WHISPER_MAX_SHIFT,
                            min(o_start + WHISPER_MAX_SHIFT, ws))
            new_end = max(o_end - WHISPER_MAX_SHIFT,
                          min(o_end + WHISPER_MAX_SHIFT, we))
            if new_end - new_start < 0.35:
                new_end = new_start + 0.35
            if abs(new_start - o_start) > 0.05 or abs(new_end - o_end) > 0.05:
                stats["timing_fixed"] += 1
        fused.append({**o, "track": o.get("track") or "dialog",
                      "start": round(new_start, 3), "end": round(new_end, 3),
                      "source": "ocr", "conflict": conflict,
                      "timing_unverified": False})

    for ov in overlay_ocr:
        if (ov.get("track") or "") == "secondary":
            ov_start, ov_end = float(ov["start"]), float(ov["end"])
            ov_txt = ov.get("text_zh", "")
            for wi, w in enumerate(whisper_segs):
                if _overlap(ov_start, ov_end, float(w["start"]), float(w["end"])) > 0:
                    w_txt = (w.get("text") or "").strip()
                    if w_txt and zh_match_score(ov_txt, w_txt) >= 0.55:
                        used_whisper.add(wi)
        fused.append({**ov, "source": ov.get("source") or "ocr",
                      "conflict": False, "timing_unverified": True})

    for wi, w in enumerate(whisper_segs):
        if wi in used_whisper:
            continue
        if float(w["end"]) - float(w["start"]) < 0.35:
            continue
        if not (w.get("text") or "").strip():
            continue
        fused.append({"start": float(w["start"]), "end": float(w["end"]),
                      "text_zh": w["text"].strip(), "bbox": None,
                      "track": "dialog", "source": "asr", "conflict": False,
                      "timing_unverified": False})
        stats["whisper_only"] += 1

    fused.sort(key=lambda s: (float(s["start"]), float(s["end"])))
    return fused, stats


def rescan_misses(vid_path, fused):
    import numpy as np
    stats = {"rescanned": 0, "recovered": 0, "still_missing": 0, "dropped": 0}
    dropped = []
    engine = get_engine()
    w, h = _frame_shape(vid_path)
    nbytes = w * h * 3
    rfps = 1.0 / max(0.05, float(RESCAN_STEP))
    dialog_with_bbox = [
        x for x in fused
        if (x.get("track") or "dialog") == "dialog" and x.get("bbox")
    ]
    db_lo = db_hi = None
    if dialog_with_bbox:
        db_lo, db_hi, _ = detect_dialog_band(dialog_with_bbox, globals().get("DIALOG_BAND", None))
    elif isinstance(globals().get("DIALOG_BAND"), (tuple, list)) and len(globals().get("DIALOG_BAND")) >= 2:
        db_lo, db_hi = float(DIALOG_BAND[0]), float(DIALOG_BAND[1])
    sec_segs = [x for x in fused if (x.get("track") or "dialog") == "secondary"]
    out = []
    for s in fused:
        if s.get("source") != "asr":
            out.append(s)
            continue
        dur_s = float(s["end"]) - float(s["start"])
        if dur_s < RESCAN_MIN_DUR:
            dropped.append({"start": round(float(s["start"]), 3),
                            "end": round(float(s["end"]), 3),
                            "text_zh": s.get("text_zh", ""),
                            "reason": "asr_rescan_failed"})
            stats["still_missing"] += 1
            stats["dropped"] += 1
            continue
        stats["rescanned"] += 1
        t0 = max(0.0, float(s["start"]) - RESCAN_PAD)
        t1 = float(s["end"]) + RESCAN_PAD
        span = max(float(RESCAN_STEP), t1 - t0)
        found = {}
        global UPSCALE
        _old_up = UPSCALE
        cmd = ["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{span:.3f}",
               "-i", vid_path, "-vf", f"fps={rfps:.4f}", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "pipe:1"]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            UPSCALE = RESCAN_UPSCALE
            while True:
                raw = p.stdout.read(nbytes)
                if len(raw) < nbytes:
                    break
                frame = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
                arr, _w, _h, cw, ch, gate = load_crop(frame)[:6]
                if not gate:
                    continue
                txt, box = ocr_batch(engine, [(arr, cw, ch)])[0]
                if txt and box:
                    bh = float(box[3]) - float(box[1])
                    if bh > 0.14:
                        continue
                    if db_lo is not None and db_hi is not None:
                        yc = (float(box[1]) + float(box[3])) / 2.0
                        if not (db_lo <= yc <= db_hi):
                            continue
                    txt = clean_dialog_ocr_text(txt)
                    if not txt:
                        continue
                    found.setdefault(txt, []).append(box)
        finally:
            UPSCALE = _old_up
            p.stdout.close()
            p.wait()
        if not found:
            dropped.append({"start": round(float(s["start"]), 3),
                            "end": round(float(s["end"]), 3),
                            "text_zh": s.get("text_zh", ""),
                            "reason": "asr_rescan_failed"})
            stats["still_missing"] += 1
            stats["dropped"] += 1
            continue
        best = max(found.items(), key=lambda kv: len(kv[1]))[0]
        if any(
            _overlap(float(s["start"]), float(s["end"]), float(sec["start"]), float(sec["end"])) > 0
            and zh_match_score(best, sec.get("text_zh", "")) >= 0.7
            for sec in sec_segs
        ):
            stats["dropped"] += 1
            continue
        out.append({**s, "text_zh": best, "bbox": _merge_boxes(found[best]),
                    "source": "ocr-rescan", "conflict": False})
        stats["recovered"] += 1
    out.sort(key=lambda s: (float(s["start"]), float(s["end"])))
    return out, stats, dropped


def drop_repeat_asr(segs):
    out = []
    dropped = 0
    i = 0
    n = len(segs)
    while i < n:
        t = re.sub(r"\s+", " ", (segs[i].get("text") or "").strip())
        j = i + 1
        while j < n:
            tj = re.sub(r"\s+", " ", (segs[j].get("text") or "").strip())
            if tj and tj == t:
                j += 1
            else:
                break
        run = j - i
        if t and run >= DROP_REPEAT_ASR:
            out.append(segs[i])
            dropped += run - 1
        else:
            out.extend(segs[i:j])
        i = j
    return out, dropped


def whisper_episode(vid_path, dur):
    stem = os.path.splitext(os.path.basename(vid_path))[0]
    wav_path = os.path.join(WORK_DIR, "audio", stem + ".wav")
    _extract_audio(vid_path, wav_path)
    cdir = os.path.join(CHUNK_DIR, stem)
    os.makedirs(cdir, exist_ok=True)
    fp = _whisper_fingerprint()
    model = _get_model()
    whisper_segs = []
    t0 = time.time()

    starts, s = [], 0.0
    while s < max(dur, 0.1):
        starts.append(s)
        s += CHUNK_SECONDS
    for start in starts:
        cend = min(start + CHUNK_SECONDS, dur if dur > 0 else start + CHUNK_SECONDS)
        cpath = os.path.join(cdir, f"whisper_chunk_{int(start):06d}.json")
        data = None
        if os.path.exists(cpath):
            try:
                with open(cpath, encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("fingerprint") != fp:
                    data = None
            except Exception:
                data = None
        if data is None:
            got = _transcribe_chunk(model, wav_path, start, cend - start)
            write_json_atomic(cpath, {"start": start, "end": cend,
                                      "fingerprint": fp, "segments": got})
            whisper_segs.extend(got)
        else:
            whisper_segs.extend(data.get("segments", []))
    whisper_segs.sort(key=lambda x: float(x["start"]))
    whisper_segs, _n_rep = drop_repeat_asr(whisper_segs)
    if _n_rep:
        log.info("[whisper] %s %d segmen ASR berulang (>=%dx) dibuang",
                 stem, _n_rep, DROP_REPEAT_ASR)
    t_wh = time.time() - t0
    log.info("[whisper] %s %d segmen ASR %.1fs (model %s, beam %d)",
             stem, len(whisper_segs), t_wh, WHISPER_MODEL, WHISPER_BEAM)
    return whisper_segs, t_wh


def parallel_ocr_whisper(vid_path, dur, run_ocr=True, run_whisper=True):
    results = {}

    def _ocr():
        results["ocr"] = extract_segments(vid_path, dur)

    def _wh():
        results["whisper"] = whisper_episode(vid_path, dur)

    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = []
        if run_ocr:
            futs.append(ex.submit(_ocr))
        if run_whisper:
            futs.append(ex.submit(_wh))
        for f in futs:
            f.result()
    ocr = results.get("ocr", (None, {"extract": 0.0, "ocr": 0.0}))
    wh = results.get("whisper", (None, 0.0))
    return ocr[0], ocr[1], wh[0], wh[1]


_cache = {}
_cache_prov = {}


def load_cache():
    global _cache, _cache_prov
    _legacy = os.path.join(CACHE_DIR, "translate_cache.json")
    _src = TR_CACHE_PATH if os.path.exists(TR_CACHE_PATH) else _legacy
    try:
        with open(_src, encoding="utf-8") as f:
            _cache = json.load(f)
    except Exception:
        _cache = {}
    _prov_path = os.path.join(os.path.dirname(TR_CACHE_PATH), "translation_cache_prov.json")
    _prov_legacy = os.path.join(CACHE_DIR, "translate_cache_prov.json")
    _psrc = _prov_path if os.path.exists(_prov_path) else _prov_legacy
    try:
        with open(_psrc, encoding="utf-8") as f:
            _cache_prov = json.load(f)
    except Exception:
        _cache_prov = {}
    log.info("cache terjemahan dimuat: %d entri", len(_cache))


def save_cache():
    os.makedirs(os.path.dirname(TR_CACHE_PATH), exist_ok=True)
    write_json_atomic(TR_CACHE_PATH, _cache)
    _prov_path = os.path.join(os.path.dirname(TR_CACHE_PATH), "translation_cache_prov.json")
    write_json_atomic(_prov_path, _cache_prov)


def _needs_no_reasoning(model):
    m = str(model or "").lower()
    return m.startswith("gemini-3") and "flash" in m and "lite" not in m


def _parse_429_info(err_body):
    err_low = str(err_body or "").lower()
    is_daily = any(tok in err_low for tok in ("perday", "per_day", "daily", "requests_per_model_per_day"))
    is_pm = any(tok in err_low for tok in ("perminute", "per_minute", "requests_per_minute", "rpm"))
    retry_after = None
    m_rd = re.search(r'"retrydelay"\s*:\s*"(\d+(?:\.\d+)?)s"', err_low) or re.search(r'retry in\s+(\d+(?:\.\d+)?)s', err_low)
    if m_rd:
        try:
            retry_after = float(m_rd.group(1))
        except Exception:
            retry_after = None
    if retry_after is not None and retry_after > 120:
        is_daily = True
    return is_daily, is_pm, retry_after


def _translate_via_api_ex(url, key, model, lines, timeout, max_tokens=None, down_key=None):
    if down_key and is_down(down_key):
        return None, "down"
    if not key:
        return None, "quota"
    lines = [apply_name_overrides(x) for x in lines]
    user = "Terjemahkan baris-baris ini:\n" + "\n".join(
        f"{n}. {s}" for n, s in enumerate(lines, 1))
    payload = {"model": model,
               "messages": [{"role": "system", "content": _build_translate_system()},
                            {"role": "user", "content": user}],
               "temperature": 0}
    if _needs_no_reasoning(model):
        payload["reasoning_effort"] = "none"
    if max_tokens:
        payload["max_tokens"] = max_tokens
    req = urllib.request.Request(
        url, method="POST",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"})
    content = None
    for attempt in (1, 2):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                resp = json.loads(r.read() or b"{}")
            content = resp["choices"][0]["message"]["content"]
            break
        except urllib.error.HTTPError as e:
            if e.code == 429:
                err_body = ""
                try:
                    err_body = (e.read() or b"").decode("utf-8", "ignore")
                except Exception:
                    pass
                is_daily, is_pm, retry_after = _parse_429_info(err_body)
                if down_key:
                    mark_429(down_key, daily=is_daily, retry_after=retry_after, per_minute=is_pm)
                return None, "quota"
            if e.code in (401, 403):
                if down_key:
                    _DOWN_UNTIL[down_key] = time.time() + 10**9
                log.warning("[tr] %s ditolak (HTTP %s), key dilewati sisa sesi", down_key or model, e.code)
                return None, "quota"
            if e.code in (400, 404):
                if down_key:
                    _DOWN_UNTIL[down_key] = time.time() + 10**9
                log.warning("[tr] %s tidak tersedia (HTTP %s), dilewati sisa sesi", model, e.code)
                return None, "model_unavailable"
            if e.code in (500, 502, 503, 504) and attempt == 1:
                log.warning("[tr] %s: HTTP %s, retry %s dtk",
                            model, e.code, TRANSLATE_RETRY_DELAY)
                time.sleep(TRANSLATE_RETRY_DELAY)
                continue
            log.warning("[tr] %s gagal: HTTP %s", model, e.code)
            return None, "transient"
        except Exception as e:
            if attempt == 1:
                log.warning("[tr] %s: %s, retry %s dtk",
                            model, type(e).__name__, TRANSLATE_RETRY_DELAY)
                time.sleep(TRANSLATE_RETRY_DELAY)
                continue
            log.warning("[tr] %s gagal: %s: %s", model, type(e).__name__, str(e)[:100])
            return None, "transient"
    if content is None:
        return None, "transient"
    indexed = {}
    dup_idx = False
    plain = []
    for ln in content.strip().splitlines():
        ln = ln.strip().replace("\u202f", " ").replace("\u00a0", " ")
        if not ln:
            continue
        plain.append(ln)
        m = re.match(r"^(\d+)[.)]\s*(.*)$", ln)
        if m:
            idx = int(m.group(1))
            if idx in indexed:
                dup_idx = True
            else:
                indexed[idx] = m.group(2).strip()
    if indexed:
        if dup_idx or len(indexed) != len(lines) or not all(i in indexed for i in range(1, len(lines) + 1)):
            log.warning("[tr] %s: indeks baris tidak cocok (%d vs %d)",
                        model, len(indexed), len(lines))
            return None, "format"
        return [indexed[i] for i in range(1, len(lines) + 1)], "ok"
    if len(plain) != len(lines) or any(is_llm_meta_comment(x) for x in plain):
        log.warning("[tr] %s: jumlah baris tidak cocok (%d vs %d)",
                    model, len(plain), len(lines))
        return None, "format"
    return plain, "ok"


def _translate_via_api(url, key, model, lines, timeout, max_tokens=None, down_key=None):
    out, _ = _translate_via_api_ex(url, key, model, lines, timeout, max_tokens=max_tokens, down_key=down_key)
    return out


_NO_KEY_PROVIDERS = set()


def cf_translate(lines, model=None):
    global _CF_KEY_WARNED
    m = model or LLAMA_MODEL
    key = (os.environ.get("CF_API_TOKEN") or "").strip()
    cf_acc = (os.environ.get("CF_ACCOUNT_ID") or "").strip()
    cf_url = CF_API_URL or (
        f"https://api.cloudflare.com/client/v4/accounts/{cf_acc}/ai/v1/chat/completions"
        if cf_acc else ""
    )
    if not key or not cf_url:
        _NO_KEY_PROVIDERS.add(m)
        if not _CF_KEY_WARNED:
            log.warning("[tr] Cloudflare/Llama dilewati: CF_ACCOUNT_ID atau CF_API_TOKEN tidak ada")
            _CF_KEY_WARNED = True
        return None
    return _translate_via_api(cf_url, key, m, lines,
                              TRANSLATE_TIMEOUT, max_tokens=LLAMA_MAX_TOKENS,
                              down_key=m)


def llama_translate(lines):
    return cf_translate(lines, LLAMA_MODEL)


def _get_gemini_keys():
    keys = []
    seen = set()
    for raw in [os.environ.get("GEMINI_API_KEYS"), os.environ.get("GEMINI_API_KEY")] + [
        os.environ.get(f"GEMINI_API_KEY_{i}") for i in range(1, 11)
    ]:
        for part in re.split(r"[,;\r\n]+", str(raw or "").strip()):
            k = part.strip()
            if k and k not in seen:
                seen.add(k)
                keys.append(k)
    return keys


_GEMINI_RR_IDX = 0


def gemini_translate(lines, model):
    global _GEMINI_KEY_WARNED, _GEMINI_RR_IDX
    keys = _get_gemini_keys()
    if not keys:
        _NO_KEY_PROVIDERS.add(model)
        if not _GEMINI_KEY_WARNED:
            log.warning("[tr] Gemini: GEMINI_API_KEY tidak ada di env")
            _GEMINI_KEY_WARNED = True
        return None
    start = _GEMINI_RR_IDX % len(keys)
    _GEMINI_RR_IDX += 1
    for off in range(len(keys)):
        k_pos = (start + off) % len(keys)
        idx = k_pos + 1
        key = keys[k_pos]
        dk = model if len(keys) == 1 else f"{model}#k{idx}"
        out, kind = _translate_via_api_ex(GEMINI_API_URL, key, model, lines, TRANSLATE_TIMEOUT, down_key=dk)
        if kind == "ok" and out is not None:
            return out
        if kind == "model_unavailable":
            _DOWN_UNTIL[model] = time.time() + 10**9
            for j in range(1, len(keys) + 1):
                _DOWN_UNTIL[f"{model}#k{j}"] = time.time() + 10**9
            return None
        if kind in ("transient", "format"):
            return None
    return None


def tiprouter_translate(lines, model):
    global _TIPROUTER_KEY_WARNED
    key = (os.environ.get("TIPROUTER_API_KEY") or "").strip()
    if not key:
        _NO_KEY_PROVIDERS.add("step")
        if not _TIPROUTER_KEY_WARNED:
            log.warning("[tr] TipRouter: TIPROUTER_API_KEY tidak ada")
            _TIPROUTER_KEY_WARNED = True
        return None
    return _translate_via_api(TIPROUTER_URL, key, model, lines,
                              TRANSLATE_TIMEOUT, down_key="step")


def apply_name_overrides(text):
    for k, v in NAME_OVERRIDES.items():
        if k in text:
            text = text.replace(k, v)
    return text


def _build_translate_system():
    return build_translate_system_prompt(
        globals().get("DRAMA_CONTEXT") or {},
        names_override=globals().get("GLOSSARY_NAMES") or {},
    )


TIPROUTER_SYSTEM = _build_translate_system()
_TIPROUTER_KEY_WARNED = False
_CF_KEY_WARNED = False
_GEMINI_KEY_WARNED = False
_DOWN_UNTIL = {}
_COUNT_429 = {}


def mark_429(provider, daily=False, retry_after=None, per_minute=False):
    n = _COUNT_429.get(provider, 0) + 1
    _COUNT_429[provider] = n
    is_lim = bool(daily or (not per_minute and n >= 3))
    if is_lim:
        cooldown = 10**9
        tag = "sisa sesi (limit harian)" if daily else "sisa sesi"
    else:
        cooldown = max(15, min(90, int(round(retry_after)))) if retry_after else 60
        tag = f"{cooldown} dtk (limit/menit)" if per_minute else f"{cooldown} dtk"
    _DOWN_UNTIL[provider] = time.time() + cooldown
    log.warning("[tr] %s kena 429 ke-%d, jeda %s", provider, n, tag)


def is_down(provider):
    now = time.time()
    if now < _DOWN_UNTIL.get(provider, 0):
        return True
    p_str = str(provider or "")
    if "#k" not in p_str and p_str in set(GEMINI_MODELS):
        keys = _get_gemini_keys()
        if len(keys) > 1:
            return all(now < _DOWN_UNTIL.get(f"{p_str}#k{idx}", 0) for idx in range(1, len(keys) + 1))
    return False


def _clean_id(text):
    text = (text or "").strip().replace("\u202f", " ").replace("\u00a0", " ")
    text = re.sub(r"\*{1,2}([^*\n]+?)\*{1,2}", r"\1", text)
    if len(text) >= 2 and text[0] in "\"“”'" and text[-1] in "\"“”'":
        text = text[1:-1].strip()
    return " ".join(text.split())


def is_name_card(text, bbox):
    if not text or not bbox:
        return False
    x0, y0, x1, y1 = bbox
    w, h = x1 - x0, y1 - y0
    if h <= 0 or w >= 0.6 * h or h < 0.10:
        return False
    role_words = globals().get("ROLE_WORDS", ())
    if any(k in text for k in role_words):
        return True
    if len(text.strip()) <= 4:
        return True
    return False


def drop_name_cards(segs):
    kept, dropped = [], 0
    for s in segs:
        if is_name_card(s.get("text_zh") or "", s.get("bbox")):
            dropped += 1
            continue
        kept.append(s)
    return kept, dropped


def _cache_key(zh):
    gh = globals().get("GLOSSARY_HASH", "default")
    return f"{gh}:{zh}"


def _cache_get(zh):
    ck = _cache_key(zh)
    if ck in _cache:
        return _cache[ck]
    return _cache.get(zh)


def translate_segments(segs):
    _NO_KEY_PROVIDERS.clear()
    todo = []
    n_passthrough = 0
    n_noise = 0
    min_pt = int(globals().get("PASSTHROUGH_MIN_LEN", 5))
    zh_tracks = {}
    for s in segs:
        zh = (s.get("text_zh") or "").strip()
        tr = s.get("track") or "dialog"
        if zh:
            zh_tracks.setdefault(zh, set()).add(tr)
        cached = _cache_get(zh) if zh else None
        if not zh:
            s["text_id"] = ""
        elif cached == "__DROP_CONFIRMED__" or (cached == "__DROP__" and can_drop_source_zh(zh, tr)):
            s["text_id"] = ""
            s["drop"] = True
            n_noise += 1
        elif cached is not None and cached not in ("__DROP__", "__DROP_CONFIRMED__"):
            s["text_id"] = cached
        elif not has_mandarin(zh):
            inti = re.sub(r"[^0-9A-Za-z]", "", zh)
            if len(inti) < min_pt or is_latin_ocr_noise(zh):
                s["text_id"] = ""
                s["drop"] = True
                n_noise += 1
                continue
            ck = _cache_key(zh)
            _cache[ck] = zh
            _cache_prov[ck] = "passthrough"
            s["text_id"] = _clean_id(zh)
            n_passthrough += 1
        else:
            todo.append(zh)
    if n_passthrough:
        log.info("[tr] %d baris non-Mandarin diteruskan apa adanya", n_passthrough)
    if n_noise:
        log.info("[tr] %d baris noise non-Mandarin dibuang", n_noise)

    uniq = list(dict.fromkeys(todo))
    stats = {}
    drop_votes = {}
    _cand_provs = []
    _cf_tok = (os.environ.get("CF_API_TOKEN") or "").strip()
    _cf_acc = (os.environ.get("CF_ACCOUNT_ID") or "").strip()
    if _cf_tok and (CF_API_URL or _cf_acc):
        _cand_provs.extend(CF_MODELS)
    if _get_gemini_keys():
        _cand_provs.extend(GEMINI_MODELS)
    if (os.environ.get("TIPROUTER_API_KEY") or "").strip():
        _cand_provs.append("step")
    active_providers = len(_cand_provs) if _cand_provs else 2

    def _can_drop_zh(zh):
        return all(can_drop_source_zh(zh, tr) for tr in zh_tracks.get(zh, ("dialog",)))

    def _batch_ok(chunk, out):
        return isinstance(out, list) and len(out) == len(chunk)

    def _simpan(chunk, out, prov):
        n = 0
        need_votes = 1 if active_providers <= 1 else 2
        for zh, id_ in zip(chunk, out):
            if is_llm_meta_comment(id_):
                continue
            if is_drop_translation(id_):
                if _can_drop_zh(zh):
                    ck = _cache_key(zh)
                    _cache[ck] = "__DROP__"
                    stats[prov] = stats.get(prov, 0) + 1
                    _cache_prov[ck] = prov
                    n += 1
                else:
                    voters = drop_votes.setdefault(zh, set())
                    voters.add(prov)
                    if len(voters) >= need_votes:
                        ck = _cache_key(zh)
                        _cache[ck] = "__DROP_CONFIRMED__"
                        stats[prov] = stats.get(prov, 0) + 1
                        _cache_prov[ck] = prov
                        n += 1
            elif id_ and id_ != zh and not has_mandarin(id_):
                ck = _cache_key(zh)
                _cache[ck] = id_
                stats[prov] = stats.get(prov, 0) + 1
                _cache_prov[ck] = prov
                n += 1
        return n

    def _belum():
        out_u = []
        for zh in uniq:
            c = _cache_get(zh)
            if c is None or (c == "__DROP__" and not _can_drop_zh(zh)) or (c not in ("__DROP__", "__DROP_CONFIRMED__") and has_mandarin(c or zh)):
                out_u.append(zh)
        return out_u

    def _run_rung(fn, label, down_key=None, chunk_size=None):
        still = _belum()
        if not still:
            return
        log.info("[tr] %d baris -> %s", len(still), label)
        bisect_min = max(1, int(globals().get("TRANSLATE_BISECT_MIN", 25)))
        cs = max(1, int(chunk_size or TRANSLATE_CHUNK))

        def _call_with_bisect(chunk):
            if down_key and (is_down(down_key) or down_key in _NO_KEY_PROVIDERS):
                return 0
            out = fn(chunk)
            if _batch_ok(chunk, out):
                shift_reason = detect_batch_alignment_shift(
                    chunk, out, glossary_names=globals().get("GLOSSARY_NAMES") or {}
                )
                if shift_reason:
                    log.warning("[tr] %s terdeteksi pergeseran baris (%s), tolak batch %d baris",
                                label, shift_reason, len(chunk))
                else:
                    n_saved = _simpan(chunk, out, label)
                    save_cache()
                    return n_saved
            if down_key and (is_down(down_key) or down_key in _NO_KEY_PROVIDERS):
                return 0
            if len(chunk) > bisect_min:
                mid = len(chunk) // 2
                log.info("[tr] %s pecah chunk %d -> %d+%d", label, len(chunk), mid, len(chunk) - mid)
                return _call_with_bisect(chunk[:mid]) + _call_with_bisect(chunk[mid:])
            return 0

        n_total = 0
        for i in range(0, len(still), cs):
            chunk = still[i:i + cs]
            n_saved = _call_with_bisect(chunk)
            n_total += n_saved
            log.info("[tr] %s tersimpan %d/%d (sisa %d)", label, n_saved, len(chunk), len(_belum()))
        log.info("[tr] %s total tersimpan %d/%d (sisa %d)", label, n_total, len(still), len(_belum()))

    for _m in CF_MODELS:
        _cs_cf = TRANSLATE_CHUNK if ("sea-lion" in _m.lower() or "gemma" in _m.lower()) else int(globals().get("LLAMA_CHUNK", 25))
        _run_rung(lambda chunk, _m=_m: cf_translate(chunk, _m), _m, down_key=_m,
                  chunk_size=_cs_cf)
    for _m in GEMINI_MODELS:
        _run_rung(lambda chunk, _m=_m: gemini_translate(chunk, _m), _m, down_key=_m)
    _run_rung(lambda chunk: tiprouter_translate(chunk, STEP_MODEL), "step", down_key="step")

    for s in segs:
        if s.get("drop"):
            continue
        zh = (s.get("text_zh") or "").strip()
        if zh:
            cand = _cache_get(zh)
            tr = s.get("track") or "dialog"
            if cand == "__DROP_CONFIRMED__" or ((cand == "__DROP__" or (cand and is_drop_translation(cand))) and can_drop_source_zh(zh, tr)):
                s["drop"] = True
                s["text_id"] = ""
                continue
            if cand in ("__DROP__", "__DROP_CONFIRMED__") or is_drop_translation(cand):
                cand = ""
            s["text_id"] = _clean_id(cand) if (cand and not has_mandarin(cand)) else ""

    done = sum(1 for s in segs if not s.get("drop") and s.get("text_id"))
    failed_final = [{"start": s.get("start"), "end": s.get("end"),
                     "text_zh": (s.get("text_zh") or "").strip(),
                     "reason": "all_providers_failed"}
                    for s in segs
                    if not s.get("drop") and (s.get("text_zh") or "").strip() and not s.get("text_id")]
    _stat_parts = " ".join(f"{k}={v}" for k, v in stats.items() if v) or "none=0"
    log.info("[tr] %s gagal=%d | %d/%d segmen",
             _stat_parts, len(failed_final), done, len(segs))
    return segs, failed_final


def _sub_path(p):
    return (p.replace("\\", "/")
            .replace(":", "\\:")
            .replace("'", "\\'")
            .replace("[", "\\[")
            .replace("]", "\\]")
            .replace(",", "\\,")
            .replace(";", "\\;"))


def _ass_time(t):
    t = max(0.0, float(t))
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def write_ass(segs, path, vw, vh, font_size, margin_v, blur_mode="none", band=None):
    content = build_ass_content(
        segs, vw, vh, FONT_NAME, font_size, margin_v,
        blur_mode=blur_mode, band=band,
        sub_pos_mode=globals().get("SUB_POS_MODE", "below_zh"),
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def _pct(vals, q):
    v = sorted(vals)
    if len(v) == 1:
        return v[0]
    i = (len(v) - 1) * q / 100.0
    lo, hi = int(i), min(int(i) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (i - lo)


def compute_band(segs, vh):
    dialog_boxes = [s["bbox"] for s in segs
                    if s.get("bbox") and (s.get("track") or "dialog") == "dialog"]
    boxes = dialog_boxes or [s["bbox"] for s in segs if s.get("bbox")]
    if not boxes:
        return None
    mh = _pct([b[3] - b[1] for b in boxes], 50)
    mw = _pct([b[2] - b[0] for b in boxes], 50)
    keep = [b for b in boxes if (b[3] - b[1]) <= 1.6 * mh and (b[2] - b[0]) >= 0.4 * mw]
    if len(keep) < max(3, len(boxes) // 2):
        keep = boxes
    if len(keep) >= 8:
        y0, y1 = _pct([b[1] for b in keep], 10), _pct([b[3] for b in keep], 90)
    else:
        y0, y1 = min(b[1] for b in keep), max(b[3] for b in keep)
    x0 = max(0.0, min(b[0] for b in keep) - BLUR_PAD_X)
    x1 = min(1.0, max(b[2] for b in keep) + BLUR_PAD_X)
    y0 = max(0.0, y0 - BLUR_PAD_Y)
    y1 = min(1.0, y1 + BLUR_PAD_Y)
    if (x1 - x0) <= 0.05 or (y1 - y0) * vh < 24:
        return None
    return (x0, y0, x1, y1)


def _rect(b, vw, vh):
    x = max(0, int(b[0] * vw)) // 2 * 2
    y = max(0, int(b[1] * vh)) // 2 * 2
    w = max(16, int((b[2] - b[0]) * vw) // 2 * 2)
    h = max(16, int((b[3] - b[1]) * vh) // 2 * 2)
    return x, y, min(w, vw - x), min(h, vh - y)


def build_blur(segs, band, vw, vh, mode):
    if mode == "none":
        return None, None

    def blur(h):
        s = max(2, min(BLUR_RADIUS, h // 2 - 1)) / 2
        return f"gblur=sigma={s:.1f}:steps=1"

    if mode == "dynamic":
        chain, cur = [], "[0:v]"
        fy = fh = None
        if band:
            _, fy, _, fh = _rect(band, vw, vh)
        for i, s in enumerate(segs):
            b = s.get("bbox")
            if b:
                x, y, w, h = _rect(b, vw, vh)
                _px = max(4, int(BLUR_PAD_X * vw))
                x = max(0, x - _px)
                w = min(vw - x, w + 2 * _px)
                if fy is not None:
                    y, h = fy, fh
                    w = max(16, min(x + w, vw) - x)
            elif band:
                x, y, w, h = _rect(band, vw, vh)
            else:
                continue
            t0 = max(0.0, float(s["start"]) - BLUR_TIME_PAD)
            t1 = float(s["end"]) + BLUR_TIME_PAD
            chain.append(
                f"{cur}split=2[bi{i}][vm{i}];[bi{i}]crop={w}:{h}:{x}:{y},{blur(h)}[bb{i}];"
                f"[vm{i}][bb{i}]overlay={x}:{y}:enable='between(t,{t0:.3f},{t1:.3f})'[o{i}]")
            cur = f"[o{i}]"
        return (";".join(chain), cur) if chain else (None, None)

    if not band:
        return None, None
    x, y, w, h = _rect(band, vw, vh)
    if ALWAYS_BLUR:
        return (f"[0:v]split=2[main][cut];[cut]crop={w}:{h}:{x}:{y},{blur(h)}[b];"
                f"[main][b]overlay={x}:{y}[bg]", "[bg]")
    win = "+".join(f"between(t,{s['start']},{s['end']})" for s in segs if s.get("bbox"))
    if not win:
        return None, None
    return (f"[0:v]split=2[main][cut];[cut]crop={w}:{h}:{x}:{y},{blur(h)}[b];"
            f"[main][b]overlay={x}:{y}:enable='{win}'[bg]", "[bg]")


def run_ffmpeg(cmd, dur, tag, bar=None, stem=""):
    full = cmd[:-1] + ["-progress", "pipe:1", "-nostats", cmd[-1]]
    p = subprocess.Popen(full, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, bufsize=1)
    step = max(1, PROGRESS_PCT)
    nxt = step
    for line in p.stdout:
        if not line.startswith("out_time_us="):
            continue
        try:
            sec = int(line.split("=", 1)[1]) / 1e6
        except ValueError:
            continue
        if dur > 0 and sec * 100 / dur >= nxt:
            _pct = min(100, int(sec * 100 / dur))
            log.info("[%s] %d%% (%.1fs)", tag, _pct, sec)
            if bar is not None:
                bar.set_postfix_str(f"{stem} {_pct}% {sec:.1f}s")
            nxt += step
    err = (p.stderr.read() or "").strip()
    p.wait()
    return p.returncode, err


def _blur_mode_for(segs, mode):
    if mode == "dynamic" and len(segs) > DYNAMIC_MAX_BOX:
        log.warning("[blur] %d segmen > %d -> dynamic dipaksa static "
                    "(overlay per baris terlalu lambat)", len(segs), DYNAMIC_MAX_BOX)
        return "static"
    return mode


def output_size(vw, vh):
    if not OUTPUT_720P:
        return None
    m = max(vw, vh)
    if m <= 1280:
        return None
    f = 1280.0 / m
    return (max(2, int(round(vw * f / 2.0)) * 2),
            max(2, int(round(vh * f / 2.0)) * 2))


def subtitle_margin_v(mode, band, vw, vh, font_size):
    if mode == "none" or not band:
        return int(vh * 0.06)
    center_y = (band[1] + band[3]) / 2
    return max(8, int(round((1 - center_y) * vh - font_size * 0.55)))


def render_hardsub(vid_path, srt_path, out_mp4, segs, vw, vh, blur_mode=None,
                   bar=None, stem=""):
    blur_mode = _blur_mode_for(segs, blur_mode or BLUR_MODE)
    out_size = output_size(vw, vh)
    log.info("[render] ukuran output %s",
             f"{out_size[0]}x{out_size[1]}" if out_size else "asli")
    use_nvenc = has_nvenc()
    band = compute_band(segs, vh)
    log.info("[blur] band=%s mode=%s segmen=%d radius=%d always=%s",
             tuple(round(v, 3) for v in band) if band else None, blur_mode,
             sum(1 for s in segs if s.get("bbox")), BLUR_RADIUS, ALWAYS_BLUR)

    font_size = max(20, round(vw * 0.042))
    margin_v = subtitle_margin_v(blur_mode, band, vw, vh, font_size)

    ass_path = os.path.join(WORK_DIR, os.path.splitext(os.path.basename(out_mp4))[0] + ".ass")
    write_ass(segs, ass_path, vw, vh, font_size, margin_v, blur_mode=blur_mode, band=band)
    log.info("[sub] %d baris font=%d margin_v=%d",
             sum(1 for s in segs if (s.get("text_id") or "").strip()), font_size, margin_v)
    sub = f"ass=filename='{_sub_path(ass_path)}'"

    if blur_mode == "none":
        log.info("[blur] mode=none, tanpa blur (V0)")
        blur_prefix, bg_label = None, None
    else:
        blur_prefix, bg_label = build_blur(segs, band, vw, vh, blur_mode) if band else (None, None)
    if blur_prefix and bg_label:
        if out_size:
            fc = f"{blur_prefix};{bg_label}{sub}[v];[v]scale={out_size[0]}:{out_size[1]}[vout]"
            vmap = "[vout]"
        else:
            fc = f"{blur_prefix};{bg_label}{sub}[v]"
            vmap = "[v]"
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", vid_path, "-filter_complex", fc,
               "-map", vmap, "-map", "0:a?"] + uniform_audio_args()
    else:
        if blur_mode != "none":
            if band:
                log.info("[blur] build_blur gagal, fallback ke tanpa blur")
            else:
                log.info("[blur] tidak ada bbox teks, blur dilewati")
        vf = f"{sub},scale={out_size[0]}:{out_size[1]}" if out_size else sub
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", vid_path, "-vf", vf, "-map", "0:v:0",
               "-map", "0:a?"] + uniform_audio_args()

    variants = []
    if use_nvenc:
        variants.append(["-c:v", "hevc_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "28", "-b:v", "0"])
    variants.append(["-c:v", "libx264", "-preset", "veryfast", "-crf", str(CRF)])

    dur = probe(vid_path)[0]
    t0 = time.time()
    for enc in variants:
        full = cmd + enc + ["-movflags", "+faststart", out_mp4]
        log.info("[render] enc=%s", enc[1])
        if bar is not None:
            bar.set_postfix_str(f"{stem} render {enc[1]}")
        rc, err = run_ffmpeg(full, dur, "render", bar=bar, stem=stem)
        if rc == 0 and os.path.exists(out_mp4) and os.path.getsize(out_mp4) > 0:
            enc_name = enc[1]
            log.info("[render] selesai enc=%s %.1fs", enc_name, time.time() - t0)
            size_mb = os.path.getsize(out_mp4) / 1048576
            src_mb = os.path.getsize(vid_path) / 1048576
            log.info("ukuran output %.1f MB (source %.1f MB, %.1fx)", size_mb, src_mb,
                     size_mb / src_mb if src_mb else 0)
            if MAX_OUTPUT_MB and size_mb > MAX_OUTPUT_MB:
                log.warning("output melebihi MAX_OUTPUT_MB=%s", MAX_OUTPUT_MB)
            return enc_name, time.time() - t0
        log.warning("[render] %s gagal: %s", enc[1], err[-300:])
        if os.path.exists(out_mp4):
            os.remove(out_mp4)
    raise RuntimeError("semua encoder gagal")


def _hardsub_ok(path):
    return os.path.exists(path) and probe(path)[0] > 0


def process_episode(vid_path, render, bar=None):
    stem = os.path.splitext(os.path.basename(vid_path))[0]
    ep_json = os.path.join(PER_EP_DIR, f"{stem}_ocr.json")
    zh_srt = os.path.join(PER_EP_DIR, f"{stem}_zh.srt")
    id_srt = os.path.join(PER_EP_DIR, f"{stem}_id.srt")
    out_mp4 = os.path.join(HARDSUB_DIR, f"{stem}_id_hardsub.mp4")

    t_start = time.time()
    timings = {"extract": 0.0, "ocr": 0.0, "whisper": 0.0, "translate": 0.0, "render": 0.0}
    dur, vw, vh = probe(vid_path)
    log.info("==== %s | %.1fs %dx%d ====", stem, dur, vw, vh)

    payload = None
    segs = None
    if os.path.exists(ep_json):
        try:
            with open(ep_json, encoding="utf-8") as f:
                payload = json.load(f)
        except Exception:
            payload = None
        if payload is not None and payload.get("fingerprint") != fingerprint():
            log.info("config berubah, ulang OCR: %s", stem)
            payload = None
        elif payload is not None:
            segs = payload.get("segments", [])
            if NAMECARD_MODE == "drop":
                segs, _n_cards = drop_name_cards(segs)
                if _n_cards:
                    log.info("kartu nama dibuang: %d", _n_cards)
            log.info("pakai hasil OCR sebelumnya: %d segmen", len(segs))

    need_ocr = segs is None
    need_whisper = not (payload and payload.get("whisper_applied")
                        and payload.get("whisper_fingerprint") == _whisper_fingerprint())
    if not need_ocr and not need_whisper:
        log.info("[extract] %s: skip (ocr+whisper ada, config sama)", stem)
    dirty = False
    if need_ocr or need_whisper:
        if bar is not None:
            bar.set_postfix_str(f"{stem} ocr+whisper")
        ocr_segs, totals, whisper_segs, t_wh = parallel_ocr_whisper(
            vid_path, dur, run_ocr=need_ocr, run_whisper=need_whisper)
        if need_ocr:
            segs = ocr_segs
            timings.update(totals)
            dirty = True
        if need_whisper and whisper_segs is not None:
            timings["whisper"] = t_wh
            segs, fstats = fuse_segments(segs, whisper_segs)
            log.info("[fusi] timing diperbaiki %d, whisper-only %d, konflik %d, ocr-only %d",
                     fstats["timing_fixed"], fstats["whisper_only"],
                     fstats["conflict"], fstats["ocr_only"])
            segs, rstats, dropped = rescan_misses(vid_path, segs)
            if rstats["rescanned"]:
                log.info("[rescan] %d segmen Whisper-only di-OCR ulang, pulih %d, "
                         "tetap hilang %d, dibuang %d", rstats["rescanned"],
                         rstats["recovered"], rstats["still_missing"],
                         rstats["dropped"])
            if dropped:
                review_asr_path = os.path.join(PER_EP_DIR, f"{stem}_review_asr.json")
                write_json_atomic(review_asr_path,
                                  {"episode": stem, "dropped": dropped})
                log.info("[rescan] %d segmen ASR gagal re-scan dibuang, "
                         "lihat %s", len(dropped), review_asr_path)
            payload = payload or {}
            payload["whisper_applied"] = True
            payload["whisper_fingerprint"] = _whisper_fingerprint()
            dirty = True

    if any(not (s.get("text_id") or "").strip() for s in segs):
        if bar is not None:
            bar.set_postfix_str(f"{stem} translate")
        t0 = time.time()
        segs, failed_final = translate_segments(segs)
        timings["translate"] = time.time() - t0
        if failed_final:
            review_path = os.path.join(PER_EP_DIR, f"{stem}_review.json")
            write_json_atomic(review_path, {"episode": stem, "failed": failed_final})
            raise RuntimeError(
                f"translate gagal {len(failed_final)} baris di {stem} "
                f"(lihat {review_path})")
        dirty = True

    if dirty:
        segs = merge_consecutive_duplicate_id(segs)
        segs, _nstats = normalize_segments(segs)
        log.info("normalisasi: dipotong=%d dibuang=%d dibungkus=%d dipecah=%d",
                 _nstats["trimmed"], _nstats["dropped"], _nstats["wrapped"], _nstats["split"])
        assert_valid_segments(segs, where=f"translate {stem}")
        write_json_atomic(ep_json, {
            "episode": stem, "video_file": os.path.basename(vid_path),
            "duration": round(dur, 3), "width": vw, "height": vh,
            "fingerprint": fingerprint(),
            "whisper_applied": bool(payload and payload.get("whisper_applied")),
            "whisper_fingerprint": (payload or {}).get("whisper_fingerprint"),
            "segments": segs})
        write_srt(segs, zh_srt, "text_zh")
        write_srt(segs, id_srt, "text_id")
    elif not os.path.exists(id_srt) or not os.path.exists(zh_srt):
        write_srt(segs, zh_srt, "text_zh")
        write_srt(segs, id_srt, "text_id")

    if render and not _hardsub_ok(out_mp4):
        assert_valid_segments(segs, where=f"render {stem}")
        if bar is not None:
            bar.set_postfix_str(f"{stem} render")
        _, t_render = render_hardsub(vid_path, id_srt, out_mp4, segs, vw, vh,
                                     bar=bar, stem=stem)
        timings["render"] = t_render

    total = time.time() - t_start
    done = sum(1 for s in segs if s.get("text_id") and s["text_id"] != s.get("text_zh"))
    _summary = ("== %s selesai: %d segmen (%d diterjemah) total %.1fs | extract=%.1f ocr=%.1f "
                "whisper=%.1f translate=%.1f render=%.1f" % (
                    stem, len(segs), done, total, timings["extract"], timings["ocr"],
                    timings["whisper"], timings["translate"], timings["render"]))
    log.info("%s", _summary)
    print(_summary, flush=True)
    return {"episode": stem, "video_seconds": dur, "segments": len(segs),
            "translated": done, "total": total, **timings}


def merge_outputs(limit=0):
    jsons = list_files_by_suffix(PER_EP_DIR, ("_ocr.json",))
    if limit:
        jsons = jsons[:limit]
    merged, chapters, offset = [], [], 0.0
    for jf in jsons:
        with open(jf, encoding="utf-8") as f:
            data = json.load(f)
        chapters.append(f"{int(offset // 3600):02d}:{int(offset % 3600 // 60):02d}:{int(offset % 60):02d} - {data.get('episode')}")
        for s in data.get("segments", []):
            merged.append({"start": offset + float(s["start"]), "end": offset + float(s["end"]),
                           "text_zh": (s.get("text_zh") or "").strip(),
                           "text_id": (s.get("text_id") or "").strip()})
        offset += float(data.get("duration", 0.0))

    write_srt(merged, os.path.join(MERGED_DIR, "merged_all_id.srt"), "text_id")
    write_srt(merged, os.path.join(MERGED_DIR, "merged_all_zh.srt"), "text_zh")
    with open(os.path.join(MERGED_DIR, "chapters.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(chapters))
    log.info("merge SRT: %d episode, %d baris, durasi %.1f menit", len(jsons), len(merged), offset / 60)


def merge_softsub_mkv(limit=0, font_name="Noto Sans", sub_codec="srt"):
    vids = list_episode_videos(INPUT_DIR, limit or None)
    if not vids:
        return None
    os.makedirs(WORK_DIR, exist_ok=True)
    os.makedirs(MERGED_DIR, exist_ok=True)
    sub_dir = os.path.join(WORK_DIR, "merge_sub")
    norm_dir = os.path.join(WORK_DIR, "merge_norm")
    os.makedirs(sub_dir, exist_ok=True)
    concat_vids = vids
    norm_temp_files = []
    if len(vids) > 1:
        plan = plan_softsub_merge(vids)
        if plan["need_mkv_units"]:
            os.makedirs(norm_dir, exist_ok=True)
            tgt_sig = plan["target_sig"]
            sig_by_path = plan["sig_by_path"]
            reenc_vid = plan["reencode_all_video"]
            _use_nvenc = has_nvenc() if reenc_vid else False
            _mr_k = plan.get("series_maxrate_k")
            mapped = []
            for idx_p, v in enumerate(vids):
                dst = os.path.join(norm_dir, f"{idx_p:04d}_{os.path.splitext(os.path.basename(v))[0]}.mkv")
                if not normalize_video_for_merge(
                    v, dst, sig_by_path[v], tgt_sig,
                    crf=CRF, use_nvenc=_use_nvenc,
                    copy_video=(not reenc_vid), maxrate_k=_mr_k,
                ):
                    log.warning("softsub merge normalisasi gagal: %s", os.path.basename(v))
                    return None
                mapped.append(dst)
                norm_temp_files.append(dst)
            concat_vids = mapped
    merged_ocr, merged_hyb, merged_asr, chapters, offset = [], [], [], [], 0.0
    for idx, (vp, norm_p) in enumerate(zip(vids, concat_vids), 1):
        dur = probe_exact_duration(norm_p) or float(probe(norm_p)[0] or 0.0)
        stem = os.path.splitext(os.path.basename(vp))[0]
        chapters.append((f"Episode {idx:03d}", dur))
        jp = os.path.join(PER_EP_DIR, f"{stem}_ocr.json")
        if os.path.isfile(jp):
            with open(jp, encoding="utf-8") as fh:
                payload = json.load(fh)
            for bucket, raw in (
                (merged_ocr, payload.get("segments_ocr") if isinstance(payload.get("segments_ocr"), list) else payload.get("segments", [])),
                (merged_hyb, payload.get("segments_hybrid") if isinstance(payload.get("segments_hybrid"), list) else []),
                (merged_asr, payload.get("segments_asr") if isinstance(payload.get("segments_asr"), list) else []),
            ):
                for s in (raw or ()):
                    if not (s.get("text_id") or "").strip():
                        continue
                    ns_seg = dict(s)
                    ns_seg["start"] = round(offset + float(s.get("start", 0.0)), 3)
                    ns_seg["end"] = round(offset + float(s.get("end", 0.0)), 3)
                    bucket.append(ns_seg)
        offset += dur
    sc = str(sub_codec or "srt").lower()
    if sc != "ass":
        sc = "srt"
    tracks = []
    if sc == "srt":
        for key, title, is_def, segs_list in (
            ("ocr", "Indonesian (OCR)", True, merged_ocr),
            ("hybrid", "Indonesian (OCR+ASR)", False, merged_hyb),
            ("asr", "Indonesian (ASR)", False, merged_asr),
        ):
            if not segs_list and key != "ocr":
                continue
            srt_p = os.path.join(sub_dir, f"merged_{key}.srt")
            write_srt(segs_list, srt_p, "text_id")
            tracks.append((srt_p, title, is_def))
    else:
        _, vw, vh = probe(concat_vids[0])
        vw, vh = (vw or 1080), (vh or 1920)
        font_size = max(24, round(vw * 0.048))
        margin_v = int(vh * 0.09)
        for key, title, is_def, segs_list in (
            ("ocr", "Indonesian (OCR)", True, merged_ocr),
            ("hybrid", "Indonesian (OCR+ASR)", False, merged_hyb),
            ("asr", "Indonesian (ASR)", False, merged_asr),
        ):
            if not segs_list and key != "ocr":
                continue
            ass_p = os.path.join(sub_dir, f"merged_{key}.ass")
            with open(ass_p, "w", encoding="utf-8") as af:
                af.write(build_ass_content(
                    segs_list, vw, vh, font_name, font_size, margin_v,
                    sub_pos_mode="bottom", outline=3,
                ))
            tracks.append((ass_p, title, is_def))
    ffmeta = os.path.join(sub_dir, "chapters.ffmeta")
    with open(ffmeta, "w", encoding="utf-8") as cf:
        cf.write(build_ffmetadata_chapters(chapters))
    lst = os.path.join(WORK_DIR, "softsub_concat.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for v in concat_vids:
            f.write("file '" + v.replace("\\", "/").replace("'", "'\\''") + "'\n")
    out_mkv = os.path.join(MERGED_DIR, "merged_all_episodes_id_softsub.mkv")
    ok, err = mux_softsub_mkv(
        ["-f", "concat", "-safe", "0", "-i", lst],
        out_mkv,
        tracks,
        chapter_meta_path=ffmeta,
        font_paths=find_noto_sans_fonts() if sc == "ass" else None,
        sub_codec=sc,
    )
    if ok:
        for tmp_p in norm_temp_files:
            try:
                if os.path.isfile(tmp_p):
                    os.remove(tmp_p)
            except OSError:
                pass
        log.info("merge softsub MKV (%s): %d episode -> %s", sc, len(concat_vids), out_mkv)
        return out_mkv
    log.warning("merge softsub MKV gagal: %s", err[-300:])
    return None


def merge_videos(limit=0):
    vids = list_files_by_suffix(HARDSUB_DIR, ("_id_hardsub.mp4",))
    if limit:
        vids = vids[:limit]
    if not vids:
        return
    os.makedirs(WORK_DIR, exist_ok=True)
    os.makedirs(MERGED_DIR, exist_ok=True)
    concat_vids = vids
    if len(vids) > 1:
        ref = stream_sig(probe_streams(vids[0]))
        if any(stream_sig(probe_streams(v)) != ref for v in vids[1:]):
            tgt_sig, sig_by_path, _ = pick_merge_target_sig(vids)
            norm_dir = os.path.join(WORK_DIR, "merge_norm")
            outliers = [v for v in vids if sig_by_path[v] != tgt_sig]
            log.info("merge video: normalisasi %d/%d episode ke %s", len(outliers), len(vids), tgt_sig)
            mapped = []
            for v in vids:
                if sig_by_path[v] == tgt_sig:
                    mapped.append(v)
                else:
                    dst = os.path.join(norm_dir, os.path.basename(v))
                    if not normalize_video_for_merge(v, dst, sig_by_path[v], tgt_sig, crf=CRF):
                        log.warning("merge video normalisasi gagal: %s", os.path.basename(v))
                        return
                    mapped.append(dst)
            concat_vids = mapped
    total_mb = sum(os.path.getsize(v) for v in concat_vids) / 1048576
    lst = os.path.join(WORK_DIR, "concat.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for v in concat_vids:
            f.write("file '" + v.replace("\\", "/").replace("'", "'\\''") + "'\n")
    out = os.path.join(MERGED_DIR, "merged_all_episodes_id_hardsub.mp4")
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
                        "-i", lst, "-c", "copy", "-movflags", "+faststart", out],
                       capture_output=True, text=True)
    if r.returncode == 0:
        log.info("merge video: %d episode, %.0f MB -> %s", len(concat_vids), total_mb, out)
    else:
        log.warning("merge video gagal: %s", (r.stderr or "").strip()[-300:])


def _load_local_env():
    env_p = os.path.join(BASE_DIR, ".env")
    if os.path.isfile(env_p):
        try:
            with open(env_p, encoding="utf-8") as f:
                for raw_ln in f:
                    ln = raw_ln.strip()
                    if not ln or ln.startswith("#") or "=" not in ln:
                        continue
                    k, v = ln.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    if k and v:
                        os.environ.setdefault(k, v)
        except OSError:
            pass
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as reg:
                for k in ("GEMINI_API_KEY", "CF_API_TOKEN", "CF_ACCOUNT_ID", "TIPROUTER_API_KEY", "HF_TOKEN"):
                    if not os.environ.get(k):
                        try:
                            val, _ = winreg.QueryValueEx(reg, k)
                            if val:
                                os.environ[k] = str(val).strip()
                        except OSError:
                            continue
        except Exception:
            pass


def main():
    global BLUR_MODE, DRAMA_CONTEXT, GLOSSARY_NAMES, NAME_OVERRIDES, ROLE_WORDS, GLOSSARY_HASH, CF_ACCOUNT_ID, CF_API_URL
    _load_local_env()
    if not CF_API_URL:
        CF_ACCOUNT_ID = (os.environ.get("CF_ACCOUNT_ID") or "").strip()
        if CF_ACCOUNT_ID:
            CF_API_URL = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/v1/chat/completions"
    ap = argparse.ArgumentParser(description="Suba local hardsub pipeline")
    ap.add_argument("--drama", default=str(CFG.get("DRAMA_NAME") or "").strip(),
                    help="nama subfolder drama di input/<drama> -> output/<drama>")
    ap.add_argument("--limit", type=int, default=0, help="proses maksimal N episode")
    ap.add_argument("--no-render", action="store_true", help="hanya OCR+translate+SRT")
    ap.add_argument("--no-merge", action="store_true", help="lewati merge akhir")
    ap.add_argument("--blur", choices=("static", "dynamic", "none"), default=BLUR_MODE,
                    help="static = 1 band time-gated (CPU); dynamic = box per segmen (GPU/Colab)")
    ap.add_argument("--profile", default=None,
                    help="profil per device dari profiles.yaml (pc, vm, instabox, colab, kaggle)")
    args = ap.parse_args()

    if args.profile:
        try:
            apply_profile(args.profile)
        except ValueError as e:
            print(f"error: {e}")
            return 2

    if OCR_ENGINE != "rapidocr1-cpu":
        print(f"error: profil '{PROFILE}' pakai mesin OCR '{OCR_ENGINE}', "
              "tapi pipeline lokal hanya mendukung rapidocr1-cpu (1.2.3). "
              "Pakai --profile pc/vm/instabox untuk lokal, atau jalankan "
              "notebook Colab/Kaggle untuk rapidocr3-gpu.")
        return 2

    BLUR_MODE = args.blur

    _drama = (args.drama or "").strip()
    if _drama:
        _out_drama = os.path.join(BASE_DIR, "output", _drama)
        _set_io_dirs(
            os.path.join(BASE_DIR, "input", _drama),
            _out_drama,
            work_dir=os.path.join(_out_drama, "work"),
        )
    else:
        _set_io_dirs(INPUT_DIR, OUTPUT_DIR)

    setup_logging()
    log.info("Suba local start | profil=%s | log=%s | input=%s", PROFILE, LOG_FILE, INPUT_DIR)
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        log.error("ffmpeg/ffprobe tidak ada di PATH"); return 1
    _has_key = bool(
        (os.environ.get("GEMINI_API_KEY") or "").strip()
        or (os.environ.get("TIPROUTER_API_KEY") or "").strip()
        or ((os.environ.get("CF_API_TOKEN") or "").strip() and (os.environ.get("CF_ACCOUNT_ID") or "").strip())
    )
    if not _has_key:
        _msg = "Tidak ada API key translate (GEMINI_API_KEY / CF_API_TOKEN+CF_ACCOUNT_ID / TIPROUTER_API_KEY) di env, .env, atau User env Windows."
        log.error(_msg)
        print(f"error: {_msg}", flush=True)
        return 1

    _ctx, _chash = load_or_build_drama_context(
        INPUT_DIR,
        OUTPUT_DIR,
        glossary_file=GLOSSARY_FILE,
        gemini_key=(os.environ.get("GEMINI_API_KEY") or "").strip(),
        auto_extract=True,
        log_fn=lambda m: log.info("%s", m),
    )
    if any(_ctx.get(k) for k in ("title_zh", "title_id", "synopsis", "names", "characters")):
        DRAMA_CONTEXT = _ctx
        GLOSSARY_NAMES = dict(_ctx.get("names") or {})
        NAME_OVERRIDES = dict(_ctx.get("overrides") or {})
        ROLE_WORDS = tuple(_ctx.get("role_words") or _DEFAULT_ROLE_WORDS)
        GLOSSARY_HASH = _chash

    videos = list_episode_videos(INPUT_DIR, max_episodes=MAX_EPISODES or None)
    if args.limit:
        videos = videos[:args.limit]
    if not videos:
        log.warning("tidak ada video di %s", INPUT_DIR)
        return 0
    log.info("%d video, chunk=%ss fps=%s gate=%s blur=%s always=%s", len(videos), CHUNK_SECONDS,
             FPS, TEXT_GATE, BLUR_MODE, ALWAYS_BLUR)

    load_cache()
    results = []
    t_all = time.time()
    done_video_sec, done_wall = 0.0, 0.0
    _ep_bar = tqdm(enumerate(videos, 1), desc="[episode]", total=len(videos))
    for i, vid in _ep_bar:
        _ep_bar.set_postfix(ep=os.path.basename(vid))
        log.info("--- [%d/%d] %s", i, len(videos), os.path.basename(vid))
        try:
            r = process_episode(vid, render=not args.no_render, bar=_ep_bar)
        except Exception as e:
            log.exception("episode gagal: %s", os.path.basename(vid))
            log.error("skip %s: %s", os.path.basename(vid), e)
            continue
        results.append(r)
        done_video_sec += r["video_seconds"]
        done_wall += r["total"]
        if i < len(videos) and done_video_sec > 0:
            eta = (done_wall / done_video_sec) * (sum(probe(v)[0] for v in videos[i:]))
            log.info("ETA sisa %d episode: ~%.1f menit", len(videos) - i, eta / 60)

    save_cache()
    if not args.no_merge:
        merge_outputs(args.limit)
        merge_videos(args.limit)

    _wall_min = (time.time() - t_all) / 60
    log.info("=== summary: %d episode, video %.1f menit, wall %.1f menit ===",
             len(results), done_video_sec / 60, _wall_min)
    _sum_lines = [f"=== summary: {len(results)} episode, video {done_video_sec / 60:.1f} menit, "
                  f"wall {_wall_min:.1f} menit ==="]
    for k in ("extract", "ocr", "whisper", "translate", "render"):
        log.info("  %-10s %7.1fs", k, sum(r.get(k, 0) for r in results))
        _sum_lines.append(f"  {k:<10} {sum(r.get(k, 0) for r in results):7.1f}s")
    log.info("log lengkap: %s", LOG_FILE)
    _sum_lines.append(f"log lengkap: {LOG_FILE}")
    print("\n".join(_sum_lines), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
