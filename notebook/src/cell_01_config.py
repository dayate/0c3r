DRAMA_NAME = ""
MAX_EPISODES = 200
SUB_POS_MODE = "below_zh"
BLUR_MODE = "none"
VIDEO_CODEC = "hevc"
OUTPUT_720P = False
MULTI_SUBTITLE = False
AUTO_DRAMA_CONTEXT = True
TRANSLATE_PROVIDER = "auto"  # pilihan: "auto" (gemini -> cloudflare), "gemini", "cloudflare" (atau "llama")
TIPROUTER_ENABLED = False
DUANJU_ROOT = "/content/drive/MyDrive/duanju"
EPISODES_DIR = "/content/drive/MyDrive/duanju/input"
BASE_OUT_DIR = "/content/drive/MyDrive/duanju/output"

import hashlib, json, os, time

# @include srt_utils.py
# @include drama_context.py

STAGE_TIMES = {
    "extract": 0.0, "ocr": 0.0, "whisper": 0.0,
    "rescan": 0.0, "fusi": 0.0, "translate": 0.0, "render": 0.0,
}
_PIPELINE_T0 = time.time()
DROPPED = {}
LINES = {}

PROFILE = "colab"  # __PROFILE_NAME__
PROFILES = {}  # __PROFILES_JSON__

DRAMA_CONTEXT = {}
LOCAL_DIR = "/content/suba_local"

FPS = 2.5
OCR_ENGINE = "rapidocr3-gpu"
WIDE_ROI = (0.05, 0.50, 0.95, 0.95)
ROI = (0.05, 0.50, 0.95, 0.95)
MIN_CONF = 0.55
UPSCALE = 1
OCR_RESIZE_FILTER = "lanczos"
MAX_WIDTH = 1080
BATCH_SIZE = 8
MIN_DUR = 0.35
TEXT_GATE = False
TEXT_GATE_MIN_BRIGHT = 0.05
FRAME_DEDUPE_THRESHOLD = 1.8
TRACK_FUZZY_MIN = 0.85
WHISPER_ENABLED = False
PARALLEL_OCR_WHISPER = False
ENABLE_FUNASR_VERIFY = False
AUTO_PROBE_ROI = True
AUTO_GLOSSARY = True
TRANSLATE_MODE = "episode"
TRANSLATE_ON_ERR = "continue"
TRANSLATE_EPISODE_CHUNK = 80
TRANSLATE_CONTEXT_LINES = 4
OCR_WORKERS = 1
OCR_COARSE_STRIDE = 1
OCR_WINDOW_FRAMES = 60
OCR_HWACCEL = False
OCR_MODEL_VERSION = ""
FAILED_EPISODES = []
CHUNK_SECONDS = 600

NAMECARD_MODE = "drop"
LLAMA_CHUNK = 25
DIALOG_BAND = None
OVERLAY_ROI = (0.05, 0.15, 0.95, 0.55)
OVERLAY_MAX_EPS = 3

WHISPER_MODEL = "large-v3-turbo"
WHISPER_BEAM = 5
WHISPER_LANG = "zh"

RESCAN_STEP = 0.25
RESCAN_PAD = 0.2
RESCAN_UPSCALE = 4
RESCAN_MIN_DUR = 0.2

ALWAYS_BLUR = True
BLUR_MAX_SEGMENTS = 120
RENDER_WORKERS = 1
NVENC_PRESET = "p3"
NVENC_HWACCEL = True
NVENC_CQ = None
NVENC_MAXRATE_FACTOR = 1.35
NVENC_MIN_MAXRATE = 550_000
BITRATE_FACTOR = 0
CRF = 26
BLUR_RADIUS = 20
BLUR_TIME_PAD = 0.4
BLUR_PAD_X = 0.02
BLUR_PAD_Y = 0.012
PROGRESS_PCT = 10
FONT_NAME = "Noto Sans"

CF_API_URL = ""
CF_MODELS = [
    "@cf/mistralai/mistral-small-3.1-24b-instruct",
    "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
]
LLAMA_MODEL = CF_MODELS[0]
LLAMA_MAX_TOKENS = 4096
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
GEMINI_MODELS = [
    "gemini-3.6-flash",
    "gemini-3-flash-preview",
    "gemini-3.5-flash",
    "gemini-flash-lite-latest",
    "gemini-3.1-flash-lite",
]
TIPROUTER_URL = "https://api.ciprouter.com/v1/chat/completions"
STEP_MODEL = "step-3.7-flash"
TRANSLATE_CHUNK = 300
TRANSLATE_BISECT_MIN = 10
TRANSLATE_TIMEOUT = 120
TRANSLATE_RETRY_DELAY = 8
PASSTHROUGH_MIN_LEN = 5
GLOSSARY_FILE = "glossary/default.yaml"
_DEFAULT_ROLE_WORDS = ("总裁", "董事长", "总经理", "副总裁", "集团", "董事", "总裁夫人")


def _resolve_glossary_path(path):
    if not path:
        return ""
    if os.path.exists(path):
        return path
    for base in (os.getcwd(), os.path.dirname(os.getcwd())):
        cand = os.path.join(base, path)
        if os.path.exists(cand):
            return cand
    return path


def load_glossary(path=None):
    p = _resolve_glossary_path(path or GLOSSARY_FILE)
    if p and os.path.exists(p):
        import yaml
        with open(p, encoding="utf-8") as f:
            g = yaml.safe_load(f) or {}
        return (dict(g.get("names") or {}),
                dict(g.get("overrides") or {}),
                tuple(g.get("role_words") or _DEFAULT_ROLE_WORDS))
    return {}, {}, _DEFAULT_ROLE_WORDS


def glossary_hash(path=None):
    p = _resolve_glossary_path(path or GLOSSARY_FILE)
    if p and os.path.exists(p):
        with open(p, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]
    return "default"


GLOSSARY_NAMES, NAME_OVERRIDES, ROLE_WORDS = load_glossary(GLOSSARY_FILE)
GLOSSARY_HASH = glossary_hash(GLOSSARY_FILE)
TIPROUTER_API_KEY = ""

_TEMPLATE_DEFAULTS = {
    "EPISODES_DIR": "/content/drive/MyDrive/duanju/input",
    "BASE_OUT_DIR": "/content/drive/MyDrive/duanju/output",
    "LOCAL_DIR": "/content/suba_local",
    "FPS": 2.5,
    "OCR_ENGINE": "rapidocr3-gpu",
    "ROI": (0.05, 0.50, 0.95, 0.95),
    "MIN_CONF": 0.55,
    "UPSCALE": 1,
    "OCR_RESIZE_FILTER": "lanczos",
    "MAX_WIDTH": 1080,
    "BATCH_SIZE": 8,
    "MIN_DUR": 0.35,
    "TEXT_GATE": False,
    "FRAME_DEDUPE_THRESHOLD": 1.8,
    "TRACK_FUZZY_MIN": 0.85,
    "WHISPER_ENABLED": False,
    "PARALLEL_OCR_WHISPER": False,
    "ENABLE_FUNASR_VERIFY": False,
    "AUTO_PROBE_ROI": True,
    "AUTO_GLOSSARY": True,
    "TRANSLATE_MODE": "episode",
    "TRANSLATE_PROVIDER": "auto",
    "TIPROUTER_ENABLED": False,
    "TRANSLATE_ON_ERR": "continue",
    "OCR_WORKERS": 1,
    "OCR_COARSE_STRIDE": 1,
    "OCR_WINDOW_FRAMES": 60,
    "OCR_HWACCEL": False,
    "OCR_MODEL_VERSION": "",
    "WHISPER_MODEL": "large-v3-turbo",
    "WHISPER_BEAM": 5,
    "BLUR_MODE": "none",
    "BLUR_RADIUS": 20,
    "BLUR_TIME_PAD": 0.4,
    "ALWAYS_BLUR": True,
    "CRF": 26,
    "VIDEO_CODEC": "hevc",
    "RENDER_WORKERS": 1,
    "NVENC_PRESET": "p3",
    "NVENC_HWACCEL": True,
    "NVENC_CQ": None,
    "NVENC_MAXRATE_FACTOR": 1.35,
    "NVENC_MIN_MAXRATE": 550_000,
    "BITRATE_FACTOR": 0,
    "MULTI_SUBTITLE": False,
    "NAMECARD_MODE": "drop",
    "SUB_POS_MODE": "below_zh",
    "LLAMA_CHUNK": 25,
    "DIALOG_BAND": None,
    "OVERLAY_ROI": (0.05, 0.15, 0.95, 0.55),
    "OVERLAY_MAX_EPS": 3,
}


def _sync_debug_log_dir():
    """Rotate active debug-log file when BASE_OUT_DIR changes across drama runs."""
    import sys as _sys_cfg
    if not getattr(_sys_cfg.stdout, "_suba_debug_tee", False):
        return
    _cur = getattr(getattr(_sys_cfg.stdout, "_log", None), "name", None)
    _want = os.path.abspath(os.path.join(BASE_OUT_DIR, "log-colab.txt"))
    if not _cur or os.path.abspath(_cur) == _want:
        return
    if callable(globals().get("stop_debug_log")):
        globals()["stop_debug_log"]()
    else:
        _logf = None
        for _nm in ("stdout", "stderr"):
            _s = getattr(_sys_cfg, _nm)
            if getattr(_s, "_suba_debug_tee", False):
                if _logf is None:
                    _logf = getattr(_s, "_log", None)
                setattr(_sys_cfg, _nm, getattr(_s, "_stream", _s))
        if _logf is not None:
            try:
                _logf.write("===== debug-log berhenti =====\n")
                _logf.flush()
                _logf.close()
            except Exception:
                pass
    if callable(globals().get("_install_debug_log")):
        globals()["_install_debug_log"]()


def apply_notebook_profile(name, preserve_overrides=False):
    global PROFILE, EPISODES_DIR, BASE_OUT_DIR, LOCAL_DIR, FPS, OCR_ENGINE, ROI, \
        MIN_CONF, UPSCALE, MAX_WIDTH, BATCH_SIZE, MIN_DUR, TEXT_GATE, \
        FRAME_DEDUPE_THRESHOLD, TRACK_FUZZY_MIN, WHISPER_ENABLED, ENABLE_FUNASR_VERIFY, \
        AUTO_PROBE_ROI, AUTO_GLOSSARY, TRANSLATE_MODE, TRANSLATE_PROVIDER, TIPROUTER_ENABLED, TRANSLATE_ON_ERR, OCR_WORKERS, \
        OCR_COARSE_STRIDE, OCR_WINDOW_FRAMES, OCR_HWACCEL, OCR_MODEL_VERSION, \
        WHISPER_MODEL, WHISPER_BEAM, BLUR_MODE, BLUR_RADIUS, BLUR_TIME_PAD, ALWAYS_BLUR, \
        CRF, PARALLEL_OCR_WHISPER, VIDEO_CODEC, RENDER_WORKERS, NVENC_PRESET, NVENC_HWACCEL, \
        NVENC_CQ, NVENC_MAXRATE_FACTOR, NVENC_MIN_MAXRATE, \
        BITRATE_FACTOR, OCR_RESIZE_FILTER, \
        MULTI_SUBTITLE, NAMECARD_MODE, SUB_POS_MODE, LLAMA_CHUNK, PER_EP_DIR, \
        HARDSUB_EP_DIR, MERGED_DIR, WORK_DIR, CACHE_PATH, CACHE_PROV_PATH, _cache, _cache_prov
    PROFILE = name
    _p = PROFILES.get(PROFILE, {}) if isinstance(PROFILES, dict) else {}
    _manual_ep = bool(preserve_overrides and EPISODES_DIR != _TEMPLATE_DEFAULTS.get("EPISODES_DIR"))
    _manual_out = bool(preserve_overrides and BASE_OUT_DIR != _TEMPLATE_DEFAULTS.get("BASE_OUT_DIR"))

    def _apply_val(var_name, prof_key, cast=None):
        if prof_key not in _p:
            return
        if preserve_overrides and globals().get(var_name) != _TEMPLATE_DEFAULTS.get(var_name):
            return
        val = _p[prof_key]
        globals()[var_name] = cast(val) if cast else val

    if _p:
        _apply_val("EPISODES_DIR", "episodes_dir")
        _apply_val("BASE_OUT_DIR", "base_out_dir")
        _apply_val("LOCAL_DIR", "local_dir")
        _apply_val("FPS", "fps", float)
        _apply_val("OCR_ENGINE", "ocr_engine")
        _apply_val("ROI", "roi", tuple)
        _apply_val("MIN_CONF", "min_conf", float)
        _apply_val("UPSCALE", "upscale", int)
        _apply_val("MAX_WIDTH", "max_width", int)
        _apply_val("BATCH_SIZE", "batch_size", int)
        _apply_val("MIN_DUR", "min_dur", float)
        _apply_val("TEXT_GATE", "text_gate", bool)
        _apply_val("FRAME_DEDUPE_THRESHOLD", "frame_dedupe_threshold", float)
        _apply_val("TRACK_FUZZY_MIN", "track_fuzzy_min", float)
        _apply_val("WHISPER_ENABLED", "whisper_enabled", bool)
        _apply_val("ENABLE_FUNASR_VERIFY", "enable_funasr_verify", bool)
        _apply_val("AUTO_PROBE_ROI", "auto_probe_roi", bool)
        _apply_val("AUTO_GLOSSARY", "auto_glossary", bool)
        _apply_val("TRANSLATE_MODE", "translate_mode", str)
        _apply_val("TRANSLATE_PROVIDER", "translate_provider", str)
        _apply_val("TIPROUTER_ENABLED", "tiprouter_enabled", bool)
        _apply_val("TRANSLATE_ON_ERR", "translate_on_err", str)
        _apply_val("OCR_WORKERS", "ocr_workers", int)
        _apply_val("OCR_COARSE_STRIDE", "ocr_coarse_stride", int)
        _apply_val("OCR_WINDOW_FRAMES", "ocr_window_frames", int)
        _apply_val("OCR_HWACCEL", "ocr_hwaccel", bool)
        _apply_val("OCR_MODEL_VERSION", "ocr_model_version", str)
        _apply_val("WHISPER_MODEL", "whisper_model")
        _apply_val("WHISPER_BEAM", "whisper_beam", int)
        _apply_val("BLUR_MODE", "blur_mode")
        _apply_val("BLUR_RADIUS", "blur_radius", int)
        _apply_val("BLUR_TIME_PAD", "blur_time_pad", float)
        _apply_val("ALWAYS_BLUR", "always_blur", bool)
        _apply_val("CRF", "crf", int)
        _apply_val("PARALLEL_OCR_WHISPER", "parallel_ocr_whisper", bool)
        _apply_val("VIDEO_CODEC", "video_codec", str)
        _apply_val("RENDER_WORKERS", "render_workers", int)
        _apply_val("NVENC_PRESET", "nvenc_preset", str)
        _apply_val("NVENC_HWACCEL", "nvenc_hwaccel", bool)
        _apply_val("NVENC_CQ", "nvenc_cq")
        _apply_val("NVENC_MAXRATE_FACTOR", "nvenc_maxrate_factor", float)
        _apply_val("NVENC_MIN_MAXRATE", "nvenc_min_maxrate", int)
        _apply_val("BITRATE_FACTOR", "bitrate_factor", float)
        _apply_val("OCR_RESIZE_FILTER", "ocr_resize_filter", str)
        _apply_val("MULTI_SUBTITLE", "multi_subtitle", bool)
        _apply_val("NAMECARD_MODE", "namecard_mode", str)
        _apply_val("SUB_POS_MODE", "sub_pos_mode", str)
        _apply_val("LLAMA_CHUNK", "llama_chunk", int)
        print("Profil:", PROFILE, "|", _p.get("note", ""))

    _dn = str(globals().get("DRAMA_NAME") or "").strip()
    _plat = _p.get("platform") or (
        "colab" if PROFILE == "colab" else ("kaggle" if PROFILE == "kaggle" else "local")
    )
    if _dn:
        if _plat == "colab":
            _root = str(globals().get("DUANJU_ROOT") or "/content/drive/MyDrive/duanju").strip()
            if not _manual_ep or not os.path.isdir(resolve_existing_path(EPISODES_DIR)):
                EPISODES_DIR = resolve_existing_path(os.path.join(_root, "input", _dn))
            if not _manual_out:
                BASE_OUT_DIR = os.path.join(resolve_existing_path(os.path.join(_root, "output")), _dn)
        elif _plat == "kaggle":
            if not _manual_ep or not os.path.isdir(resolve_existing_path(EPISODES_DIR)):
                EPISODES_DIR = resolve_existing_path(f"/kaggle/input/{_dn}")
            if not _manual_out:
                BASE_OUT_DIR = f"/kaggle/working/suba_hardsub/{_dn}"
        else:
            if not _manual_ep or not os.path.isdir(resolve_existing_path(EPISODES_DIR)):
                _loc_cand = resolve_existing_path(os.path.join("input", _dn))
                EPISODES_DIR = _loc_cand if os.path.isdir(_loc_cand) else os.path.join("input", _dn)
            if not _manual_out:
                BASE_OUT_DIR = os.path.join("output", _dn)
    else:
        EPISODES_DIR = resolve_existing_path(EPISODES_DIR)
        if _plat == "colab" and not os.path.isdir(EPISODES_DIR):
            _root = str(globals().get("DUANJU_ROOT") or "/content/drive/MyDrive/duanju").strip()
            _legacy_ep = resolve_existing_path(os.path.join(_root, "episodes"))
            if os.path.isdir(_legacy_ep):
                EPISODES_DIR = _legacy_ep
    EPISODES_DIR = resolve_existing_path(EPISODES_DIR)
    PER_EP_DIR = os.path.join(BASE_OUT_DIR, "per_episode")
    HARDSUB_EP_DIR = os.path.join(BASE_OUT_DIR, "episodes_hardsub_id")
    MERGED_DIR = os.path.join(BASE_OUT_DIR, "merged")
    WORK_DIR = os.path.join(BASE_OUT_DIR, "work")
    CACHE_PATH = os.path.join(BASE_OUT_DIR, "translation_cache.json")
    _sync_debug_log_dir()
    _legacy_cache = os.path.join(WORK_DIR, "translate_cache.json")
    CACHE_PROV_PATH = os.path.join(BASE_OUT_DIR, "translation_cache_prov.json")
    _legacy_prov = os.path.join(WORK_DIR, "translate_cache_prov.json")
    for d in (PER_EP_DIR, HARDSUB_EP_DIR, MERGED_DIR, WORK_DIR):
        os.makedirs(d, exist_ok=True)
    _cache = {}
    _load_cpath = CACHE_PATH if os.path.exists(CACHE_PATH) else _legacy_cache
    if os.path.exists(_load_cpath):
        try:
            with open(_load_cpath, encoding="utf-8") as f:
                _cache = json.load(f)
        except Exception:
            _cache = {}
    _cache_prov = {}
    _load_ppath = CACHE_PROV_PATH if os.path.exists(CACHE_PROV_PATH) else _legacy_prov
    if os.path.exists(_load_ppath):
        try:
            with open(_load_ppath, encoding="utf-8") as f:
                _cache_prov = json.load(f)
        except Exception:
            _cache_prov = {}
    if "refresh_drama_context" in globals():
        refresh_drama_context(auto_extract=False)


apply_notebook_profile(PROFILE, preserve_overrides=True)


def _get_secret(name, fallback=""):
    try:
        from google.colab import userdata
        v = userdata.get(name)
        if v:
            return str(v).strip()
    except Exception:
        pass
    return (os.environ.get(name) or fallback or "").strip()


TIPROUTER_API_KEY = _get_secret("TIPROUTER_API_KEY", TIPROUTER_API_KEY)

_hf_tok = _get_secret("HF_TOKEN")
if _hf_tok:
    os.environ["HF_TOKEN"] = _hf_tok

CF_ACCOUNT_ID = _get_secret("CF_ACCOUNT_ID")
CF_API_URL = (
    f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/v1/chat/completions"
    if CF_ACCOUNT_ID else ""
)


def _fallback_ocr_image(img_path):
    eng_fn = globals().get("get_engine")
    if not callable(eng_fn):
        return ""
    import numpy as _np_ctx
    from PIL import Image as _Im_ctx
    with _Im_ctx.open(img_path) as im:
        arr = _np_ctx.asarray(im.convert("RGB"))
    out = eng_fn()(arr)
    return "\n".join(str(t).strip() for t in (out.txts or ()) if str(t).strip())


def _fallback_text_llm(prompt):
    import urllib.request as _ur_ctx
    cands = []
    cf_tok = _get_secret("CF_API_TOKEN")
    if cf_tok and CF_API_URL:
        for _cfm in (globals().get("CF_MODELS") or [LLAMA_MODEL]):
            cands.append((CF_API_URL, cf_tok, _cfm))
    tr_tok = _get_secret("TIPROUTER_API_KEY") if globals().get("TIPROUTER_ENABLED", False) else ""
    if tr_tok:
        cands.append((TIPROUTER_URL, tr_tok, STEP_MODEL))
    for url, key, model in cands:
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0}
        req = _ur_ctx.Request(
            url, method="POST",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        try:
            with _ur_ctx.urlopen(req, timeout=90) as r:
                body = json.loads(r.read() or b"{}")
            return body["choices"][0]["message"]["content"]
        except Exception:
            continue
    return ""


def refresh_drama_context(auto_extract=False):
    global DRAMA_CONTEXT, GLOSSARY_NAMES, NAME_OVERRIDES, ROLE_WORDS, GLOSSARY_HASH, ROI
    gpath = _resolve_glossary_path(GLOSSARY_FILE)
    gem_key = _get_secret("GEMINI_API_KEY") if auto_extract else ""
    ctx, chash = load_or_build_drama_context(
        EPISODES_DIR,
        BASE_OUT_DIR,
        glossary_file=gpath,
        gemini_key=gem_key,
        gemini_url=GEMINI_API_URL,
        gemini_models=GEMINI_MODELS,
        ocr_fn=_fallback_ocr_image if auto_extract else None,
        text_llm_fn=_fallback_text_llm if auto_extract else None,
        auto_extract=bool(auto_extract and globals().get("AUTO_DRAMA_CONTEXT", True)),
        log_fn=globals().get("dlog"),
    )
    DRAMA_CONTEXT = ctx
    GLOSSARY_NAMES = dict(ctx.get("names") or {})
    NAME_OVERRIDES = dict(ctx.get("overrides") or {})
    ROLE_WORDS = tuple(ctx.get("role_words") or _DEFAULT_ROLE_WORDS)
    GLOSSARY_HASH = chash
    ctx_roi = ctx.get("roi")
    if isinstance(ctx_roi, (list, tuple)) and len(ctx_roi) == 4 and tuple(ROI) == _TEMPLATE_DEFAULTS["ROI"]:
        ROI = tuple(float(x) for x in ctx_roi)
    return ctx


refresh_drama_context(auto_extract=False)


def save_cache():
    tmp = CACHE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_cache, f, ensure_ascii=False, indent=2)
    os.replace(tmp, CACHE_PATH)
    tmp = CACHE_PROV_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_cache_prov, f, ensure_ascii=False, indent=2)
    os.replace(tmp, CACHE_PROV_PATH)

_n_vid_cfg = len(list_episode_videos(EPISODES_DIR, MAX_EPISODES)) if MAX_EPISODES != 0 else 0
_n_img_cfg = len(find_context_images(EPISODES_DIR))
_n_meta_cfg = len(find_context_metadata_files(EPISODES_DIR)) if "find_context_metadata_files" in globals() else 0
print("Episodes dir         :", EPISODES_DIR, "| ada:" if os.path.isdir(EPISODES_DIR) else "| TIDAK ADA!")
print("Video ditemukan      :", _n_vid_cfg, "| metadata:", _n_meta_cfg, "| gambar konteks:", _n_img_cfg)
print("Per-episode SRT/JSON :", PER_EP_DIR)
print("Hardsub ID dir       :", HARDSUB_EP_DIR)
print("Merged dir           :", MERGED_DIR)
print("Blur mode            :", BLUR_MODE, "| always:", ALWAYS_BLUR)
print("cache terjemahan dimuat:", len(_cache), "entri")
