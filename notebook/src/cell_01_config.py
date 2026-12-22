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
ENABLE_FUNASR_VERIFY = True
OUTPUT_FORMAT = "softsub"  # "softsub" (MKV multi-track, cepat) atau "hardsub" (MP4)
SOFTSUB_CODEC = "ass"      # "ass" (Clean ASS bottom 9%) atau "srt" (plain SRT di MKV)
HARDSUB_SOURCE = "ocr"     # saat OUTPUT_FORMAT="hardsub": "ocr", "hybrid", atau "asr"
KEEP_PER_EPISODE_MKV = False
DUANJU_ROOT = "/content/drive/MyDrive/duanju"
EPISODES_DIR = "/content/drive/MyDrive/duanju/input"
BASE_OUT_DIR = "/content/drive/MyDrive/duanju/output"
AUTO_SYNC_SERIES = True
AUTO_RENAME_SERIES = True
# __USER_CONFIG_END__

import hashlib, json, os, threading, time

# @include srt_utils.py
# @include drama_context.py
# @include series_sync.py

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
NVENC_PRESET = "p5"
NVENC_HWACCEL = True
NVENC_CQ = None
NVENC_MAXRATE_FACTOR = 2.0
NVENC_MIN_MAXRATE = 1_200_000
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
TRANSLATE_BISECT_MIN = 10
TRANSLATE_TIMEOUT = 60
TRANSLATE_RETRY_DELAY = 8
TRANSLATE_WORKERS = 1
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
    "ENABLE_FUNASR_VERIFY": True,
    "AUTO_PROBE_ROI": True,
    "AUTO_GLOSSARY": True,
    "AUTO_SYNC_SERIES": True,
    "AUTO_RENAME_SERIES": True,
    "TRANSLATE_MODE": "episode",
    "TRANSLATE_PROVIDER": "auto",
    "TIPROUTER_ENABLED": False,
    "TRANSLATE_ON_ERR": "continue",
    "TRANSLATE_WORKERS": 1,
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
    "NVENC_PRESET": "p5",
    "NVENC_HWACCEL": True,
    "NVENC_CQ": None,
    "NVENC_MAXRATE_FACTOR": 2.0,
    "NVENC_MIN_MAXRATE": 1_200_000,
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
    """Rotate active debug-log file lazily when BASE_OUT_DIR changes across drama runs."""
    import sys as _sys_cfg
    if not getattr(_sys_cfg.stdout, "_suba_debug_tee", False):
        return
    _cur = getattr(_sys_cfg.stdout, "_log_path", None) or getattr(getattr(_sys_cfg.stdout, "_log", None), "name", None)
    _want = os.path.abspath(os.path.join(BASE_OUT_DIR, "log-colab.txt"))
    if not _cur or os.path.abspath(_cur) == _want:
        return
    if callable(globals().get("stop_debug_log")):
        try:
            globals()["stop_debug_log"](quiet=True)
        except TypeError:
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
    _inst = globals().get("_install_debug_log")
    if callable(_inst):
        try:
            _inst(lazy=True, announce=False)
        except TypeError:
            _inst()


_MANUAL_EP_OVERRIDE = False
_MANUAL_OUT_OVERRIDE = False
_SERIES_ENTRIES = []
_SERIES_NEEDS_SELECTION = False
_ACTIVE_SERIES_KEY = ""
_SERIES_KEY_ALIASES = {}


def _get_series_roots(plat=None):
    _p = PROFILES.get(PROFILE, {}) if isinstance(PROFILES, dict) else {}
    _pl = plat or _p.get("platform") or (
        "colab" if PROFILE == "colab" else ("kaggle" if PROFILE == "kaggle" else "local")
    )
    if _pl == "colab":
        _root = str(globals().get("DUANJU_ROOT") or "/content/drive/MyDrive/duanju").strip()
        return (
            resolve_existing_path(os.path.join(_root, "input")),
            resolve_existing_path(os.path.join(_root, "output")),
            False,
        )
    if _pl == "kaggle":
        return "/kaggle/input", "/kaggle/working/suba_hardsub", True
    return resolve_existing_path("input"), resolve_existing_path("output"), False


def apply_notebook_profile(name, preserve_overrides=False):
    global PROFILE, EPISODES_DIR, BASE_OUT_DIR, LOCAL_DIR, FPS, OCR_ENGINE, ROI, \
        MIN_CONF, UPSCALE, MAX_WIDTH, BATCH_SIZE, MIN_DUR, TEXT_GATE, \
        FRAME_DEDUPE_THRESHOLD, TRACK_FUZZY_MIN, WHISPER_ENABLED, ENABLE_FUNASR_VERIFY, \
        AUTO_PROBE_ROI, AUTO_GLOSSARY, AUTO_SYNC_SERIES, TRANSLATE_MODE, TRANSLATE_PROVIDER, TIPROUTER_ENABLED, TRANSLATE_ON_ERR, TRANSLATE_WORKERS, OCR_WORKERS, \
        OCR_COARSE_STRIDE, OCR_WINDOW_FRAMES, OCR_HWACCEL, OCR_MODEL_VERSION, \
        WHISPER_MODEL, WHISPER_BEAM, BLUR_MODE, BLUR_RADIUS, BLUR_TIME_PAD, ALWAYS_BLUR, \
        CRF, PARALLEL_OCR_WHISPER, VIDEO_CODEC, RENDER_WORKERS, NVENC_PRESET, NVENC_HWACCEL, \
        OUTPUT_FORMAT, SOFTSUB_CODEC, HARDSUB_SOURCE, KEEP_PER_EPISODE_MKV, \
        NVENC_CQ, NVENC_MAXRATE_FACTOR, NVENC_MIN_MAXRATE, \
        BITRATE_FACTOR, OCR_RESIZE_FILTER, \
        MULTI_SUBTITLE, NAMECARD_MODE, SUB_POS_MODE, LLAMA_CHUNK, PER_EP_DIR, \
        HARDSUB_EP_DIR, MERGED_DIR, WORK_DIR, CACHE_PATH, CACHE_PROV_PATH, _cache, _cache_prov, \
        _MANUAL_EP_OVERRIDE, _MANUAL_OUT_OVERRIDE
    PROFILE = name
    _p = PROFILES.get(PROFILE, {}) if isinstance(PROFILES, dict) else {}
    _manual_ep = bool(preserve_overrides and EPISODES_DIR != _TEMPLATE_DEFAULTS.get("EPISODES_DIR"))
    _manual_out = bool(preserve_overrides and BASE_OUT_DIR != _TEMPLATE_DEFAULTS.get("BASE_OUT_DIR"))
    _MANUAL_EP_OVERRIDE = _manual_ep
    _MANUAL_OUT_OVERRIDE = _manual_out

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
        _apply_val("OUTPUT_FORMAT", "output_format", str)
        _apply_val("SOFTSUB_CODEC", "softsub_codec", str)
        _apply_val("HARDSUB_SOURCE", "hardsub_source", str)
        _apply_val("KEEP_PER_EPISODE_MKV", "keep_per_episode_mkv", bool)
        _apply_val("AUTO_PROBE_ROI", "auto_probe_roi", bool)
        _apply_val("AUTO_GLOSSARY", "auto_glossary", bool)
        _apply_val("AUTO_SYNC_SERIES", "auto_sync_series", bool)
        _apply_val("TRANSLATE_MODE", "translate_mode", str)
        _apply_val("TRANSLATE_PROVIDER", "translate_provider", str)
        _apply_val("TIPROUTER_ENABLED", "tiprouter_enabled", bool)
        _apply_val("TRANSLATE_ON_ERR", "translate_on_err", str)
        _apply_val("TRANSLATE_WORKERS", "translate_workers", int)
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
        if not (os.environ.get("SUBA_CLI_MODE") == "1" and os.environ.get("SUBA_VERBOSE") != "1"):
            print("Profil:", PROFILE, "|", _p.get("note", ""))

    _dn = str(globals().get("DRAMA_NAME") or "").strip()
    _plat = _p.get("platform") or (
        "colab" if PROFILE == "colab" else ("kaggle" if PROFILE == "kaggle" else "local")
    )
    _in_root, _out_root, _kag = _get_series_roots(_plat)
    if _dn:
        if _plat == "colab":
            _root = str(globals().get("DUANJU_ROOT") or "/content/drive/MyDrive/duanju").strip()
            if not _manual_ep or not os.path.isdir(resolve_existing_path(EPISODES_DIR)):
                _b_in = find_bucketed_series_dir(_in_root, _dn, INPUT_BUCKETS)
                EPISODES_DIR = _b_in or resolve_existing_path(os.path.join(_root, "input", _dn))
            if not _manual_out:
                _b_out = find_bucketed_series_dir(_out_root, _dn, OUTPUT_BUCKETS)
                BASE_OUT_DIR = _b_out or os.path.join(resolve_existing_path(os.path.join(_root, "output")), _dn)
        elif _plat == "kaggle":
            if not _manual_ep or not os.path.isdir(resolve_existing_path(EPISODES_DIR)):
                EPISODES_DIR = resolve_existing_path(f"/kaggle/input/{_dn}")
            if not _manual_out:
                _b_out = find_bucketed_series_dir(_out_root, _dn, OUTPUT_BUCKETS)
                BASE_OUT_DIR = _b_out or f"/kaggle/working/suba_hardsub/{_dn}"
        else:
            if not _manual_ep or not os.path.isdir(resolve_existing_path(EPISODES_DIR)):
                _b_in = find_bucketed_series_dir(_in_root, _dn, INPUT_BUCKETS)
                _loc_cand = resolve_existing_path(os.path.join("input", _dn))
                EPISODES_DIR = _b_in or (_loc_cand if os.path.isdir(_loc_cand) else os.path.join("input", _dn))
            if not _manual_out:
                _b_out = find_bucketed_series_dir(_out_root, _dn, OUTPUT_BUCKETS)
                BASE_OUT_DIR = _b_out or os.path.join("output", _dn)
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
    _defer_root_dirs = (not _dn and not _manual_ep and not _manual_out and os.path.isdir(_in_root))
    if not _defer_root_dirs:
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


_COLAB_SECRET_CACHE = {}
_COLAB_USERDATA_UNAVAILABLE = False
_SECRET_LOCK = threading.Lock()


def _get_secret(name, fallback=""):
    global _COLAB_USERDATA_UNAVAILABLE
    if os.environ.get("SUBA_DISABLE_COLAB_USERDATA", "").strip().lower() in ("1", "true", "yes"):
        return (os.environ.get(name) or fallback or "").strip()
    if not _COLAB_USERDATA_UNAVAILABLE:
        with _SECRET_LOCK:
            has_cached = name in _COLAB_SECRET_CACHE
            cached = _COLAB_SECRET_CACHE.get(name) if has_cached else None
        if has_cached:
            if cached:
                return cached
        else:
            try:
                from google.colab import userdata
            except Exception:
                _COLAB_USERDATA_UNAVAILABLE = True
            else:
                try:
                    v = userdata.get(name)
                    val = str(v).strip() if v else ""
                except Exception:
                    val = ""
                with _SECRET_LOCK:
                    _COLAB_SECRET_CACHE[name] = val
                if val:
                    return val
    return (os.environ.get(name) or fallback or "").strip()


def _get_gemini_api_keys():
    import re as _re_gk
    keys = []
    seen = set()

    def _add(raw):
        for part in _re_gk.split(r"[,;\r\n]+", str(raw or "").strip()):
            k = part.strip()
            if k and k not in seen:
                seen.add(k)
                keys.append(k)

    _add(_get_secret("GEMINI_API_KEYS"))
    _add(_get_secret("GEMINI_API_KEY"))
    for idx in range(1, 11):
        _add(_get_secret(f"GEMINI_API_KEY_{idx}"))
    return keys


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
    gem_keys = _get_gemini_api_keys() if auto_extract else []
    gem_key = gem_keys[0] if gem_keys else ""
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
    if auto_extract and (ctx.get("title_id") or ctx.get("title_zh")) and callable(globals().get("maybe_rename_active_series")):
        maybe_rename_active_series(ctx)
    return ctx


refresh_drama_context(auto_extract=False)


def _pause_debug_log():
    import sys as _sys_p
    was_active = bool(getattr(_sys_p.stdout, "_suba_debug_tee", False))
    if was_active and callable(globals().get("stop_debug_log")):
        try:
            try:
                globals()["stop_debug_log"](quiet=True)
            except TypeError:
                globals()["stop_debug_log"]()
        except Exception:
            pass
    return was_active


def _resume_debug_log(was_active):
    if was_active and callable(globals().get("_install_debug_log")):
        try:
            try:
                globals()["_install_debug_log"](lazy=True, announce=False)
            except TypeError:
                globals()["_install_debug_log"]()
        except Exception:
            pass


def _set_active_series_paths(drama_name, ep_dir, out_dir, create_out_dirs=True):
    global DRAMA_NAME, EPISODES_DIR, BASE_OUT_DIR, PER_EP_DIR, HARDSUB_EP_DIR, MERGED_DIR, \
        WORK_DIR, CACHE_PATH, CACHE_PROV_PATH, _cache, _cache_prov, ROI, _ACTIVE_SERIES_KEY
    DRAMA_NAME = str(drama_name or "").strip()
    _ACTIVE_SERIES_KEY = DRAMA_NAME
    EPISODES_DIR = resolve_existing_path(ep_dir)
    BASE_OUT_DIR = out_dir
    PER_EP_DIR = os.path.join(BASE_OUT_DIR, "per_episode")
    HARDSUB_EP_DIR = os.path.join(BASE_OUT_DIR, "episodes_hardsub_id")
    MERGED_DIR = os.path.join(BASE_OUT_DIR, "merged")
    WORK_DIR = os.path.join(BASE_OUT_DIR, "work")
    CACHE_PATH = os.path.join(BASE_OUT_DIR, "translation_cache.json")
    CACHE_PROV_PATH = os.path.join(BASE_OUT_DIR, "translation_cache_prov.json")
    _sync_debug_log_dir()

    if create_out_dirs:
        for d in (PER_EP_DIR, HARDSUB_EP_DIR, MERGED_DIR, WORK_DIR):
            os.makedirs(d, exist_ok=True)

    _legacy_cache = os.path.join(WORK_DIR, "translate_cache.json")
    _cache = {}
    _load_cpath = CACHE_PATH if os.path.exists(CACHE_PATH) else _legacy_cache
    if os.path.exists(_load_cpath):
        try:
            with open(_load_cpath, encoding="utf-8") as f:
                _cache = json.load(f)
        except Exception:
            _cache = {}

    _legacy_prov = os.path.join(WORK_DIR, "translate_cache_prov.json")
    _cache_prov = {}
    _load_ppath = CACHE_PROV_PATH if os.path.exists(CACHE_PROV_PATH) else _legacy_prov
    if os.path.exists(_load_ppath):
        try:
            with open(_load_ppath, encoding="utf-8") as f:
                _cache_prov = json.load(f)
        except Exception:
            _cache_prov = {}

    _p = PROFILES.get(PROFILE, {}) if isinstance(PROFILES, dict) else {}
    ROI = tuple(_p.get("roi") or _TEMPLATE_DEFAULTS["ROI"])
    if create_out_dirs or os.path.isdir(BASE_OUT_DIR):
        refresh_drama_context(auto_extract=False)
    else:
        globals()["DRAMA_CONTEXT"] = {}
        globals()["GLOSSARY_NAMES"] = {}
        globals()["NAME_OVERRIDES"] = {}
        globals()["ROLE_WORDS"] = _DEFAULT_ROLE_WORDS
        globals()["GLOSSARY_HASH"] = "default"


def sync_all_series(quiet=False):
    global _SERIES_ENTRIES
    in_root, out_root, kaggle_mode = _get_series_roots()
    was_log = _pause_debug_log()
    try:
        res = sync_series_buckets(
            in_root,
            out_root,
            kaggle_mode=kaggle_mode,
            move_input=not kaggle_mode,
            move_output=True,
            log_fn=globals().get("dlog") if quiet else print,
        )
    finally:
        _SERIES_ENTRIES = res.get("entries", []) if "res" in locals() else []
        if DRAMA_NAME:
            _hit = next((e for e in _SERIES_ENTRIES if e["key"].lower() == DRAMA_NAME.lower() or e["name"].lower() == DRAMA_NAME.lower()), None)
            if _hit:
                _want_out = _hit["output_dir"] or os.path.join(out_root, "ON-PROGRESS", _hit["name"])
                _set_active_series_paths(_hit["name"], _hit["input_dir"], _want_out, create_out_dirs=bool(_hit["output_dir"]))
        _resume_debug_log(was_log)
    if not quiet:
        _mi, _mo, _cf = len(res["moved_input"]), len(res["moved_output"]), len(res["conflicts"])
        print(f"[sync] selesai: {len(_SERIES_ENTRIES)} series | pindah input={_mi}, output={_mo}, konflik={_cf}", flush=True)
    return res


def _record_source_folder_in_ctx(out_dir, source_folder):
    ctx_path = os.path.join(out_dir, "drama_context.yaml")
    if not os.path.isfile(ctx_path) or not source_folder:
        return
    try:
        import yaml
        with open(ctx_path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if isinstance(data, dict) and data.get("source_folder") != source_folder:
            data["source_folder"] = source_folder
            tmp = ctx_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
            os.replace(tmp, ctx_path)
    except Exception:
        pass


def maybe_rename_active_series(ctx=None):
    """Rename active series input/output folders to resolved drama_context title."""
    if not globals().get("AUTO_RENAME_SERIES", True):
        return False
    if globals().get("_MANUAL_EP_OVERRIDE") or globals().get("_MANUAL_OUT_OVERRIDE"):
        return False
    old_name = str(globals().get("DRAMA_NAME") or "").strip()
    if not old_name:
        return False
    ctx_obj = ctx if isinstance(ctx, dict) else (globals().get("DRAMA_CONTEXT") or {})
    target_title = sanitize_title_name(ctx_obj.get("title_id")) or sanitize_title_name(ctx_obj.get("title_zh"))
    if not target_title or target_title.lower() == old_name.lower():
        return False

    in_root, out_root, kaggle_mode = _get_series_roots()
    cur_in = globals().get("EPISODES_DIR") or ""
    cur_out = globals().get("BASE_OUT_DIR") or ""
    if not cur_out:
        return False

    def _local_ep_dir_for(nm):
        fn = globals().get("local_episodes_dir")
        ld = globals().get("LOCAL_DIR", "/content/suba_local")
        if callable(fn):
            return fn(ld, nm)
        import re as _re_loc
        safe = _re_loc.sub(r"[^A-Za-z0-9._-]+", "_", nm).strip("._-")[:48] or "series"
        dig = hashlib.sha1(nm.encode("utf-8")).hexdigest()[:8]
        return os.path.join(ld, "episodes", f"{safe}_{dig}")

    old_local = _local_ep_dir_for(old_name)
    was_log = _pause_debug_log()
    try:
        final_name, new_in, new_out, renamed = rename_series_dirs(
            old_name,
            target_title,
            in_root,
            out_root,
            cur_in,
            cur_out,
            kaggle_mode=kaggle_mode,
            log_fn=globals().get("dlog") or print,
        )
        if not renamed:
            return False
        if kaggle_mode and new_out and os.path.isdir(new_out):
            _record_source_folder_in_ctx(new_out, old_name)

        new_local = _local_ep_dir_for(final_name)
        if old_local and new_local and os.path.isdir(old_local) and not os.path.exists(new_local):
            try:
                import shutil as _sh_loc
                os.makedirs(os.path.dirname(new_local), exist_ok=True)
                _sh_loc.move(old_local, new_local)
            except OSError:
                pass

        _SERIES_KEY_ALIASES[old_name.lower()] = final_name
        for _se in (globals().get("_SERIES_ENTRIES") or ()):
            if (_se.get("name") or "").lower() == old_name.lower() or (_se.get("key") or "").lower() == old_name.lower():
                _se["name"] = final_name
                _se["key"] = final_name
                _se["input_dir"] = new_in
                _se["output_dir"] = new_out
                if callable(globals().get("format_series_label")):
                    _se["label"] = format_series_label(_se)

        _set_active_series_paths(final_name, new_in, new_out, create_out_dirs=os.path.isdir(new_out))
    finally:
        _resume_debug_log(was_log)
    print(f"[rename] Folder series otomatis diubah: '{old_name}' -> '{final_name}'", flush=True)
    return True


def select_series(key_or_name):
    global _SERIES_NEEDS_SELECTION, _ACTIVE_SERIES_KEY
    key = str(key_or_name or "").strip()
    if not key or key == SERIES_PLACEHOLDER:
        _SERIES_NEEDS_SELECTION = True
        _ACTIVE_SERIES_KEY = ""
        return None
    key = _SERIES_KEY_ALIASES.get(key.lower(), key)
    in_root, out_root, kaggle_mode = _get_series_roots()
    if not _SERIES_ENTRIES:
        globals()["_SERIES_ENTRIES"] = discover_series(in_root, out_root, kaggle_mode=kaggle_mode)
    hit = next(
        (e for e in _SERIES_ENTRIES if e["key"].lower() == key.lower() or e["name"].lower() == key.lower()),
        None,
    )
    if not hit:
        raise RuntimeError(f"Series '{key}' tidak ditemukan di {in_root}")
    if not kaggle_mode and hit.get("input_dir") and not os.path.isdir(hit["input_dir"]):
        for _ib in ("DONE", "ON-PROGRESS", "WAITING"):
            _cand_in = os.path.join(in_root, _ib, hit["name"])
            if os.path.isdir(_cand_in):
                hit["input_dir"] = _cand_in
                break
    _done_out = os.path.join(out_root, "DONE", hit["name"])
    if os.path.isdir(_done_out):
        hit["output_dir"] = _done_out
        hit["status"] = "DONE"
    elif hit.get("output_dir") and not os.path.isdir(hit["output_dir"]):
        _prog_out = os.path.join(out_root, "ON-PROGRESS", hit["name"])
        if os.path.isdir(_prog_out):
            hit["output_dir"] = _prog_out
    _SERIES_NEEDS_SELECTION = False
    target_out = hit["output_dir"] or os.path.join(out_root, "ON-PROGRESS", hit["name"])
    _set_active_series_paths(
        hit["name"],
        hit["input_dir"],
        target_out,
        create_out_dirs=bool(hit["output_dir"]),
    )
    return hit


def require_series_selected(stage_name=""):
    if globals().get("_SERIES_NEEDS_SELECTION"):
        tag = f" ({stage_name})" if stage_name else ""
        raise RuntimeError(
            f"Series belum dipilih{tag}: pilih salah satu series di dropdown Cell 2 (Konfigurasi Drama) "
            "atau isi DRAMA_NAME secara manual sebelum menjalankan cell ini."
        )
    return True


def ensure_series_on_progress(stage_name=""):
    require_series_selected(stage_name)
    if globals().get("_MANUAL_EP_OVERRIDE") or globals().get("_MANUAL_OUT_OVERRIDE"):
        return False
    dn = str(globals().get("DRAMA_NAME") or "").strip()
    if not dn:
        return False
    in_root, out_root, kaggle_mode = _get_series_roots()
    was_log = _pause_debug_log()
    moved = False
    try:
        new_in, new_out, moved = promote_series_to_on_progress(
            dn,
            in_root,
            out_root,
            EPISODES_DIR,
            BASE_OUT_DIR,
            kaggle_mode=kaggle_mode,
            log_fn=globals().get("dlog") or print,
        )
        for _se in (globals().get("_SERIES_ENTRIES") or ()):
            if (_se.get("name") or "").lower() == dn.lower() or (_se.get("key") or "").lower() == dn.lower():
                _se["input_dir"] = new_in
                _se["output_dir"] = new_out
                if _se.get("status") == "WAITING":
                    _se["status"] = "ON-PROGRESS"
        if os.path.abspath(new_in) != os.path.abspath(EPISODES_DIR) or os.path.abspath(new_out) != os.path.abspath(BASE_OUT_DIR) or not os.path.isdir(PER_EP_DIR):
            _set_active_series_paths(dn, new_in, new_out, create_out_dirs=True)
    finally:
        _resume_debug_log(was_log)
    return moved


def sync_active_series_done(stage_name=""):
    if globals().get("_MANUAL_EP_OVERRIDE") or globals().get("_MANUAL_OUT_OVERRIDE"):
        return None
    dn = str(globals().get("DRAMA_NAME") or "").strip()
    if not dn:
        return None
    in_root, out_root, kaggle_mode = _get_series_roots()
    was_log = _pause_debug_log()
    res = None
    try:
        res = sync_series_buckets(
            in_root,
            out_root,
            kaggle_mode=kaggle_mode,
            move_input=not kaggle_mode,
            move_output=True,
            log_fn=globals().get("dlog") or print,
            target_names=[dn],
        )
        _new_entries = res.get("entries", [])
        if _new_entries:
            _by_key = {
                (e.get("key") or e.get("name") or "").lower(): e
                for e in (globals().get("_SERIES_ENTRIES") or [])
            }
            for _ne in _new_entries:
                _k = (_ne.get("key") or _ne.get("name") or "").lower()
                if _k:
                    _by_key[_k] = _ne
            _merged_entries = list(_by_key.values())
            _merged_entries.sort(key=lambda e: (STATUS_ORDER.get(e.get("status"), 9), (e.get("name") or "").lower()))
            globals()["_SERIES_ENTRIES"] = _merged_entries
        hit = next((e for e in _new_entries if e["name"].lower() == dn.lower() or e["key"].lower() == dn.lower()), None)
        if hit:
            want_out = hit["output_dir"] or os.path.join(out_root, "ON-PROGRESS", hit["name"])
            _set_active_series_paths(hit["name"], hit["input_dir"], want_out, create_out_dirs=bool(hit["output_dir"]))
    finally:
        _resume_debug_log(was_log)
    return res


def _is_interactive_notebook():
    try:
        from IPython import get_ipython
        ip = get_ipython()
        return ip is not None and "IPKernelApp" in getattr(ip, "config", {})
    except Exception:
        return False


def build_series_picker_ui():
    if not _is_interactive_notebook():
        return None
    try:
        import ipywidgets as widgets
        from IPython.display import display
    except Exception:
        return None

    in_root, out_root, kaggle_mode = _get_series_roots()
    filter_opts = ["Semua", "Aktif (ON-PROGRESS + WAITING)", "ON-PROGRESS", "WAITING", "DONE"]
    w_header = widgets.HTML()
    w_filter = widgets.Dropdown(
        options=filter_opts,
        value="Semua",
        description="Filter:",
        style={"description_width": "52px"},
        layout=widgets.Layout(flex="1 1 240px", min_width="200px"),
    )
    w_series = widgets.Dropdown(
        options=[("-- Pilih Series --", SERIES_PLACEHOLDER)],
        value=SERIES_PLACEHOLDER,
        description="Series:",
        style={"description_width": "52px"},
        layout=widgets.Layout(width="100%"),
    )
    w_btn = widgets.Button(
        description="Sync & Refresh",
        button_style="info",
        icon="refresh",
        layout=widgets.Layout(width="145px", flex="0 0 auto"),
    )
    w_info = widgets.HTML()

    def _render_header():
        c_prog = sum(1 for e in _SERIES_ENTRIES if e.get("status") == "ON-PROGRESS")
        c_wait = sum(1 for e in _SERIES_ENTRIES if e.get("status") == "WAITING")
        c_done = sum(1 for e in _SERIES_ENTRIES if e.get("status") == "DONE")
        w_header.value = (
            "<div style='display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;margin-bottom:2px'>"
            "<span style='font-size:13.5px;font-weight:600'>Pemilih Series Drama</span>"
            "<span style='font-size:12px'>"
            f"<span style='padding:2px 7px;border-radius:4px;background:rgba(243,156,18,0.18);margin-right:4px'>ON-PROGRESS: <b>{c_prog}</b></span>"
            f"<span style='padding:2px 7px;border-radius:4px;background:rgba(52,152,219,0.18);margin-right:4px'>WAITING: <b>{c_wait}</b></span>"
            f"<span style='padding:2px 7px;border-radius:4px;background:rgba(39,174,96,0.18)'>DONE: <b>{c_done}</b></span>"
            "</span></div>"
        )

    def _render_info(entry=None):
        _render_header()
        box_css = (
            "padding:8px 10px;background:rgba(128,128,128,0.10);"
            "border-radius:6px;font-size:12.5px;line-height:1.55"
        )
        if entry is None:
            w_info.value = (
                f"<div style='{box_css}'>"
                f"<b>Status:</b> Belum ada series dipilih "
                f"(<code>{len(_SERIES_ENTRIES)}</code> series terdeteksi). "
                "Pilih salah satu series di dropdown sebelum menjalankan Cell 3–9."
                "</div>"
            )
            return
        st = entry.get("status", "WAITING")
        st_bg = (
            "rgba(39,174,96,0.22)" if st == "DONE"
            else ("rgba(243,156,18,0.22)" if st == "ON-PROGRESS" else "rgba(52,152,219,0.22)")
        )
        conf_note = " <span style='color:#e74c3c;font-weight:600'>[KONFLIK BUCKET — cek folder]</span>" if entry.get("conflict") else ""
        w_info.value = (
            f"<div style='{box_css}'>"
            f"<div><b>Aktif:</b> <code>{entry['name']}</code> "
            f"<span style='padding:1px 6px;border-radius:4px;background:{st_bg};font-weight:600'>{st}</span>{conf_note}</div>"
            f"<div style='word-break:break-all'><b>Input:</b> <code>{EPISODES_DIR}</code></div>"
            f"<div style='word-break:break-all'><b>Output:</b> <code>{BASE_OUT_DIR}</code></div>"
            f"<div><b>Progres:</b> {entry['total_eps']} ep | OCR {entry['ocr_done']} · TR {entry['tr_done']} · "
            f"Render {entry['render_done']} · Merge SRT {'Ya' if entry['merged_srt'] else 'Belum'} · "
            f"Merge Video {'Ya' if entry['merged_video'] else 'Belum'}</div>"
            "</div>"
        )

    def _populate(preserve_key=None):
        filtered = filter_series_entries(_SERIES_ENTRIES, w_filter.value)
        opts = [("-- Pilih Series --", SERIES_PLACEHOLDER)] + [(e["label"], e["key"]) for e in filtered]
        valid_keys = {k for _, k in opts}
        cur_val = preserve_key if preserve_key in valid_keys else SERIES_PLACEHOLDER
        w_series.options = opts
        w_series.value = cur_val
        hit = next((e for e in _SERIES_ENTRIES if e["key"] == cur_val), None) if cur_val != SERIES_PLACEHOLDER else None
        _render_info(hit)

    def _on_filter_change(change):
        if change.get("name") == "value":
            _populate(preserve_key=w_series.value)

    def _on_series_change(change):
        if change.get("name") != "value":
            return
        val = change.get("new")
        hit = select_series(val)
        _render_info(hit)

    def _on_sync_click(_btn):
        w_btn.disabled = True
        try:
            sync_all_series(quiet=True)
            _populate(preserve_key=DRAMA_NAME or w_series.value)
        finally:
            w_btn.disabled = False

    w_filter.observe(_on_filter_change, names="value")
    w_series.observe(_on_series_change, names="value")
    w_btn.on_click(_on_sync_click)

    _populate(preserve_key=DRAMA_NAME or SERIES_PLACEHOLDER)
    top_row = widgets.HBox(
        [w_filter, w_btn],
        layout=widgets.Layout(width="100%", align_items="center", grid_gap="8px", flex_flow="row wrap"),
    )
    box = widgets.VBox(
        [w_header, top_row, w_series, w_info],
        layout=widgets.Layout(
            width="100%",
            max_width="740px",
            padding="12px",
            border="1px solid rgba(128,128,128,0.3)",
            border_radius="8px",
            grid_gap="8px",
        ),
    )
    display(box)
    return box


_CACHE_LOCK = threading.RLock()


def save_cache():
    with _CACHE_LOCK:
        _tid = f"{os.getpid()}.{threading.get_ident()}"
        tmp = f"{CACHE_PATH}.{_tid}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_cache, f, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp, CACHE_PATH)
        tmp = f"{CACHE_PROV_PATH}.{_tid}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_cache_prov, f, ensure_ascii=False, separators=(",", ":"))
        os.replace(tmp, CACHE_PROV_PATH)

_picker_ui_cfg = None
_in_root_cfg, _out_root_cfg, _kag_cfg = _get_series_roots()
if not _MANUAL_EP_OVERRIDE and MAX_EPISODES != 0 and os.path.isdir(_in_root_cfg):
    if globals().get("AUTO_SYNC_SERIES", True):
        _sync_res_cfg = sync_all_series(quiet=True)
        for _cn in _sync_res_cfg.get("conflicts", []):
            print(f"[sync] PERINGATAN konflik bucket pada series '{_cn}' — dilewati", flush=True)
    else:
        _SERIES_ENTRIES = discover_series(_in_root_cfg, _out_root_cfg, kaggle_mode=_kag_cfg)
    _dn_cfg = str(globals().get("DRAMA_NAME") or "").strip()
    if _dn_cfg:
        _hit_cfg = next((e for e in _SERIES_ENTRIES if e["key"].lower() == _dn_cfg.lower() or e["name"].lower() == _dn_cfg.lower()), None)
        if _hit_cfg:
            _want_out_cfg = _hit_cfg["output_dir"] or os.path.join(_out_root_cfg, "ON-PROGRESS", _hit_cfg["name"])
            _set_active_series_paths(_hit_cfg["name"], _hit_cfg["input_dir"], _want_out_cfg, create_out_dirs=bool(_hit_cfg["output_dir"]))
        _SERIES_NEEDS_SELECTION = False
    elif _SERIES_ENTRIES:
        _SERIES_NEEDS_SELECTION = True
    _picker_ui_cfg = None if os.environ.get("SUBA_CLI_MODE") == "1" else build_series_picker_ui()

_n_vid_cfg = len(list_episode_videos(EPISODES_DIR, MAX_EPISODES)) if (MAX_EPISODES != 0 and not _SERIES_NEEDS_SELECTION) else 0
_n_img_cfg = len(find_context_images(EPISODES_DIR)) if not _SERIES_NEEDS_SELECTION else 0
_n_meta_cfg = len(find_context_metadata_files(EPISODES_DIR)) if (not _SERIES_NEEDS_SELECTION and "find_context_metadata_files" in globals()) else 0
_cli_quiet_cfg = (os.environ.get("SUBA_CLI_MODE") == "1" and os.environ.get("SUBA_VERBOSE") != "1")
if _picker_ui_cfg is None and not _cli_quiet_cfg:
    if _SERIES_NEEDS_SELECTION:
        print(f"Series terdeteksi    : {len(_SERIES_ENTRIES)} folder di {_in_root_cfg}")
        print("Status pilihan       : BELUM DIPILIH — pilih series di dropdown di atas sebelum lanjut ke Cell 3–9.")
    else:
        print("Episodes dir         :", EPISODES_DIR, "| ada:" if os.path.isdir(EPISODES_DIR) else "| TIDAK ADA!")
        print("Video ditemukan      :", _n_vid_cfg, "| metadata:", _n_meta_cfg, "| gambar konteks:", _n_img_cfg)
        print("Per-episode SRT/JSON :", PER_EP_DIR)
        print("Hardsub ID dir       :", HARDSUB_EP_DIR)
        print("Merged dir           :", MERGED_DIR)
        print("Blur mode            :", BLUR_MODE, "| always:", ALWAYS_BLUR)
        print("cache terjemahan dimuat:", len(_cache), "entri")
