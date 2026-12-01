import hashlib, json, os, time

# @include drama_context.py

STAGE_TIMES = {
    "extract": 0.0, "ocr": 0.0, "whisper": 0.0,
    "rescan": 0.0, "fusi": 0.0, "translate": 0.0, "render": 0.0,
}
_PIPELINE_T0 = time.time()
DROPPED = {}
LINES = {}

# ================= PILIH PROFIL =================
# Profil menyesuaikan device: colab / kaggle / pc / vm / instabox.
# Generator (build_colab_nb.py --profile) mengisi PROFILES + PROFILE di
# bawah ini; kalau cell ini dijalankan apa adanya, yang dipakai adalah
# nilai default profil colab. Ganti PROFILE lalu jalankan ulang cell ini
# untuk pindah profil tanpa generate ulang. Ganti profil = fingerprint
# berubah = cache/checkpoint lama tidak dipakai.
PROFILE = "colab"  # __PROFILE_NAME__
PROFILES = {}  # __PROFILES_JSON__

# ================= EDIT BAGIAN INI (default profil colab) =================
DRAMA_NAME = ""         # isi nama folder drama di input/<DRAMA_NAME>/ untuk auto-path & auto-konteks
DUANJU_ROOT = "/content/drive/MyDrive/duanju"
AUTO_DRAMA_CONTEXT = True
DRAMA_CONTEXT = {}
EPISODES_DIR = "/content/drive/MyDrive/duanju/episodes"
BASE_OUT_DIR = "/content/drive/MyDrive/duanju/suba_hardsub"
# Scratch di disk lokal (BUKAN Drive): salinan episode + frame hasil
# extract. Drive yang di-mount (FUSE) lambat untuk baca/tulis sekuensial
# (extract ep 1: 35,1 dtk dari Drive vs 0,8 dtk dari disk lokal).
LOCAL_DIR = "/content/suba_local"
MAX_EPISODES = 200

# --- Parameter OCR ---
FPS = 1.0               # semua profil 1,0 fps sejak 2026-11-29 (akurasi OCR
                        # diprioritaskan di atas waktu proses, keputusan
                        # operator; dulu 0,5 fps sejak 2026-11-28, D8 ditutup)
# Mesin OCR (dari profil, lihat profiles.yaml):
#   rapidocr3-gpu = RapidOCR 3.x + onnxruntime-gpu, colab/kaggle (angka nyata: lihat docs/PERFORMANCE.md).
#   rapidocr1-cpu = rapidocr-onnxruntime 1.2.3 CPU, pc/vm/instabox.
OCR_ENGINE = "rapidocr3-gpu"
ROI = (0.05, 0.55, 0.95, 0.93)   # (x_min, y_min, x_max, y_max) rasio 0.0 - 1.0
MIN_CONF = 0.55         # nilai hasil tuning episode 1 di Colab
UPSCALE = 3             # nilai hasil tuning episode 1 di Colab
OCR_RESIZE_FILTER = "lanczos"  # "lanczos" atau "bilinear" untuk uji A/B upscale OCR
MAX_WIDTH = 1080        # frame lebih lebar dari ini di-resize sebelum crop
BATCH_SIZE = 8          # frame per panggilan OCR (det per frame, rec satu batch)
MIN_DUR = 0.35          # segmen lebih pendek dari ini dibuang
TEXT_GATE = True        # skip frame tanpa teks putih terang (hemat ~70% OCR)
TEXT_GATE_MIN_BRIGHT = 0.05
FRAME_DEDUPE_THRESHOLD = 2.0  # ambang selisih piksel ROI grayscale 64x16 untuk dedupe
PARALLEL_OCR_WHISPER = True   # Colab 2 vCPU terukur: paralel 55,0 vs berurutan 58,0 dtk/mnt (lihat docs/PERFORMANCE.md)
CHUNK_SECONDS = 600     # checkpoint OCR per chunk, aman di-interrupt

# --- Parameter Whisper (timing) ---
# Whisper HANYA dipakai buat timing + cadangan; teks tetap dari OCR.
# Colab: large-v3-turbo beam 5 (kembali ke pra-D8, 2026-11-29).
# Lokal (pc/vm/instabox) + Kaggle: "small" beam 1 (greedy) — di CPU
# small ~4-6x lebih cepat dari large-v3-turbo.
WHISPER_MODEL = "large-v3-turbo"
WHISPER_BEAM = 5        # beam 5 = default pra-D8 untuk large-v3-turbo
WHISPER_LANG = "zh"

# --- Parameter Re-scan (baris hilang) ---
# Segmen Whisper-only (suara ada, OCR tidak menemukan teks) di-OCR ulang
# dengan sampling rapat di sekitar intervalnya + upscale lebih besar.
# Kasus nyata: 睡了 (2 karakter kecil, ~5,5 dtk) dan 干杯 (transisi 55 dtk)
# lolos dari sampling 0,5 fps.
RESCAN_STEP = 0.25      # langkah sampling re-scan (detik)
RESCAN_PAD = 0.2        # perluasan interval re-scan di kedua ujung
RESCAN_UPSCALE = 4      # upscale re-scan (lebih besar dari UPSCALE=3)
RESCAN_MIN_DUR = 0.2    # segmen Whisper-only lebih pendek dari ini tidak di-rescan

# --- Parameter Blur & Hardsub ---
# "none"    = tanpa blur (V0) — subtitle ID dibakar apa adanya, paling cepat
# "static"  = 1 band vertikal FIXED + time-gate (blur hanya nyala saat ada teks) -> murah
# "dynamic" = box per segmen (tinggi dikunci ke band) -> presisi, tapi N crop+blur+overlay
# Default none (V0) sejak 2026-11-28, keputusan operator setelah perbandingan
# V0/static/box: V0 tercepat (32,3 dtk vs static 41,2 di T4) dan teks Mandarin
# yang bertabrakan dengan sub ID diterima sebagai trade-off.
BLUR_MODE = "none"
ALWAYS_BLUR = True      # True: band selalu blur (OCR miss tidak bikin Mandarin bocor)
BLUR_MAX_SEGMENTS = 120 # batas segmen untuk mode dynamic; di atas ini jatuh ke static
OUTPUT_720P = False     # output ukuran asli (1080p), keputusan 2026-11-29:
                        # Colab HEVC CQ 28, lokal H.264 CRF 26; 720p lama
                        # (sisi panjang 1280) sudah digantikan output native
VIDEO_CODEC = "hevc"    # pilihan: hevc (sesuai riset & input HEVC), h264 (kompatibilitas WA/Android)
NVENC_CQ = None         # None = otomatis (28 untuk hevc, 24 untuk h264) sesuai riset kualitas-ukuran
BITRATE_FACTOR = 0      # 0 = mode kualitas konstan CQ/CRF (tanpa batas bitrate); >0 = batasi target bitrate
CRF = 26                # fallback libx264 (lokal/Colab tanpa NVENC); profiles.yaml dapat menimpa
BLUR_RADIUS = 20        # 12 terlalu lemah: glyph putih di latar gelap masih
                        # kelihatan sebagai bercak; 20 + power 3 menghilangkannya
BLUR_TIME_PAD = 0.4     # dynamic: jendela blur diperlebar ±0.4 detik supaya
                        # tidak miss kalau timing OCR meleset sedikit
BLUR_PAD_X = 0.02
BLUR_PAD_Y = 0.012
PROGRESS_PCT = 10       # print progress ffmpeg tiap N persen
FONT_NAME = "Noto Sans"

# --- Parameter Translate (rantai free-first, verdict 2026-11-29) ---
# Rantai: llama-3.3-70b (Cloudflare, gratis) -> Gemini 3.5-flash-lite ->
# 3.1-flash-lite -> flash-lite-latest (Google, gratis) -> step-3.7-flash
# (TipRouter, berbayar) -> daftar review. Satu request per episode, cap
# 300 baris per request (teruji 300/300 di ketiga model; episode lebih
# panjang dipotong per 300, tiap chunk lewat rantai yang sama). Retry
# sekali setelah 8 dtk (503/500/timeout); 429 = jeda 60 dtk, tiga kali
# berturut = sisa sesi (mark_429 di cell translate). Key dari Colab Secrets
# — tidak pernah ditulis di notebook:
# CF_API_TOKEN (Cloudflare), GEMINI_API_KEY (Google), TIPROUTER_API_KEY
# (TipRouter, sudah ada). operator yang menambahkan key yang belum ada.
# URL Llama dibangun dari Colab Secret CF_ACCOUNT_ID (lihat _get_secret di
# bawah) — account ID tidak ditulis di repo.
CF_API_URL = ""
LLAMA_MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
LLAMA_MAX_TOKENS = 4096
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-flash-lite-latest"]
# Domain API resmi memang "ciprouter" walau nama produk TipRouter. Jangan "dikoreksi".
TIPROUTER_URL = "https://api.ciprouter.com/v1/chat/completions"
STEP_MODEL = "step-3.7-flash"
TRANSLATE_CHUNK = 300    # baris per request (satu request per episode kalau <= 300)
TRANSLATE_BISECT_MIN = 25  # pecah chunk sampai ukuran ini kalau jumlah baris LLM meleset
TRANSLATE_TIMEOUT = 120  # detik per request
TRANSLATE_RETRY_DELAY = 8  # detik sebelum retry sekali (503/500/timeout)
PASSTHROUGH_MIN_LEN = 5  # baris non-Mandarin lebih pendek dari ini dibuang sebagai noise OCR
# Glosarium per drama (YAML): pisahkan nama/istilah khusus drama dari kode.
GLOSSARY_FILE = "glossary/default.yaml"
_DEFAULT_ROLE_WORDS = ("总裁", "董事长", "总经理", "副总裁", "集团", "董事", "总裁夫人")


def _resolve_glossary_path(path):
    if not path:
        return ""
    if os.path.exists(path):
        return path
    # Coba relatif terhadap root repo kalau dijalankan dari subfolder (mis. notebook/)
    for base in (os.getcwd(), os.path.dirname(os.getcwd())):
        cand = os.path.join(base, path)
        if os.path.exists(cand):
            return cand
    return path


def load_glossary(path=None):
    """Muat glosarium YAML. Return (names, overrides, role_words)."""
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
    """Hash SHA-256 isi file glosarium untuk fingerprint resume."""
    p = _resolve_glossary_path(path or GLOSSARY_FILE)
    if p and os.path.exists(p):
        with open(p, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]
    return "default"


GLOSSARY_NAMES, NAME_OVERRIDES, ROLE_WORDS = load_glossary(GLOSSARY_FILE)
GLOSSARY_HASH = glossary_hash(GLOSSARY_FILE)
# API key hanya dari Colab Secret / env var (lihat _get_secret).
TIPROUTER_API_KEY = ""   # JANGAN tulis key di sini; pakai Colab Secrets atau env var
# ===================================================

# --- Terapkan profil (menimpa nilai default di atas) ---
# Fungsi supaya cell GUI Gradio bisa ganti profil dari dropdown tanpa
# jalankan ulang cell config: set semua setting + hitung ulang dir +
# muat ulang cache dari dir baru. Ganti profil = fingerprint berubah =
# cache/checkpoint lama tidak dipakai.
def apply_notebook_profile(name):
    global PROFILE, EPISODES_DIR, BASE_OUT_DIR, LOCAL_DIR, FPS, OCR_ENGINE, ROI, \
        MIN_CONF, UPSCALE, MAX_WIDTH, BATCH_SIZE, MIN_DUR, WHISPER_MODEL, WHISPER_BEAM, \
        BLUR_MODE, BLUR_RADIUS, BLUR_TIME_PAD, ALWAYS_BLUR, CRF, PARALLEL_OCR_WHISPER, \
        VIDEO_CODEC, NVENC_CQ, BITRATE_FACTOR, OCR_RESIZE_FILTER, PER_EP_DIR, \
        HARDSUB_EP_DIR, MERGED_DIR, WORK_DIR, CACHE_PATH, CACHE_PROV_PATH, _cache, _cache_prov
    PROFILE = name
    _p = PROFILES.get(PROFILE, {}) if isinstance(PROFILES, dict) else {}
    if _p:
        EPISODES_DIR = _p.get("episodes_dir", EPISODES_DIR)
        BASE_OUT_DIR = _p.get("base_out_dir", BASE_OUT_DIR)
        LOCAL_DIR = _p.get("local_dir", LOCAL_DIR)
        FPS = float(_p.get("fps", FPS))
        OCR_ENGINE = _p.get("ocr_engine", OCR_ENGINE)
        ROI = tuple(_p.get("roi", ROI))
        MIN_CONF = float(_p.get("min_conf", MIN_CONF))
        UPSCALE = int(_p.get("upscale", UPSCALE))
        MAX_WIDTH = int(_p.get("max_width", MAX_WIDTH))
        BATCH_SIZE = int(_p.get("batch_size", BATCH_SIZE))
        MIN_DUR = float(_p.get("min_dur", MIN_DUR))
        WHISPER_MODEL = _p.get("whisper_model", WHISPER_MODEL)
        WHISPER_BEAM = int(_p.get("whisper_beam", WHISPER_BEAM))
        BLUR_MODE = _p.get("blur_mode", BLUR_MODE)
        BLUR_RADIUS = int(_p.get("blur_radius", BLUR_RADIUS))
        BLUR_TIME_PAD = float(_p.get("blur_time_pad", BLUR_TIME_PAD))
        ALWAYS_BLUR = bool(_p.get("always_blur", ALWAYS_BLUR))
        CRF = int(_p.get("crf", CRF))
        if "parallel_ocr_whisper" in _p:
            PARALLEL_OCR_WHISPER = bool(_p["parallel_ocr_whisper"])
        if "video_codec" in _p:
            VIDEO_CODEC = str(_p["video_codec"])
        if "nvenc_cq" in _p:
            NVENC_CQ = _p["nvenc_cq"]
        if "bitrate_factor" in _p:
            BITRATE_FACTOR = float(_p["bitrate_factor"])
        if "ocr_resize_filter" in _p:
            OCR_RESIZE_FILTER = str(_p["ocr_resize_filter"])
        print("Profil:", PROFILE, "|", _p.get("note", ""))
    _dn = str(globals().get("DRAMA_NAME") or "").strip()
    if _dn:
        _plat = _p.get("platform") or (
            "colab" if PROFILE == "colab" else ("kaggle" if PROFILE == "kaggle" else "local")
        )
        if _plat == "colab":
            _root = str(globals().get("DUANJU_ROOT") or "/content/drive/MyDrive/duanju").strip()
            EPISODES_DIR = os.path.join(_root, "input", _dn)
            BASE_OUT_DIR = os.path.join(_root, "output", _dn)
        elif _plat == "kaggle":
            EPISODES_DIR = f"/kaggle/input/{_dn}"
            BASE_OUT_DIR = f"/kaggle/working/suba_hardsub/{_dn}"
        else:
            EPISODES_DIR = os.path.join("input", _dn)
            BASE_OUT_DIR = os.path.join("output", _dn)
    PER_EP_DIR = os.path.join(BASE_OUT_DIR, "per_episode")
    HARDSUB_EP_DIR = os.path.join(BASE_OUT_DIR, "episodes_hardsub_id")
    MERGED_DIR = os.path.join(BASE_OUT_DIR, "merged")
    WORK_DIR = os.path.join(BASE_OUT_DIR, "work")
    CACHE_PATH = os.path.join(BASE_OUT_DIR, "translation_cache.json")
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


apply_notebook_profile(PROFILE)


# ---- API key: Colab Secret > env > cell konfigurasi ----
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

# Token HF opsional: hilangkan warning unauthenticated & percepat unduh Whisper.
_hf_tok = _get_secret("HF_TOKEN")
if _hf_tok:
    os.environ["HF_TOKEN"] = _hf_tok

# Account ID Cloudflare dari secret, bukan dari repo. Tanpa ini Llama dilewati.
CF_ACCOUNT_ID = _get_secret("CF_ACCOUNT_ID")
CF_API_URL = (
    f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/v1/chat/completions"
    if CF_ACCOUNT_ID else ""
)


def _fallback_ocr_image(img_path):
    """Cadangan OCR screenshot memakai RapidOCR jika Gemini key tidak tersedia."""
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
    """Cadangan LLM teks (Llama / Step) untuk merapikan hasil OCR screenshot."""
    import urllib.request as _ur_ctx
    cands = []
    cf_tok = _get_secret("CF_API_TOKEN")
    if cf_tok and CF_API_URL:
        cands.append((CF_API_URL, cf_tok, LLAMA_MODEL))
    tr_tok = _get_secret("TIPROUTER_API_KEY")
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
    """Muat/ekstrak drama_context.yaml lalu sinkronkan GLOSSARY_* global."""
    global DRAMA_CONTEXT, GLOSSARY_NAMES, NAME_OVERRIDES, ROLE_WORDS, GLOSSARY_HASH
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
    return ctx


refresh_drama_context(auto_extract=False)

# _cache / _cache_prov dimuat di apply_notebook_profile() di atas.


def save_cache():
    tmp = CACHE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_cache, f, ensure_ascii=False, indent=2)
    os.replace(tmp, CACHE_PATH)
    tmp = CACHE_PROV_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_cache_prov, f, ensure_ascii=False, indent=2)
    os.replace(tmp, CACHE_PROV_PATH)

print("Episodes dir         :", EPISODES_DIR)
print("Per-episode SRT/JSON :", PER_EP_DIR)
print("Hardsub ID dir       :", HARDSUB_EP_DIR)
print("Merged dir           :", MERGED_DIR)
print("Blur mode            :", BLUR_MODE, "| always:", ALWAYS_BLUR)
print("cache terjemahan dimuat:", len(_cache), "entri")
