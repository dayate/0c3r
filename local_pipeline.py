#!/usr/bin/env python3
"""Suba local — hardsub OCR pipeline (Mandarin -> Indonesia), tanpa Colab.

HANYA UNTUK TESTING. Jalur utama adalah notebook Colab (notebook/src/).
File ini adalah cermin untuk testing lokal, bukan sumber kebenaran.

Alur per episode: probe -> decode frame langsung dari ffmpeg (rawvideo, tanpa PNG)
-> OCR (ROI, gated, frame identik dilewati) + Whisper timing (model kecil,
paralel dengan OCR) -> fusi OCR+Whisper -> dedupe jadi segmen -> translate
(sama dengan Colab: rantai free-first llama -> Gemini -> step, satu request
per episode cap 300 baris) -> SRT zh/id
-> render hardsub (burn sub ID; blur opsional).

Metode cepat (2026-11-28): frame dibaca sebagai rawvideo dari pipe, jadi tidak
ada PNG sementara di disk; frame yang ROI-nya identik dengan frame sebelumnya
tidak di-OCR ulang. Translate = sama persis dengan Colab (2026-11-29): rantai
free-first llama (Cloudflare) -> Gemini 3.5 -> 3.1 -> latest (Google) ->
step-3.7-flash (TipRouter) -> review — baris yang gagal membuat episode
berhenti + review.json (SRT ID tetap tidak boleh berisi baris Mandarin).

Whisper HANYA untuk timing, jadi model kecil ("small", beam 1/greedy) cukup —
~4-6x lebih cepat dari large-v3-turbo di CPU. OCR 1.0 fps (timing kasar
diperbaiki fusi Whisper). OCR + Whisper jalan paralel (thread).

Input  : ./input/*.mp4
Output : ./output/per_episode/  ./output/hardsub/  ./output/merged/
Kerja  : ./work/frames|chunks|cache   Log: ./log.txt

Env:
  CF_API_TOKEN     (llama, Cloudflare — gratis; tanpa ini rung llama dilewati)
  GEMINI_API_KEY   (Gemini, Google — gratis; tanpa ini rung Gemini dilewati)
  TIPROUTER_API_KEY  (step, TipRouter — berbayar; tanpa ini semua baris masuk review.json)

Contoh:  .venv\\Scripts\\python.exe local_pipeline.py --limit 1
         .venv\\Scripts\\python.exe local_pipeline.py --profile vm --limit 1
Profil per device: profiles.yaml (pc, vm, instabox, colab, kaggle).
Notebook pakai profil colab/kaggle (dipilih di cell konfigurasi).
"""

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

# Unduh model HF berkinerja tinggi via Xet (pengganti hf_transfer yang
# SUDAH deprecated di huggingface_hub 2.x — terverifikasi di venv
# 2026-11-29: huggingface_hub 2.5.0 hanya memunculkan FutureWarning untuk
# HF_HUB_ENABLE_HF_TRANSFER, tanpa mempercepat unduhan); harus dipasang
# SEBELUM import faster-whisper pertama kali (lazy di _get_model);
# env lokal butuh `pip install hf-xet` (lihat requirements-local.txt).
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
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


# ───────────────────────── config ─────────────────────────
def _load_config():
    p = os.path.join(BASE_DIR, "suba_config.json")
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


CFG = _load_config()
CHUNK_SECONDS = int(CFG.get("MAX_CHUNK_DURATION") or CFG.get("CHUNK_SECONDS") or 600)
MAX_EPISODES = int(CFG.get("MAX_EPISODES") or 0)  # 0 = semua

# ── Profil per device (profiles.yaml, 2026-11-27) ──
# Satu kode, setting per device. Urutan menang: default bawaan <- profil
# <- suba_config.json. Tanpa PyYAML / tanpa file, pipeline tetap jalan
# dengan default bawaan (profil pc). Ganti profil = fingerprint berubah =
# cache/checkpoint lama tidak dipakai (benar: setting beda).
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
    # Mesin OCR: lokal HANYA rapidocr1-cpu (1.2.3). rapidocr3-gpu butuh GPU +
    # onnxruntime-gpu — di lokal tidak ada, dan 3.x di CPU malah lebih lambat
    # (5,25 vs 2,9 dtk/frame). main() menolak profil GPU dengan jelas.
    OCR_ENGINE = p.get("ocr_engine") or "rapidocr1-cpu"
    # Whisper HANYA untuk timing + cadangan; teks tetap dari OCR.
    FPS = float(CFG.get("FPS") or p.get("fps") or 0.5)  # 0.5 lebih cepat,
                        # timing kasar diperbaiki fusi Whisper (1 fps hanya
                        # kalau butuh presisi OCR mentah tanpa Whisper)
    ROI = tuple(p.get("roi") or (0.05, 0.62, 0.95, 0.93))
    MIN_CONF = float(CFG.get("MIN_CONF") or p.get("min_conf") or 0.65)
    UPSCALE = int(CFG.get("UPSCALE") or p.get("upscale") or 2)
                        # diukur: 1080p+up2 akurat sama dgn 960+up3, 1.6x lebih cepat
    MAX_WIDTH = int(CFG.get("MAX_WIDTH") or p.get("max_width") or 1080)
    BATCH_SIZE = int(CFG.get("BATCH_SIZE") or p.get("batch_size") or 8)
    MIN_DUR = float(CFG.get("MIN_DUR") or p.get("min_dur") or 0.35)
    WHISPER_MODEL = CFG.get("WHISPER_MODEL") or p.get("whisper_model") or "small"
    WHISPER_BEAM = int(CFG.get("WHISPER_BEAM") or p.get("whisper_beam") or 1)
    BLUR_MODE = CFG.get("BLUR_MODE") or p.get("blur_mode") or "none"
    BLUR_RADIUS = int(CFG.get("BLUR_RADIUS") or p.get("blur_radius") or 20)
                        # 12 terlalu lemah: glyph putih di latar gelap masih
                        # kelihatan sebagai bercak; 20 + power 3 menghilangkannya
    BLUR_TIME_PAD = float(CFG.get("BLUR_TIME_PAD") or p.get("blur_time_pad") or 0.4)
                        # dynamic: jendela blur diperlebar ±0.4 detik supaya
                        # tidak miss kalau timing OCR meleset sedikit
    ALWAYS_BLUR = bool(CFG.get("ALWAYS_BLUR", p.get("always_blur", True)))
    CRF = int(CFG.get("CRF") or p.get("crf") or 23)
                        # 23 = kualitas lama (23 MB/episode); 26 = 16,6 MB,
                        # 28 = 13,4 MB (diukur 2026-11-28, episode 158 dtk)


# Default bawaan (profil pc) — dipakai kalau profiles.yaml / PyYAML tidak ada.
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
WHISPER_BEAM = int(CFG.get("WHISPER_BEAM") or 1)  # 1 = greedy, tercepat
BLUR_MODE = "none"
BLUR_RADIUS = 20
BLUR_TIME_PAD = 0.4
CRF = int(CFG.get("CRF") or 23)
ALWAYS_BLUR = True
OUTPUT_720P = False       # output ukuran asli (1080p), keputusan 2026-11-29
DYNAMIC_MAX_BOX = 8     # di atas ini dynamic terlalu lambat (1 overlay per baris)
try:
    apply_profile(PROFILE)
except Exception:
    PROFILE = "pc"  # profil tidak kebaca -> jalan dengan default bawaan

WHISPER_LANG = "zh"
WHISPER_MAX_SHIFT = 1.5  # detik, batas geser timing OCR ke timing Whisper

# Re-scan (baris hilang): segmen Whisper-only di-OCR ulang dengan sampling
# rapat + upscale lebih besar. Kasus nyata: 睡了 (~5,5 dtk) dan 干杯 (55 dtk).
RESCAN_STEP = 0.25      # langkah sampling re-scan (detik)
RESCAN_PAD = 0.2        # perluasan interval re-scan di kedua ujung
RESCAN_UPSCALE = 4      # upscale re-scan (lebih besar dari UPSCALE=3)
RESCAN_MIN_DUR = 0.2    # segmen Whisper-only lebih pendek dari ini tidak di-rescan
WHISPER_TEMPERATURES = [0.0, 0.2, 0.4]  # fallback temperature decode
NO_SPEECH_MAX = 0.5  # buang segmen ASR dengan no_speech_prob di atas ini
# Decoder faster-whisper sendiri sudah membuang segmen dengan
# no_speech_prob > 0.6 (default no_speech_threshold), TAPI segmen itu
# diselamatkan lagi kalau avg_logprob > log_prob_threshold (-1.0, sering
# terpenuhi) — jadi 0.5 di sini lebih ketat dan bukan no-op: menangkap
# segmen borderline 0.5-0.6 yang lolos, biasanya halusinasi/sunyi.
DROP_REPEAT_ASR = 3  # buang rangkaian teks ASR sama >=3x berturut-turut

# Gate murah: subtitle drama putih terang. ROI tanpa pixel putih = tidak ada teks.
# shortcut: subtitle berwarna/gelap bisa lolos gate ini (false negative) -> set False.
TEXT_GATE = True
TEXT_GATE_MIN_BRIGHT = 0.05  # persen pixel sangat terang di ROI

BLUR_PAD_X = 0.02
BLUR_PAD_Y = 0.012
# static  = satu band vertikal fixed + time-gate (hanya nyala saat ada teks) -> cepat, CPU
# dynamic = box per segmen, presisi maksimal -> N crop+blur+overlay, butuh GPU/Colab
# True: band blur selalu nyala -> subtitle Mandarin yang tidak terdeteksi OCR tidak bocor
PROGRESS_PCT = 10       # print progress ffmpeg tiap N persen
FONT_NAME = "Arial"

# Translate = sama persis dengan Colab (cell_01_config.py + cell_06_translate.py):
# Rantai free-first (verdict 2026-11-29): llama (Cloudflare, gratis) ->
# Gemini 3.5-flash-lite -> 3.1-flash-lite -> flash-lite-latest (Google,
# gratis) -> step-3.7-flash (TipRouter, berbayar) -> daftar review.
# Satu request per episode, cap 300 baris (teruji 300/300 di ketiga model).
# Retry sekali setelah 8 dtk (503/500/timeout); 429 = provider down sisa sesi.
# Key dari env: CF_API_TOKEN, GEMINI_API_KEY, TIPROUTER_API_KEY.
# URL Llama dibangun dari env CF_ACCOUNT_ID — account ID tidak ditulis di repo.
CF_ACCOUNT_ID = (os.environ.get("CF_ACCOUNT_ID") or "").strip()
CF_API_URL = (
    f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/v1/chat/completions"
    if CF_ACCOUNT_ID else ""
)
LLAMA_MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
LLAMA_MAX_TOKENS = 4096
GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-flash-lite-latest"]
# Domain API resmi memang "ciprouter" walau nama produk TipRouter. Jangan "dikoreksi".
TIPROUTER_URL = "https://api.ciprouter.com/v1/chat/completions"
STEP_MODEL = "step-3.7-flash"
TRANSLATE_CHUNK = 300    # baris per request (satu request per episode kalau <= 300)
TRANSLATE_TIMEOUT = 120  # detik per request
TRANSLATE_RETRY_DELAY = 8  # detik sebelum retry sekali (503/500/timeout)
GLOSSARY_FILE = os.path.join(BASE_DIR, "glossary", "default.yaml")
_DEFAULT_ROLE_WORDS = ("总裁", "董事长", "总经理", "副总裁", "集团", "董事", "总裁夫人")


def load_glossary(path=None):
    """Muat glosarium YAML. Return (names, overrides, role_words)."""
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

MAX_OUTPUT_MB = 0       # 0 = nonaktif; >0 = peringatan keras di log kalau output lebih besar

log = logging.getLogger("suba")


_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def strip_ansi(text):
    """Buang kode warna ANSI sebelum menulis ke file log."""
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
    # Terminal hanya menampilkan peringatan/error + bar tqdm + ringkasan
    # (yang di-print eksplisit di process_episode/main): detail per-item
    # (log.info) hanya masuk file log, supaya terminal tidak dibanjiri.
    sh.setLevel(logging.WARNING)
    log.addHandler(fh)
    log.addHandler(sh)
    logging.getLogger("RapidOCR").setLevel(logging.ERROR)


# ───────────────────────── util ─────────────────────────
def natural_key(path):
    name = os.path.basename(path).lower()
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def fmt_srt_time(t):
    t = max(0.0, float(t))
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    return f"{h:02d}:{m:02d}:{t % 60:06.3f}".replace(".", ",")


def write_srt(segs, path, key):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        idx = 1
        for s in segs:
            txt = (s.get(key) or "").strip()
            if not txt:
                continue
            f.write(f"{idx}\n{fmt_srt_time(s['start'])} --> {fmt_srt_time(s['end'])}\n{txt}\n\n")
            idx += 1
    os.replace(tmp, path)


_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def has_mandarin(text):
    return bool(text and _CJK_RE.search(text))


def _wrap_text(text, max_len=42):
    """Bungkus teks di batas kata jadi baris-baris <= max_len karakter."""
    text = (text or "").strip()
    if not text:
        return []
    lines, cur = [], ""
    for word in text.replace("\n", " ").split(" "):
        if not word:
            continue
        while len(word) > max_len:
            if cur:
                lines.append(cur)
                cur = ""
            lines.append(word[:max_len])
            word = word[max_len:]
        cand = (cur + " " + word).strip() if cur else word
        if len(cand) <= max_len:
            cur = cand
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def _is_credit_line(text):
    """Kartu kredit (mis. '字幕by索兰娅') bukan dialog — buang.
    Pola sempit: kata '字幕' diikuti 'by' (nama pembuat subtitle)."""
    return "字幕by" in (text or "").lower().replace(" ", "")


def _wrap_field(text, max_len=42):
    """Bungkus teks kalau ada baris > max_len. Teks yang sudah rapi dibiarkan
    apa adanya supaya normalize_segments idempoten."""
    txt = (text or "").strip()
    if not txt:
        return txt, False
    lines = txt.split("\n")
    if len(lines) <= 2 and all(len(l) <= max_len for l in lines):
        return txt, False
    return "\n".join(_wrap_text(txt, max_len)), True


def _split_segment(s):
    """Pecah segmen yang text_id-nya lebih dari 2 baris jadi potongan
    maksimal 2 baris (dipandu text_id, durasi sebanding karakter)."""
    lines = [l for l in (s.get("text_id") or "").split("\n") if l.strip()]
    if len(lines) <= 2:
        return [s]
    groups = [lines[i:i + 2] for i in range(0, len(lines), 2)]
    start, end = float(s["start"]), float(s["end"])
    left_dur = end - start
    left_w = sum(len("".join(g)) or 1 for g in groups)
    parts, t = [], start
    for i, g in enumerate(groups):
        w = len("".join(g)) or 1
        if i == len(groups) - 1:
            d = left_dur
        else:
            d = left_dur * w / left_w
            d = max(d, 0.2)
            d = min(d, left_dur - 0.2 * (len(groups) - i - 1))
        d = max(d, 0.0)
        parts.append({**s, "start": round(t, 3), "end": round(t + d, 3),
                      "text_id": "\n".join(g),
                      "text_zh": (s.get("text_zh") or "") if i == 0 else ""})
        t += d
        left_dur -= d
        left_w -= w
    return parts


def normalize_segments(segs):
    """Rapikan segmen supaya lolos validator (cermin cell_01b_validate.py):
    potong overlap, bungkus baris > 42 char, pecah segmen yang text_id-nya
    tetap > 2 baris (idempoten). Return (segs_baru, stats)."""
    stats = {"trimmed": 0, "dropped": 0, "wrapped": 0, "split": 0}
    ordered = sorted(segs, key=lambda s: (float(s.get("start", 0.0)),
                                          float(s.get("end", 0.0))))
    out = []
    for s in ordered:
        s = dict(s)
        start = float(s.get("start", 0.0))
        end = float(s.get("end", 0.0))
        if _is_credit_line(s.get("text_zh") or ""):
            stats["dropped"] += 1
            continue
        if not end > start:
            stats["dropped"] += 1
            continue
        for key in ("text_zh", "text_id"):
            txt, wrapped = _wrap_field(s.get(key))
            s[key] = txt
            if wrapped:
                stats["wrapped"] += 1
        parts = _split_segment(s)
        stats["split"] += len(parts) - 1
        out.extend(parts)
    fixed = []
    for i, s in enumerate(out):
        start = float(s["start"])
        end = float(s["end"])
        if i + 1 < len(out):
            nxt = float(out[i + 1]["start"])
            if end > nxt - 0.04:
                s = dict(s)
                s["end"] = round(nxt - 0.04, 3)
                end = float(s["end"])
                stats["trimmed"] += 1
        if end - start < 0.2:
            stats["dropped"] += 1
            continue
        if end - start > 7.0:
            s = dict(s)
            s["end"] = round(start + 7.0, 3)
            stats["trimmed"] += 1
        fixed.append(s)
    return fixed, stats


def validate_segments(segs, check_id=True):
    """Validator SRT (cermin notebook/src/cell_01b_validate.py)."""
    errors = []
    prev_end = None
    for idx, s in enumerate(segs):
        start = float(s.get("start", 0.0))
        end = float(s.get("end", 0.0))
        if not end > start:
            errors.append(f"segmen {idx}: end ({end}) tidak lebih besar dari start ({start})")
            continue
        if prev_end is not None and start < prev_end - 0.001:
            errors.append(f"segmen {idx}: overlap / tidak monoton (start {start} < prev end {prev_end})")
        prev_end = max(prev_end or 0.0, end)
        if end - start < 0.2 - 1e-6 or end - start > 7.0:
            errors.append(f"segmen {idx}: durasi {end - start:.2f}s di luar batas wajar")
        for key in ("text_zh", "text_id"):
            txt = (s.get(key) or "").strip()
            if not txt:
                continue
            if len(txt.split("\n")) > 2:
                errors.append(f"segmen {idx} ({key}): lebih dari 2 baris")
            for line in txt.split("\n"):
                if len(line) > 42:
                    errors.append(f"segmen {idx} ({key}): baris {len(line)} karakter, maks 42")
        if check_id:
            txt_id = (s.get("text_id") or "").strip()
            zh = (s.get("text_zh") or "").strip()
            if zh and not txt_id:
                errors.append(f"segmen {idx}: belum diterjemah (text_id kosong)")
            elif txt_id and has_mandarin(txt_id):
                errors.append(f"segmen {idx}: SRT ID masih berisi Mandarin")
    return errors


def assert_valid_segments(segs, where=""):
    errors = validate_segments(segs)
    if errors:
        raise ValueError(f"validator SRT gagal {where}: " + "; ".join(errors[:10]))
    return True


def write_json_atomic(path, payload):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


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


# ───────────────────────── OCR ─────────────────────────
_engine = None


def _silence_rapidocr():
    """Bungkam logger RapidOCR ke ERROR (2026-11-30, log bersih).
    Logger rapidocr bernama "RapidOCR" (utils/log.py, 1.2.3 dan 3.x sama),
    dibuat saat rapidocr di-import dengan level INFO + handler colorlog.
    WAJIB dipanggil SETELAH konstruksi engine: RapidOCR 3.x __init__
    (main.py:46) memanggil logger.setLevel() dari config.yaml (log_level
    "info") sehingga silence sebelum konstruksi ditimpa. 1.2.3 lokal tidak
    memakai logger ini (pakai print_verbose, default off), jadi panggilan
    di sini no-op yang aman. ERROR asli tetap tampil."""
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
        _silence_rapidocr()  # setelah konstruksi (konstruktor 3.x me-reset level)
    return _engine


def fingerprint():
    # roi harus list (bukan tuple) supaya sama setelah JSON round-trip;
    # kalau tuple, resume chunk/episode tidak pernah cocok dan OCR selalu ulang.
    # ocr ikut: RapidOCR 3.x GPU hasilnya beda dari 1.2.3 CPU — checkpoint
    # lama tidak boleh dipakai ulang setelah ganti engine.
    return {"profile": PROFILE, "ocr": OCR_ENGINE,
            "fps": FPS, "roi": list(ROI), "min_conf": MIN_CONF, "upscale": UPSCALE,
            "max_width": MAX_WIDTH, "gate": TEXT_GATE, "gate_min": TEXT_GATE_MIN_BRIGHT,
            "batch": BATCH_SIZE}


_SHAPE_CACHE = {}


def _frame_shape(vid_path):
    """(w, h) frame yang benar-benar keluar dari ffmpeg (sudah autorotate).

    ffprobe width/height bisa tertukar untuk video ber-rotasi, jadi ukuran
    dipastikan dari 1 frame rawvideo. Hasil di-cache per file.
    """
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
    """Satu frame RGB (ndarray) di detik t, atau None kalau gagal."""
    import numpy as np

    w, h = _frame_shape(vid_path)
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", vid_path,
                        "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "pipe:1"], capture_output=True)
    if len(r.stdout) < w * h * 3:
        return None
    return np.frombuffer(r.stdout[:w * h * 3], np.uint8).reshape(h, w, 3)


def load_crop(frame):
    """Frame RGB (ndarray) -> (array ROI siap OCR, w, h, crop_w, crop_h, ada_teks)."""
    import numpy as np
    from PIL import Image

    img = Image.fromarray(frame)
    w, h = img.size
    if MAX_WIDTH and w > MAX_WIDTH:
        img = img.resize((MAX_WIDTH, int(h * MAX_WIDTH / w)), Image.LANCZOS)
        w, h = img.size
    crop = img.crop((int(w * ROI[0]), int(h * ROI[1]), int(w * ROI[2]), int(h * ROI[3])))
    cw, ch = crop.size

    gate = True
    if TEXT_GATE:
        a = np.asarray(crop, dtype=np.uint8)
        mx = a.max(axis=2)
        mn = a.min(axis=2)
        bright = ((mx > 235) & ((mx - mn) < 40)).mean() * 100
        gate = bright >= TEXT_GATE_MIN_BRIGHT

    arr = np.asarray(crop)
    if UPSCALE > 1:
        from PIL import Image as I
        arr = np.asarray(I.fromarray(arr).resize((cw * UPSCALE, ch * UPSCALE), I.LANCZOS))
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
    """frames: [(arr, cw, ch)] -> [(text, bbox|None)].
    Det tetap per frame (API 1.2.3 tidak menerima list); rec dijalankan sekali
    untuk semua crop batch -> utilises rec_batch_num internal."""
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


def _frame_sig(arr):
    """Tanda pengenal murah: ROI diperkecil 16x. Isi sama -> sig sama."""
    return arr[::16, ::16].tobytes()


def ocr_chunk(vid_path, start, dur, out_json):
    """Decode + OCR satu chunk, simpan checkpoint. Return list segmen."""
    import numpy as np

    w, h = _frame_shape(vid_path)
    nbytes = w * h * 3
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
           "-i", vid_path, "-vf", f"fps={FPS}", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "pipe:1"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    engine = get_engine()
    parsed = []
    buf = []                       # (arr, cw, ch, w, h, gate) menunggu ocr_batch
    prev_sig, prev_out = None, ("", None)
    nframes = 0
    t_read = 0.0
    t_loop = time.time()

    def flush():
        nonlocal prev_out
        if not buf:
            return
        outs = (ocr_batch(engine, [(b[0], b[1], b[2]) for b in buf])
                if any(b[5] for b in buf) else [("", None)] * len(buf))
        for (arr, cw, ch, fw, fh, gate), (txt, box) in zip(buf, outs):
            out = (txt if gate else "", box)
            parsed.append((out[0], out[1], fw, fh))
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
                np.frombuffer(raw, np.uint8).reshape(h, w, 3))
            sig = _frame_sig(arr)
            if prev_sig is not None and sig == prev_sig:
                # ROI identik dengan frame sebelumnya -> hasil OCR pasti sama.
                flush()
                parsed.append((prev_out[0] if gate else "", prev_out[1], fw, fh))
                continue
            prev_sig = sig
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

    # gabung frame berurutan dengan teks sama -> segmen
    segs, cur_text, cur_start, cur_boxes = [], None, None, []
    for idx, (txt, box, w, h) in enumerate(parsed):
        t = start + idx / FPS
        if not txt:
            if cur_text is not None:
                segs.append({"start": round(cur_start, 3), "end": round(t, 3),
                             "text_zh": cur_text, "bbox": _merge_boxes(cur_boxes)})
                cur_text, cur_start, cur_boxes = None, None, []
            continue
        if txt == cur_text:
            if box:
                cur_boxes.append(box)
            continue
        if cur_text is not None:
            segs.append({"start": round(cur_start, 3), "end": round(t, 3),
                         "text_zh": cur_text, "bbox": _merge_boxes(cur_boxes)})
        cur_text, cur_start, cur_boxes = txt, t, ([box] if box else [])
    if cur_text is not None:
        end_t = start + dur
        segs.append({"start": round(cur_start, 3), "end": round(max(end_t, cur_start + 1.0 / FPS), 3),
                     "text_zh": cur_text, "bbox": _merge_boxes(cur_boxes)})

    segs = [s for s in segs if s["end"] - s["start"] >= MIN_DUR]
    write_json_atomic(out_json, {"start": start, "end": start + dur, "frames": nframes,
                                 "fingerprint": fingerprint(), "segments": segs})
    log.info("[ocr] chunk %s..%ss frames=%d berteks=%d segmen=%d decode=%.1fs ocr=%.1fs",
             f"{start:.0f}", f"{start + dur:.0f}", nframes,
             sum(1 for p in parsed if p[0]), len(segs), t_extract, t_ocr)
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
    """OCR per chunk dengan checkpoint; chunk selesai dilewati saat resume."""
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
    segs, n_cards = drop_name_cards(segs)
    if n_cards:
        log.info("[ocr] kartu nama dibuang: %d", n_cards)
    return segs, totals


# ───────────────────────── Whisper timing + fusi ─────────────────────────
# Cermin notebook/src/cell_05_whisper.py. Whisper HANYA untuk timing:
# teks pakai OCR, timing pakai Whisper. Model kecil ("small", beam 1)
# sudah cukup untuk timestamp kata — large-v3-turbo hanya kalau butuh
# akurasi penuh (atur WHISPER_MODEL di suba_config.json).
_cpu_model = None  # diisi saat fallback CPU karena libcublas hilang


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
    """Baca WAV ke float32 ndarray (mono, -1.0..1.0).

    Jangan serahkan path WAV ke faster-whisper: versi 1.2.1 + PyAV 19
    crash di decode_audio -> av.open(..., metadata_errors="ignore").
    Membaca WAV langsung dengan stdlib wave + numpy melewati jalur itu.
    """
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
    """Preload libcublas.so.12 dari paket nvidia-cublas-cu12 (kalau ada)."""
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
    # HF_XET_HIGH_PERFORMANCE sudah dipasang di awal modul; setdefault
    # di sini pengaman kalau _get_model dipakai dari konteks lain.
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
    """Transkrip audio per interval VAD (tanpa concat), timestamp di-offset.

    faster-whisper 1.2.1 saat vad_filter=True memanggil
    get_speech_timestamps lalu collect_chunks yang MENGGABUNG semua
    chunk speech tanpa jeda sebelum decode — model tidak bisa dengar
    batas antar-chunk dan menggabung kata di seberang celah VAD jadi
    segmen monster (ep 1 run 4: 24 dtk, celah 23 dtk di tengah segmen;
    tuning VAD tidak bisa memperbaikinya, teruji 2026-11-29).
    Di sini interval speech dihitung sendiri dengan setting yang sama
    persis dengan default internal faster-whisper, lalu tiap interval
    diiris dan di-transcribe terpisah (vad_filter=False) dan timestamp
    segmen + kata di-offset ke waktu video. Teruji di VM 2026-11-29
    (model small, CPU int8): 38 interval -> 37 segmen, maks 2,1 dtk,
    0 segmen >10 dtk, 0 tumpang tindih, 1 segmen 1 kata.

    JANGAN oper clip_timestamps dict ke model.transcribe — method itu
    mengharapkan str/List[float] dan dict akan crash (terbukti di
    eksperimen); iris array + offset seperti di sini yang jalan.
    Return (segmen, n_nospeech_dibuang).
    """
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    opts = VadOptions(threshold=0.5, min_speech_duration_ms=0,
                      max_speech_duration_s=30, min_silence_duration_ms=160,
                      speech_pad_ms=400)
    speech = get_speech_timestamps(audio, vad_options=opts, sampling_rate=16000)
    out = []
    n_nospeech = 0
    for iv in speech:
        s0 = iv["start"] / 16000.0
        chunk = audio[iv["start"]:iv["end"]]
        segments, _info = model.transcribe(
            chunk, language=WHISPER_LANG, vad_filter=False,
            condition_on_previous_text=False, temperature=WHISPER_TEMPERATURES,
            beam_size=WHISPER_BEAM, word_timestamps=True)
        for seg in segments:
            nsp = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
            if nsp > NO_SPEECH_MAX:
                n_nospeech += 1
                continue
            words = []
            for w in (seg.words or []):
                words.append({"start": round(start + s0 + float(w.start), 3),
                              "end": round(start + s0 + float(w.end), 3),
                              "word": str(w.word).strip()})
            out.append({
                "start": round(start + s0 + float(seg.start), 3),
                "end": round(start + s0 + float(seg.end), 3),
                "text": str(seg.text).strip(),
                "words": words,
                "avg_logprob": float(getattr(seg, "avg_logprob", 0.0) or 0.0),
                "no_speech_prob": nsp,
            })
    return out, n_nospeech


def _transcribe_chunk(model, wav_path, start, dur):
    """Transkrip satu chunk audio, timestamp di-offset ke waktu video.

    Kalau encode GPU gagal karena libcublas.so.12 tidak ditemukan,
    otomatis ganti ke model CPU int8 dan coba sekali lagi.
    """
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
    """Gabung OCR + Whisper. Return (fused, stats).

    OCR sumber terpercaya; saat konflik, timing OCR dipertahankan.
    Konflik dihitung DULU dari similarity teks, baru geseran timing
    diterapkan — segmen konflik tidak digeser sama sekali, segmen yang
    tidak konflik digeser ke timing kata Whisper seperti sebelumnya.
    Teks pakai OCR, timing pakai Whisper (dibatasi WHISPER_MAX_SHIFT).
    Baris yang hanya ada di Whisper ditambahkan (source="asr").
    Baris yang hanya ada di OCR dipertahankan (source="ocr").
    """
    fused = []
    used_whisper = set()
    stats = {"timing_fixed": 0, "whisper_only": 0, "conflict": 0, "ocr_only": 0}

    for o in ocr_segs:
        o_start, o_end = float(o["start"]), float(o["end"])
        overlapping = []
        for wi, w in enumerate(whisper_segs):
            if _overlap(o_start, o_end, float(w["start"]), float(w["end"])) > 0:
                overlapping.append((wi, w))
        if not overlapping:
            fused.append({**o, "source": "ocr", "conflict": False,
                          "timing_unverified": True})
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
        if whisper_text and _similarity(o.get("text_zh", ""), whisper_text) < 0.5:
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
        fused.append({**o, "start": round(new_start, 3), "end": round(new_end, 3),
                      "source": "ocr", "conflict": conflict,
                      "timing_unverified": False})

    for wi, w in enumerate(whisper_segs):
        if wi in used_whisper:
            continue
        if float(w["end"]) - float(w["start"]) < 0.35:
            continue
        if not (w.get("text") or "").strip():
            continue
        fused.append({"start": float(w["start"]), "end": float(w["end"]),
                      "text_zh": w["text"].strip(), "bbox": None,
                      "source": "asr", "conflict": False,
                      "timing_unverified": False})
        stats["whisper_only"] += 1

    fused.sort(key=lambda s: (float(s["start"]), float(s["end"])))
    return fused, stats


def rescan_misses(vid_path, fused):
    """Re-scan target: segmen Whisper-only (suara ada, OCR tidak menemukan
    teks) di-OCR ulang dengan sampling rapat di sekitar intervalnya.
    Return (fused_baru, stats, dropped). Segmen yang pulih jadi
    source="ocr-rescan" (teks dari OCR, timing tetap dari Whisper);
    yang tidak pulih DIBUANG dari fused dan dikumpulkan ke `dropped`
    (termasuk yang terlalu pendek untuk di-rescan, dur < RESCAN_MIN_DUR)
    — pemanggil menulisnya ke file review `<stem>_review_asr.json`
    supaya tidak ada baris yang hilang diam-diam.
    Kasus nyata (ep 1): 睡了 (2 karakter kecil, ~5,5 dtk) dan 干杯
    (transisi 55 dtk) lolos dari sampling 0,5 fps; upscale 3 di frame
    5,5 dtk tidak menemukan apa-apa, jadi re-scan pakai sampling rapat
    0,25 dtk + upscale lebih besar (RESCAN_UPSCALE)."""
    stats = {"rescanned": 0, "recovered": 0, "still_missing": 0, "dropped": 0}
    dropped = []
    engine = get_engine()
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
        times, t = [], t0
        while t <= t1 + 1e-9:
            times.append(round(t, 3))
            t += RESCAN_STEP
        found = {}  # teks -> [bbox...]
        global UPSCALE
        _old_up = UPSCALE
        try:
            UPSCALE = RESCAN_UPSCALE
            for t in times:
                frame = grab_frame(vid_path, t)
                if frame is None:
                    continue
                arr, _w, _h, cw, ch, gate = load_crop(frame)
                if not gate:
                    continue
                txt, box = ocr_batch(engine, [(arr, cw, ch)])[0]
                if txt and box:
                    found.setdefault(txt, []).append(box)
        finally:
            UPSCALE = _old_up
        if not found:
            dropped.append({"start": round(float(s["start"]), 3),
                            "end": round(float(s["end"]), 3),
                            "text_zh": s.get("text_zh", ""),
                            "reason": "asr_rescan_failed"})
            stats["still_missing"] += 1
            stats["dropped"] += 1
            continue
        best = max(found.items(), key=lambda kv: len(kv[1]))[0]
        out.append({**s, "text_zh": best, "bbox": _merge_boxes(found[best]),
                    "source": "ocr-rescan", "conflict": False})
        stats["recovered"] += 1
    out.sort(key=lambda s: (float(s["start"]), float(s["end"])))
    return out, stats, dropped


def drop_repeat_asr(segs):
    """Buang rangkaian teks ASR yang SAMA >= DROP_REPEAT_ASR kali
    berturut-turut, simpan yang pertama saja.

    Whisper kadang mengulang satu frasa yang sama (halusinasi) di segmen
    berurutan. Hanya yang berurutan dan >=3x; 2x berturut-turut tetap
    dipertahankan (bisa jadi pengulangan asli). Teks dibandingkan
    setelah strip + normalisasi whitespace. Return (segs_baru, n_dibuang).
    """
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
            # Rangkaian >=3x: simpan yang PERTAMA saja, buang sisanya.
            out.append(segs[i])
            dropped += run - 1
        else:
            out.extend(segs[i:j])
        i = j
    return out, dropped


def whisper_episode(vid_path, dur):
    """Transkrip satu episode per chunk (checkpoint) -> (whisper_segs, detik)."""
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
    """Jalankan OCR dan Whisper berbarengan (2 thread).

    Keduanya CPU-bound, tapi saling mengisi waktu tunggu satu sama lain
    (extract frame, load model, I/O) sehingga wall time lebih pendek dari
    jumlah keduanya. Return (ocr_segs, ocr_totals, whisper_segs, t_whisper);
    bagian yang tidak dijalankan berisi None.
    """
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


# ───────────────────────── translate ─────────────────────────
_cache = {}
_cache_prov = {}  # provider per baris cache (lihat cell_01_config.py)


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


def _translate_via_api(url, key, model, lines, timeout, max_tokens=None, down_key=None):
    """POST ke endpoint chat-completions OpenAI-compatible.
    Return list 1:1 (urutan sama) atau None kalau gagal. Gagal di sini
    TIDAK menggagalkan episode — pemanggil mencoba provider berikut,
    lalu menulis barisnya ke review.
    Retry sekali setelah TRANSLATE_RETRY_DELAY detik untuk 503/500/
    timeout; 429 memanggil mark_429(down_key): jeda 60 dtk, tiga kali
    berturut = sisa sesi."""
    if down_key and is_down(down_key):
        return None
    if not key:
        return None
    lines = [apply_name_overrides(x) for x in lines]
    user = "Terjemahkan baris-baris ini:\n" + "\n".join(
        f"{n}. {s}" for n, s in enumerate(lines, 1))
    payload = {"model": model,
               "messages": [{"role": "system", "content": _build_translate_system()},
                            {"role": "user", "content": user}],
               "temperature": 0}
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
                if down_key:
                    mark_429(down_key)
                return None
            if e.code in (500, 502, 503, 504) and attempt == 1:
                log.warning("[tr] %s: HTTP %s, retry %s dtk",
                            model, e.code, TRANSLATE_RETRY_DELAY)
                time.sleep(TRANSLATE_RETRY_DELAY)
                continue
            log.warning("[tr] %s gagal: HTTP %s", model, e.code)
            return None
        except Exception as e:
            if attempt == 1:
                log.warning("[tr] %s: %s, retry %s dtk",
                            model, type(e).__name__, TRANSLATE_RETRY_DELAY)
                time.sleep(TRANSLATE_RETRY_DELAY)
                continue
            log.warning("[tr] %s gagal: %s: %s", model, type(e).__name__, str(e)[:100])
            return None
    if content is None:
        return None
    # Parse daftar bernomor jadi list 1:1 (posisional). Nomor di depan
    # dibuang; baris tanpa nomor tetap dihitung (model kadang
    # menghilangkan nomor). Baris pengantar membuat jumlah tidak cocok
    # -> return None -> provider berikut. Spasi aneh (mis. U+202F)
    # dinormalisasi ke spasi biasa sebelum dipakai.
    out = []
    for ln in content.strip().splitlines():
        ln = ln.strip().replace("\u202f", " ").replace("\u00a0", " ")
        if not ln:
            continue
        m = re.match(r"^\d+[.)]\s*(.*)$", ln)
        out.append((m.group(1) if m else ln).strip())
    if len(out) != len(lines):
        log.warning("[tr] %s: jumlah baris tidak cocok (%d vs %d)",
                    model, len(out), len(lines))
        return None
    return out


def llama_translate(lines):
    """Cloudflare Workers AI, llama-3.3-70b-instruct-fp8-fast (gratis).
    Rung 1 rantai free-first. Key dari env CF_API_TOKEN — kalau tidak
    ada, provider dilewati dengan pesan jelas."""
    global _CF_KEY_WARNED
    key = (os.environ.get("CF_API_TOKEN") or "").strip()
    if not key or not CF_API_URL:
        if not _CF_KEY_WARNED:
            log.warning("[tr] Llama dilewati: CF_ACCOUNT_ID atau CF_API_TOKEN tidak ada")
            _CF_KEY_WARNED = True
        return None
    return _translate_via_api(CF_API_URL, key, LLAMA_MODEL, lines,
                              TRANSLATE_TIMEOUT, max_tokens=LLAMA_MAX_TOKENS,
                              down_key="llama")


def gemini_translate(lines, model):
    """Google Gemini, model flash-lite (gratis). Rung 2 rantai free-first.
    Key dari env GEMINI_API_KEY — kalau tidak ada, provider dilewati
    dengan pesan jelas."""
    global _GEMINI_KEY_WARNED
    key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if not key:
        if not _GEMINI_KEY_WARNED:
            log.warning("[tr] Gemini: GEMINI_API_KEY tidak ada di env")
            _GEMINI_KEY_WARNED = True
        return None
    return _translate_via_api(GEMINI_API_URL, key, model, lines,
                              TRANSLATE_TIMEOUT, down_key=model)


def tiprouter_translate(lines, model):
    """TipRouter API (berbayar). Rung terakhir rantai free-first.
    Key dari env TIPROUTER_API_KEY."""
    global _TIPROUTER_KEY_WARNED
    key = (os.environ.get("TIPROUTER_API_KEY") or "").strip()
    if not key:
        if not _TIPROUTER_KEY_WARNED:
            log.warning("[tr] TipRouter: TIPROUTER_API_KEY tidak ada")
            _TIPROUTER_KEY_WARNED = True
        return None
    return _translate_via_api(TIPROUTER_URL, key, model, lines,
                              TRANSLATE_TIMEOUT, down_key="step")


def apply_name_overrides(text):
    """Ganti nama/istilah di teks ZH sebelum dikirim ke LLM.
    Teks ZH yang disimpan (cache key + SRT ZH) TIDAK diubah — hanya salinan
    yang dikirim ke API."""
    for k, v in NAME_OVERRIDES.items():
        if k in text:
            text = text.replace(k, v)
    return text


def _build_translate_system():
    names = globals().get("GLOSSARY_NAMES") or {}
    daftar = "; ".join(f"{zh} = {idn}" for zh, idn in names.items())
    prompt_nama = f" Gunakan penulisan nama ini: {daftar}." if daftar else ""
    return (
        "Kamu penerjemah subtitle drama Mandarin ke bahasa Indonesia. "
        "Terjemahkan tiap baris ke bahasa Indonesia natural untuk subtitle."
        + prompt_nama
        + " Jawab HANYA dengan daftar bernomor, satu terjemahan per baris, "
        "tanpa penjelasan."
    )


TIPROUTER_SYSTEM = _build_translate_system()
_TIPROUTER_KEY_WARNED = False  # True sesudah peringatan key hilang dicetak sekali
_CF_KEY_WARNED = False
_GEMINI_KEY_WARNED = False
_DOWN_UNTIL = {}
_COUNT_429 = {}


def mark_429(provider):
    """Tandai provider kena 429 dengan cooldown 60 dtk (3x berturut -> sisa sesi)."""
    n = _COUNT_429.get(provider, 0) + 1
    _COUNT_429[provider] = n
    cooldown = 60 if n < 3 else 10**9
    _DOWN_UNTIL[provider] = time.time() + cooldown
    log.warning("[tr] %s kena 429 ke-%d, jeda %s", provider, n,
                "60 dtk" if n < 3 else "sisa sesi")


def is_down(provider):
    return time.time() < _DOWN_UNTIL.get(provider, 0)


def _clean_id(text):
    """Bersihkan hasil terjemah: buang tanda kutip yang membungkus seluruh
    baris dan spasi ganda. Makna tidak diubah."""
    text = (text or "").strip().replace("\u202f", " ").replace("\u00a0", " ")
    if len(text) >= 2 and text[0] in "\"“”'" and text[-1] in "\"“”'":
        text = text[1:-1].strip()
    return " ".join(text.split())


def is_name_card(text, bbox):
    """True kalau segmen ini kartu nama/peran, bukan dialog (lihat OCR)."""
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
    """Buang segmen kartu nama/peran dari daftar. Return (segs_baru, jumlah)."""
    kept, dropped = [], 0
    for s in segs:
        if is_name_card(s.get("text_zh") or "", s.get("bbox")):
            dropped += 1
            continue
        kept.append(s)
    return kept, dropped


def _cache_key(zh):
    """Kunci cache berisi hash glosarium + teks Mandarin (F9)."""
    gh = globals().get("GLOSSARY_HASH", "default")
    return f"{gh}:{zh}"


def _cache_get(zh):
    ck = _cache_key(zh)
    if ck in _cache:
        return _cache[ck]
    return _cache.get(zh)


def translate_segments(segs):
    """llama dulu (chunk 300), gagal -> Gemini 3.5-flash-lite ->
    3.1-flash-lite -> flash-lite-latest, gagal -> step (chunk 300),
    gagal -> daftar review. Sama persis dengan Colab.
    Return (segs, failed_list).
    """
    todo = []
    n_passthrough = 0
    for s in segs:
        zh = (s.get("text_zh") or "").strip()
        cached = _cache_get(zh) if zh else None
        if not zh:
            s["text_id"] = ""
        elif cached is not None:
            s["text_id"] = cached
        elif not has_mandarin(zh):
            ck = _cache_key(zh)
            _cache[ck] = zh
            _cache_prov[ck] = "passthrough"
            s["text_id"] = _clean_id(zh)
            n_passthrough += 1
        else:
            todo.append(zh)
    if n_passthrough:
        log.info("[tr] %d baris non-Mandarin diteruskan apa adanya", n_passthrough)

    uniq = list(dict.fromkeys(todo))
    stats = {"llama": 0, "gemini-3.5-flash-lite": 0, "gemini-3.1-flash-lite": 0,
             "gemini-flash-lite-latest": 0, "step": 0}

    def _batch_ok(chunk, out):
        return isinstance(out, list) and len(out) == len(chunk)

    def _simpan(chunk, out, prov):
        """Simpan baris yang valid dari satu batch. Return jumlah disimpan."""
        n = 0
        for zh, id_ in zip(chunk, out):
            if id_ and id_ != zh and not has_mandarin(id_):
                ck = _cache_key(zh)
                _cache[ck] = id_
                stats[prov] += 1
                _cache_prov[ck] = prov
                n += 1
        return n

    def _belum():
        return [zh for zh in uniq
                if _cache_get(zh) is None or has_mandarin(_cache_get(zh) or zh)]

    def _run_rung(fn, label):
        """Satu rung rantai untuk baris yang belum masuk cache.
        Chunk TRANSLATE_CHUNK baris (satu request per episode kalau <= 300)."""
        still = _belum()
        if not still:
            return
        log.info("[tr] %d baris -> %s", len(still), label)
        n_total = 0
        for i in range(0, len(still), TRANSLATE_CHUNK):
            chunk = still[i:i + TRANSLATE_CHUNK]
            out = fn(chunk)
            n_saved = _simpan(chunk, out, label) if _batch_ok(chunk, out) else 0
            n_total += n_saved
            log.info("[tr] %s tersimpan %d/%d (sisa %d)", label, n_saved, len(chunk), len(_belum()))
            save_cache()
        log.info("[tr] %s total tersimpan %d/%d (sisa %d)", label, n_total, len(still), len(_belum()))

    # Rung 1: llama (Cloudflare, gratis).
    _run_rung(llama_translate, "llama")
    # Rung 2: Gemini, model per model (kuota per model terpisah).
    for _m in GEMINI_MODELS:
        _run_rung(lambda chunk, _m=_m: gemini_translate(chunk, _m), _m)
    # Rung 3: step (TipRouter, berbayar) — benteng terakhir.
    _run_rung(lambda chunk: tiprouter_translate(chunk, STEP_MODEL), "step")

    for s in segs:
        zh = (s.get("text_zh") or "").strip()
        if zh:
            cand = _cache_get(zh)
            # Jangan pernah menulis Mandarin ke text_id
            s["text_id"] = _clean_id(cand) if (cand and not has_mandarin(cand)) else ""

    done = sum(1 for s in segs if s.get("text_id"))
    failed_final = [{"start": s.get("start"), "end": s.get("end"),
                     "text_zh": (s.get("text_zh") or "").strip(),
                     "reason": "all_providers_failed"}
                    for s in segs
                    if (s.get("text_zh") or "").strip() and not s.get("text_id")]
    log.info("[tr] llama=%d gemini35=%d gemini31=%d gemini-latest=%d step=%d gagal=%d | %d/%d segmen",
             stats["llama"], stats["gemini-3.5-flash-lite"], stats["gemini-3.1-flash-lite"],
             stats["gemini-flash-lite-latest"], stats["step"], len(failed_final), done, len(segs))
    return segs, failed_final


# ───────────────────────── render ─────────────────────────
def _sub_path(p):
    return p.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def _ass_time(t):
    t = max(0.0, float(t))
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def write_ass(segs, path, vw, vh, font_size, margin_v):
    """ASS dengan PlayRes = ukuran video, supaya FontSize/MarginV presisi pixel.
    libass men-scale force_style terhadap script 384x288 kalau pakai SRT langsung."""
    header = (
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {vw}\nPlayResY: {vh}\nWrapStyle: 0\nScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{FONT_NAME},{font_size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,"
        f"-1,0,0,0,100,100,0,0,1,2,1,2,30,30,{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    lines = [header]
    for s in segs:
        txt = (s.get("text_id") or "").strip().replace("\r", "").replace("\n", "\\N")
        if not txt:
            continue
        lines.append(f"Dialogue: 0,{_ass_time(s['start'])},{_ass_time(s['end'])},Default,,0,0,0,,{txt}\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(lines))



def _pct(vals, q):
    v = sorted(vals)
    if len(v) == 1:
        return v[0]
    i = (len(v) - 1) * q / 100.0
    lo, hi = int(i), min(int(i) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (i - lo)


def compute_band(segs, vh):
    """Band blur statis dari bbox teks, tahan outlier OCR.
    Outlier (box sempit/tinggi karena deteksi rusak) dibuang, lalu y dipotong
    p10-p90 supaya tidak melebar ke konten atas/bawah. x tetap full extent
    (kalau dipotong, huruf Mandarin di baris terpanjang bisa lolos tanpa blur)."""
    boxes = [s["bbox"] for s in segs if s.get("bbox")]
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
    """Return (filter_complex_prefix, label_output) atau (None, None).
    none: tanpa blur sama sekali (V0, default) — subtitle ID dibakar apa adanya.
    static: satu rect fixed; ALWAYS_BLUR=True -> overlay selalu nyala (OCR miss aman),
    False -> hanya pada window tiap segmen. dynamic: rect per segmen (paling presisi)."""
    if mode == "none":
        return None, None

    def blur(h):
        # gblur: gumpalan halus, bukan kotak-kotak boxblur power 3 yang terlihat
        # seperti awan abu-abu. Sigma = radius/2 -> 10 untuk band 118px: teks
        # 45px sudah tidak terbaca, background masih kelihatan.
        s = max(2, min(BLUR_RADIUS, h // 2 - 1)) / 2
        return f"gblur=sigma={s:.1f}:steps=1"

    if mode == "dynamic":
        chain, cur = [], "[0:v]"
        # tinggi fixed dari band (kalau ada) supaya tiap box tidak melebar vertikal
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
    return (f"[0:v]split=2[main][cut];[cut]crop={w}:{h}:{x}:{y},{blur(h)}[b];"
            f"[main][b]overlay={x}:{y}:enable='{win}'[bg]", "[bg]")


def run_ffmpeg(cmd, dur, tag, bar=None, stem=""):
    """Jalankan ffmpeg (cmd sudah termasuk output), log progress tiap PROGRESS_PCT%.
    Progress detail hanya ke file log; bar terminal diperbarui live lewat
    postfix (episode, persen, detik)."""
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
    """dynamic = 1 overlay ffmpeg per baris subtitle, jadi biayanya linear
    dengan jumlah baris. Di atas DYNAMIC_MAX_BOX itu tidak realistis di CPU
    (37 baris > 1 jam), jadi dipaksa static (1 overlay band)."""
    if mode == "dynamic" and len(segs) > DYNAMIC_MAX_BOX:
        log.warning("[blur] %d segmen > %d -> dynamic dipaksa static "
                    "(overlay per baris terlalu lambat)", len(segs), DYNAMIC_MAX_BOX)
        return "static"
    return mode


def output_size(vw, vh):
    """Ukuran output render: 720p (sisi panjang 1280, proporsional, genap)
    kalau OUTPUT_720P dan input lebih besar; kalau tidak, None (= ukuran input).
    Subtitle dibakar di resolusi input dulu, baru di-scale — proporsi teks tetap."""
    if not OUTPUT_720P:
        return None
    m = max(vw, vh)
    if m <= 1280:
        return None
    f = 1280.0 / m
    return (max(2, int(round(vw * f / 2.0)) * 2),
            max(2, int(round(vh * f / 2.0)) * 2))


def subtitle_margin_v(mode, band, vw, vh, font_size):
    """MarginV ASS: mode blur (static/dynamic) menaruh sub Indo di tengah
    band Mandarin (blur menutupi teks aslinya, sub menggantikannya di
    tempat yang sama); mode=none (V0, tanpa blur) menaruh sub di bawah
    video (area subtitle umum) supaya tidak menimpa teks Mandarin yang
    tetap terlihat (2026-11-28: margin_v=602 menimpa band 0.63-0.718)."""
    if mode == "none" or not band:
        return int(vh * 0.06)
    center_y = (band[1] + band[3]) / 2
    return max(8, int(round((1 - center_y) * vh - font_size * 0.55)))


def render_hardsub(vid_path, srt_path, out_mp4, segs, vw, vh, blur_mode=None,
                   bar=None, stem=""):
    # None = baca global saat dipanggil (default arg statis tidak ikut --blur)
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
    write_ass(segs, ass_path, vw, vh, font_size, margin_v)
    log.info("[sub] %d baris font=%d margin_v=%d",
             sum(1 for s in segs if (s.get("text_id") or "").strip()), font_size, margin_v)
    sub = f"ass=filename='{_sub_path(ass_path)}'"

    if blur_mode == "none":
        log.info("[blur] mode=none, tanpa blur (V0)")
        blur_prefix, bg_label = None, None
    else:
        blur_prefix, bg_label = build_blur(segs, band, vw, vh, blur_mode) if band else (None, None)
    if blur_prefix and bg_label:
        # blur_prefix berakhir dengan bg_label (output overlay); chain ass di atasnya
        if out_size:
            fc = f"{blur_prefix};{bg_label}{sub}[v];[v]scale={out_size[0]}:{out_size[1]}[vout]"
            vmap = "[vout]"
        else:
            fc = f"{blur_prefix};{bg_label}{sub}[v]"
            vmap = "[v]"
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", vid_path, "-filter_complex", fc,
               "-map", vmap, "-map", "0:a?", "-c:a", "copy"]
    else:
        if blur_mode != "none":
            if band:
                log.info("[blur] build_blur gagal, fallback ke tanpa blur")
            else:
                log.info("[blur] tidak ada bbox teks, blur dilewati")
        vf = f"{sub},scale={out_size[0]}:{out_size[1]}" if out_size else sub
        cmd = ["ffmpeg", "-y", "-v", "error", "-i", vid_path, "-vf", vf, "-map", "0:v:0",
               "-map", "0:a?", "-c:a", "copy"]

    variants = []
    if use_nvenc:
        variants.append(["-c:v", "hevc_nvenc", "-preset", "p5", "-cq", "28"])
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


# ───────────────────────── pipeline ─────────────────────────
def _hardsub_ok(path):
    """MP4 dianggap jadi hanya kalau terbaca dan ada durasinya. Render yang
    dibatalkan meninggalkan file beberapa puluh byte yang dulu dianggap
    selesai (2026-11-28), sehingga render tidak pernah diulang."""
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
        # Resume per episode: cek fingerprint konfigurasi. Kalau berubah,
        # hasil lama tidak dipakai — episode diulang.
        if payload is not None and payload.get("fingerprint") != fingerprint():
            log.info("config berubah, ulang OCR: %s", stem)
            payload = None
        elif payload is not None:
            segs = payload.get("segments", [])
            segs, _n_cards = drop_name_cards(segs)
            if _n_cards:
                log.info("kartu nama dibuang: %d", _n_cards)
            log.info("pakai hasil OCR sebelumnya: %d segmen", len(segs))

    # OCR + Whisper jalan paralel (thread). Yang sudah ada di cache dilewati.
    need_ocr = segs is None
    need_whisper = not (payload and payload.get("whisper_applied")
                        and payload.get("whisper_fingerprint") == _whisper_fingerprint())
    if not need_ocr and not need_whisper:
        # Skip extract metode A (2026-11-30): OCR json + fusi Whisper sudah
        # ada dengan fingerprint cocok -> tidak ada stage yang butuh frame,
        # jadi decode ffmpeg (extract) dilewati. Perilaku ini sudah ada
        # (parallel_ocr_whisper tidak dipanggil di bawah); baris ini
        # membuatnya eksplisit di log, sejajar dengan skip extract notebook.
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

    # Translate kalau ada segmen yang belum punya text_id (episode baru,
    # atau segmen Whisper-only hasil fusi).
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
    jsons = sorted(glob.glob(os.path.join(PER_EP_DIR, "*_ocr.json")), key=natural_key)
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


def merge_videos(limit=0):
    vids = sorted(glob.glob(os.path.join(HARDSUB_DIR, "*_id_hardsub.mp4")), key=natural_key)
    if limit:
        vids = vids[:limit]
    if not vids:
        return
    total_mb = sum(os.path.getsize(v) for v in vids) / 1048576
    lst = os.path.join(WORK_DIR, "concat.txt")
    with open(lst, "w", encoding="utf-8") as f:
        for v in vids:
            f.write("file '" + v.replace("\\", "/").replace("'", "'\\''") + "'\n")
    out = os.path.join(MERGED_DIR, "merged_all_episodes_id_hardsub.mp4")
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
                        "-i", lst, "-c", "copy", out], capture_output=True, text=True)
    if r.returncode == 0:
        log.info("merge video: %d episode, %.0f MB -> %s", len(vids), total_mb, out)
    else:
        log.warning("merge video gagal: %s", (r.stderr or "").strip()[-300:])


def main():
    global BLUR_MODE
    ap = argparse.ArgumentParser(description="Suba local hardsub pipeline")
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

    setup_logging()
    log.info("Suba local start | profil=%s | log=%s | input=%s", PROFILE, LOG_FILE, INPUT_DIR)
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        log.error("ffmpeg/ffprobe tidak ada di PATH"); return 1

    exts = (".mp4", ".mkv", ".webm", ".mov", ".avi")
    videos = sorted([p for p in glob.glob(os.path.join(INPUT_DIR, "*"))
                     if p.lower().endswith(exts)], key=natural_key)
    if MAX_EPISODES:
        videos = videos[:MAX_EPISODES]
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
    # Bar episode (tqdm.auto: terminal lokal -> tqdm standar ke stderr,
    # tidak masuk file log; Colab tidak pakai jalur ini). Postfix menunjukkan
    # episode yang sedang diproses.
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
