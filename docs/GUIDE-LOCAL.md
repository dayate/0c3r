# Panduan Lokal — Suba V3.5

> **Catatan peran:** Jalur utama produksi adalah notebook `notebook/colab-suba-hardsub-v3.ipynb` dan `notebook/kaggle-suba-hardsub-v3.ipynb`. `local_pipeline.py` dan `gradio_app.py` adalah cermin lokal untuk pengujian dan pemakaian di PC sendiri, mengimpor modul bersama dari `notebook/src/shared/`.

## Prasyarat
- Python 3.11+ (disarankan memakai `.venv` di folder repo)
- `ffmpeg` dan `ffprobe` tersedia di `PATH` (dengan dukungan `libass`)
- Minimal satu API key translate di environment variable (atau file `.env` lokal):
  - `GEMINI_API_KEY` (Google Gemini — default utama pada `TRANSLATE_PROVIDER="auto"`),
  - `CF_ACCOUNT_ID` + `CF_API_TOKEN` (Cloudflare Workers AI — Mistral/Llama cadangan),
  - `TIPROUTER_API_KEY` (TipRouter Step — opt-in jika `TIPROUTER_ENABLED=True`).

## Instalasi

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt
```

## Menjalankan Pipeline Lokal

```powershell
.\.venv\Scripts\python.exe local_pipeline.py --limit 1
.\.venv\Scripts\python.exe local_pipeline.py
.\.venv\Scripts\python.exe local_pipeline.py --no-render
.\.venv\Scripts\python.exe local_pipeline.py --profile pc
.\.venv\Scripts\python.exe local_pipeline.py --blur static
```

Profil tersedia di `profiles.yaml`: `pc` (default lokal V3.5: `fps=2.5`, `upscale=1`, `text_gate=false`, `ocr_hwaccel=true`, `whisper_enabled=false`, `blur_mode=none`, `render_workers=2`, `crf=26`), `vm`, `instabox`, `colab` (`render_workers=2`), dan `kaggle` (`ocr_workers=2`, `render_workers=3`). Nilai di `suba_config.json` dapat menimpa parameter tertentu seperti `MAX_CHUNK_DURATION` dan `MAX_EPISODES`.

## Struktur Direktori Lokal
- `input/`: taruh file `.mp4`, opsional metadata lokal `.json`/`.txt`, dan screenshot info drama `.jpg`/`.png`
- `output/per_episode/`: `*_ocr.json`, `*_zh.srt`, `*_id.srt`, `*_review.json`
- `output/hardsub/`: video MP4 hasil render per episode
- `output/merged/`: gabungan SRT, chapter timestamps, dan video maraton
- `work/`: chunk cache OCR, file `.ass` sementara, dan `merge_norm/`
- `log.txt`: log eksekusi lokal

## Knob Konfigurasi Utama (V3.5)

| Parameter | Default (`pc` / `colab`) | Fungsi |
|---|---|---|
| `FPS` | `2.5` | Sampling OCR native FFmpeg |
| `UPSCALE` | `1` | Tanpa upscale CPU (kecepatan tinggi) |
| `TEXT_GATE` | `False` | Tidak menyaring hanya teks putih murni |
| `OCR_HWACCEL` | `True` | Hardware decode FFmpeg untuk pipe OCR |
| `FRAME_DEDUPE_THRESHOLD` | `1.8` | Ambang L1 thumbnail grayscale 64x16 untuk skip frame identik |
| `TRACK_FUZZY_MIN` | `0.85` | Ambang fuzzy tracking + majority voting |
| `WHISPER_ENABLED` | `False` | Default V3 pure OCR; aktifkan bila butuh alignment ASR |
| `ENABLE_FUNASR_VERIFY` | `False` | Verifikasi opsional FunASR `paraformer-zh` untuk segmen rapuh |
| `TRANSLATE_PROVIDER` | `"auto"` | Urutan provider (`auto`: Gemini 3 model multi-key → Cloudflare; atau `"gemini"` / `"cloudflare"`) |
| `TRANSLATE_WORKERS` | `2` (`1` di VM/Instabox) | Jumlah episode paralel saat translate (`TRANSLATE_TIMEOUT=60`) |
| `TIPROUTER_ENABLED` | `False` | Aktifkan `True` jika ingin memakai cadangan TipRouter |
| `TRANSLATE_MODE` | `"episode"` | Terjemahan sekuensial per episode (`chunk=80`, `LLAMA_CHUNK=25`, `bisect_min=10`) |
| `TRANSLATE_ON_ERR` | `"continue"` | Non-blocking; episode gagal dicatat ke `*_review.json` |
| `BLUR_MODE` | `"none"` | `none` (`below_zh`), `static` (1 band blur), atau `dynamic` |
| `RENDER_WORKERS` | `2` (`3` di Kaggle) | Jumlah worker paralel render episode |
| `NVENC_PRESET` / `NVENC_HWACCEL` | `"p5"` / `True` | Preset NVENC (`CQ 31` HEVC) & decode CUDA saat render |
| `CRF` / `VIDEO_CODEC` | `26` / `"hevc"` | Kualitas `libx264` lokal; di GPU memakai `hevc_nvenc`/`h264_nvenc` |

## UI Gradio Lokal & Verifikasi Render

```powershell
.\.venv\Scripts\python.exe gradio_app.py
.\.venv\Scripts\python.exe tools\check_render.py input output\hardsub
```
