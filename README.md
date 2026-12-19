# Suba

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dayate/0c3r/blob/main/notebook/colab-suba-hardsub-v3.ipynb)

Pipeline otomatisasi V3.5+ berbasis notebook (Google Colab & Kaggle) serta terminal (`colab_batch.py` via `colab-cli`) untuk mengekstrak *hardsub* bahasa Mandarin dari *short drama* vertikal (9:16), menerjemahkannya secara kontekstual per episode ke bahasa Indonesia, serta merender ulang video hardsub via NVENC GPU.

**Scope saat ini: fokus Mandarin (`zh`) ke Indonesia (`id`).** Notebook Colab/Kaggle dan `colab_batch.py` adalah jalur utama; `local_pipeline.py` dan `gradio_app.py` adalah cermin lokal untuk testing, dengan `notebook/src/` sebagai sumber kebenaran.

## Cara kerja (V3.5+)

1. **Auto-Kalibrasi Konteks, ROI & Auto-Rename (`cell_02c_calibrate.py`, `series_sync.py`)** — mengekstrak `drama_context.yaml` dari metadata lokal (`.json`/`.txt`) dan/atau screenshot detail drama (judul, sinopsis, daftar tokoh/Pinyin, gender, dan cek kelengkapan jumlah episode), otomatis me-rename folder `input/` & `output/` bernama random menjadi judul drama (`title_id` → fallback `title_zh` via `AUTO_RENAME_SERIES=True`), menjalankan `auto_probe_roi` (15–20 sampel frame episode 1–2) dengan padding rapat (`pad_top = min(0.055, 1.15 * med_h)`), serta menyediakan widget kalibrasi ROI & frame interaktif di output cell (`roi_locked=True`).
2. **Batch Mode Auto-Run & Colab CLI (`cell_03b_batch.py`, `colab_batch.py`)** — memilih banyak atau semua Series aktif sekaligus (`series_first` default/hemat disk atau `stage_first`), auto-kalibrasi non-blocking (`roi_locked` tetap dihormati), auto-retry 1x sebelum merge, *continue-on-error* per Series, isolasi & pembersihan otomatis cache video lokal (`LOCAL_DIR/episodes/<series_slug>/`), *lazy debug log* bebas blok kosong, serta mode terminal `colab_batch.py` (Windows & Ubuntu/Linux) otomatis GPU T4 dengan cold-start cepat (`uv pip` + `apt` paralel tanpa `modelscope`), auto-retry error jaringan `ColabCli`, sinkronisasi **Google Drive API v3** (`gdrive_api.py`, cache MD5 + pull selektif + skip file scratch), dan auto-rerender saat `*_id.srt` lebih baru.
3. **Fast Pure OCR V3.5 (`cell_04_ocr.py`)** — crop native langsung di FFmpeg dengan reader thread (`OCR_HWACCEL=True`, `FPS=2.5`, `UPSCALE=1`, `TEXT_GATE=False`), batas deteksi `Det.limit_type="max"` & `Det.limit_side_len=960`, *frame deduplication* sekuensial (`FRAME_DEDUPE_THRESHOLD=1.8`), RapidOCR ONNX GPU (`PP-OCRv6`), *fuzzy tracking* (`TRACK_FUZZY_MIN=0.85`) + *majority voting*, filter *noise* V3.4–V3.5 (horizontal gap split, strip plat/serial/badge, keypad/phone UI, outro tinggi berlebih, Latin/flash/1-karakter & *overlap* CJK horizontal), *auto-fallback* ke `WIDE_ROI` jika segmen < 3 pada episode > 45 detik, serta paralel 2 GPU di Kaggle (`OCR_WORKERS=2`).
4. **Pelengkap ASR FunASR (`cell_05_whisper.py`, `funasr_verify.py`, `cell_06_translate.py`)** — `ENABLE_FUNASR_VERIFY=True` secara default di Colab/Kaggle/CLI (opt-out lewat `ENABLE_FUNASR_VERIFY=False` atau `--no-asr`): memakai `paraformer-zh-v5` (`hub="hf"`) + `fsmn-vad` + `ct-punc` + **`funasr/fa-zh` forced alignment** (timestamp karakter 10ms, split jeda `>= 0.45s`), filter 1-char/weak-pair/phrase-repeat hallucination, *hotword* dari `names`/`terms`/`characters` di `drama_context.yaml`, serta penanda `[ASR]` saat translate untuk koreksi homofon kontekstual & `[DROP]` otomatis lirik BGM/OST (dengan *graceful fallback* ke OCR murni jika gagal memuat model; `WHISPER_ENABLED=False` default).
5. **Auto-Glossary & Translate Kontekstual (`cell_06_translate.py`)** — pass Auto-Glossary 1x dari episode awal ke `drama_context.yaml` (filter anti-Pinyin, kata non-nama, dan proteksi nama existing), lalu terjemahkan per episode (`TRANSLATE_WORKERS=2`, `TRANSLATE_MODE="episode"`, `TRANSLATE_EPISODE_CHUNK=80`, `TRANSLATE_CONTEXT_LINES=4`, `TRANSLATE_BISECT_MIN=10`, `TRANSLATE_TIMEOUT=60`) lewat rantai default `TRANSLATE_PROVIDER="auto"`: **Gemini (`gemini-3.1-flash-lite` → `gemini-flash-lite-latest` → `gemini-3.5-flash-lite` → `gemini-3-flash-preview` → `gemini-3.8-flash`, multi-key round-robin & fast-skip 429 harian) → Cloudflare (`@cf/aisingapore/gemma-sea-lion-v4-27b-it` → `@cf/meta/llama-3.3-70b-instruct-fp8-fast`, `LLAMA_CHUNK=25`)**, dengan TipRouter (`step-3.7-flash`) opt-in via `TIPROUTER_ENABLED=True`. Dilengkapi guard pergeseran baris (`detect_batch_alignment_shift`), pembersihan otomatis `*_review.json` lama, error handling non-blocking (`FAILED_EPISODES`), strip markdown, dan validator penolak Mandarin bocor.
6. **Render, Retry & Merge (`cell_07_render.py` – `cell_09_merge_vid.py`)** — generate `.ass` dengan `PlayResX/Y` native & balanced 2-line wrap (`SUB_POS_MODE="below_zh"`, `BLUR_MODE="none"` default, atau `static`/`dynamic`), encode paralel via NVENC (`RENDER_WORKERS=2` Colab/PC, `3` Kaggle, `NVENC_PRESET="p5"`, `CQ 31`/`27`, `-spatial-aq 1 -rc-lookahead 20 -bf 3 -b_ref_mode middle`, `NVENC_MAXRATE_FACTOR=2.0`, `NVENC_MIN_MAXRATE=1_200_000`, `NVENC_HWACCEL=True`, fallback `libx264`), cell opsional **Retry Episode Gagal (`cell_07b_retry_failed.py`)**, serta penamaan output otomatis sesuai judul (`001 - <Judul>.mp4`, `<Judul> - Full ID.srt`, `<Judul> - Full ID Hardsub.mp4`) dengan normalisasi *outlier-only* sebelum `concat -c copy -movflags +faststart` dan auto-skip saat resume.

Semua tahap resumable: fingerprint OCR ikut memvalidasi `native_crop_v3`, `v31_opt`, `det_limit: max:960`, ROI, FPS, dan profil; episode yang sudah valid dilewati saat run ulang.

## Struktur

```text
colab_batch.py                   CLI Batch Mode headless via google-colab-cli (GPU T4 + Drive API v3, Windows/Linux)
.env.colab.example               template API token & config untuk colab_batch.py
local_pipeline.py                entry point lokal (testing, cermin notebook)
gradio_app.py                    UI lokal opsional berbasis Gradio
profiles.yaml                    profil device (colab, kaggle, pc, vm, instabox)
suba_config.json                 override durasi chunk + batas episode lokal
GLOSSARY.md                      glosarium istilah resmi domain Suba
notebook/
  build_colab_nb.py              generator deterministik thin-launcher Colab & Kaggle V3
  colab-suba-hardsub-v3.ipynb    notebook Google Colab V3.5+ (21 cell)
  kaggle-suba-hardsub-v3.ipynb   notebook Kaggle 2x T4 V3.5+ (21 cell)
  src/                           sumber cell (nb_runtime, colab_cli_runner, cell_00..cell_10, cell_03b_batch, cell_07b_retry_failed)
    shared/                      batch_runner, drama_context, fingerprints, funasr_verify, gdrive_api, job_state,
                                 media, multisub, namecard, qa_density, require,
                                 roi_probe, series_sync, srt_utils, validate, zh_norm
tests/                           unit test & smoke test (pytest)
tools/check_render.py            pembanding video source vs hasil render
docs/                            PRD, Technical Spec, panduan Colab CLI/Kaggle/Lokal, ADR-001..007
input/                           taruh video, metadata (.json/.txt), & screenshot drama di sini (tidak di-commit)
output/                          SRT + hardsub + merged (tidak di-commit)
work/                            checkpoint & cache sementara (tidak di-commit)
```

## Quickstart (Colab / Kaggle)

1. Buka `notebook/colab-suba-hardsub-v3.ipynb` di Google Colab (atau `notebook/kaggle-suba-hardsub-v3.ipynb` di Kaggle dengan `GPU T4 x2` & `Internet On`).
2. Tambahkan API key di **Secrets** (minimal satu provider translate: `GEMINI_API_KEY` atau `CF_ACCOUNT_ID` + `CF_API_TOKEN`, atau `TIPROUTER_API_KEY` jika `TIPROUTER_ENABLED=True`).
3. Taruh episode `.mp4` dan opsional metadata lokal (`.json`/`.txt`) atau screenshot info drama (`.jpg`/`.png`) di folder input (`input/<JudulSeries>` atau `input/WAITING/<JudulSeries>` di Colab; `/kaggle/input/<dataset>` di Kaggle).
4. Jalankan cell **Setup Runtime** → **Konfigurasi Drama** (pilih series di dropdown interaktif atau lanjut ke **Cell 3B — Batch Mode Auto-Run** untuk memproses banyak Series sekaligus) → *(opsional)* **Kalibrasi Konteks & ROI** → **Extract & OCR** → **Translate** → **Render** → *(opsional)* **Retry Episode Gagal** → **Merge**.

## Quickstart Colab CLI (`colab_batch.py`, Tanpa Browser — Windows & Linux)

```powershell
# 1. Setup 1x rclone lokal (OAuth Client ID pribadi) agar bebas popup izin Google Drive selamanya
.\.venv\Scripts\python.exe colab_batch.py setup-rclone

# 2. Salin .env.colab.example -> .env.colab lalu isi API key (atau export di shell)
#    (Di Ubuntu/Linux, `list` & `run --pick` otomatis membaca Drive API v3 tanpa Google Drive Desktop)
.\.venv\Scripts\python.exe colab_batch.py list
.\.venv\Scripts\python.exe colab_batch.py run --dry-run
.\.venv\Scripts\python.exe colab_batch.py run
```

## Secret yang dibutuhkan

| Nama | Wajib? | Fungsi | Sumber |
|---|---|---|---|
| `GEMINI_API_KEY` | Opsional | Provider utama (`TRANSLATE_PROVIDER="auto"`) + ekstraksi konteks gambar; bisa ditambah `GEMINI_API_KEY_2..10` atau `GEMINI_API_KEYS` (project GCP berbeda) | Google AI Studio |
| `CF_ACCOUNT_ID` | Opsional | Account ID Cloudflare Workers AI (Sea-Lion / Llama cadangan) | Dashboard Cloudflare |
| `CF_API_TOKEN` | Opsional | API token Workers AI | Dashboard Cloudflare |
| `TIPROUTER_API_KEY` | Opsional | Cadangan opt-in (`step-3.7-flash`, aktifkan `TIPROUTER_ENABLED=True`) | Akun TipRouter |
| `HF_TOKEN` | Opsional | Percepat unduh model FunASR dari Hugging Face (default aktif di Colab/Kaggle/CLI) | Hugging Face |

Minimal satu provider terjemahan yang aktif harus memiliki key; jika tidak ada satu pun, tahap `preflight` akan menghentikan pipeline sebelum OCR/translate berjalan.

## Build Notebook & Testing Lokal

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt

.\.venv\Scripts\python.exe notebook\build_colab_nb.py
.\.venv\Scripts\python.exe notebook\build_colab_nb.py --profile kaggle
.\.venv\Scripts\python.exe -m pytest tests -q -rs

.\.venv\Scripts\python.exe local_pipeline.py --limit 1
.\.venv\Scripts\python.exe local_pipeline.py --profile pc
```

Detail operasional masing-masing environment tersedia di [docs/GUIDE-COLAB-CLI.md](docs/GUIDE-COLAB-CLI.md), [docs/GUIDE-KAGGLE.md](docs/GUIDE-KAGGLE.md), dan [docs/GUIDE-LOCAL.md](docs/GUIDE-LOCAL.md), daftar istilah di [GLOSSARY.md](GLOSSARY.md), serta spesifikasi lengkap di [docs/TECHNICAL-SPEC.md](docs/TECHNICAL-SPEC.md).

## Batasan

1. Hanya mendukung *hardsub* Mandarin (`zh`) ke subtitle Indonesia (`id`).
2. Untuk pemakaian pribadi atau riset.
3. Hasil terjemahan mesin perlu ditinjau bila ada baris masuk daftar `*_review.json`.

Lisensi: MIT. Lihat file [LICENSE](LICENSE).
