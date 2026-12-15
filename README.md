# Suba

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dayate/0c3r/blob/main/notebook/colab-suba-hardsub-v3.ipynb)

Pipeline otomatisasi V3.5 berbasis notebook (Google Colab & Kaggle) untuk mengekstrak *hardsub* bahasa Mandarin dari *short drama* vertikal (9:16), menerjemahkannya secara kontekstual per episode ke bahasa Indonesia, serta merender ulang video hardsub via NVENC GPU.

**Scope saat ini: fokus Mandarin (`zh`) ke Indonesia (`id`).** Notebook Colab/Kaggle adalah jalur utama; `local_pipeline.py` dan `gradio_app.py` adalah cermin lokal untuk testing, dengan `notebook/src/` sebagai sumber kebenaran.

## Cara kerja (V3.5)

1. **Auto-Kalibrasi Konteks & ROI (`cell_02c_calibrate.py`)** — mengekstrak `drama_context.yaml` dari metadata lokal (`.json`/`.txt`) dan/atau screenshot detail drama (judul, sinopsis, daftar tokoh/Pinyin, gender, dan cek kelengkapan jumlah episode), menjalankan `auto_probe_roi` (15–20 sampel frame episode 1–2) dengan padding rapat (`pad_top = min(0.04, 0.75 * med_h)`), serta menyediakan widget kalibrasi ROI & frame interaktif di output cell (ganti episode/detik/acak frame, ketik angka atau geser slider `x0/y0/x1/y1`, *Auto-Probe Ulang*, *Reset WIDE_ROI*, dan kunci otomatis ke `drama_context.yaml` dengan `roi_locked=True`).
2. **Fast Pure OCR V3.5 (`cell_04_ocr.py`)** — crop native langsung di FFmpeg dengan reader thread (`OCR_HWACCEL=True`, `FPS=2.5`, `UPSCALE=1`, `TEXT_GATE=False`), batas deteksi `Det.limit_type="max"` & `Det.limit_side_len=960`, *frame deduplication* sekuensial (`FRAME_DEDUPE_THRESHOLD=1.8`), RapidOCR ONNX GPU (`PP-OCRv6`), *fuzzy tracking* (`TRACK_FUZZY_MIN=0.85`) + *majority voting*, filter *noise* V3.4–V3.5 (horizontal gap split, strip plat/serial/badge, keypad/phone UI, outro tinggi berlebih, Latin/flash/1-karakter & *overlap* CJK horizontal), *auto-fallback* ke `WIDE_ROI` jika segmen < 3 pada episode > 45 detik, serta paralel 2 GPU di Kaggle (`OCR_WORKERS=2`).
3. **Verifikasi ASR Opsional (`cell_05_whisper.py`)** — `WHISPER_ENABLED=False` dan `ENABLE_FUNASR_VERIFY=False` secara default (mode V3 OCR murni). Tetap tersedia secara opt-in (`funasr` `paraformer-zh` untuk segmen confidence rendah/celah kosong, atau `faster-whisper`).
4. **Auto-Glossary & Translate Kontekstual (`cell_06_translate.py`)** — pass Auto-Glossary 1x dari episode awal ke `drama_context.yaml` (dengan filter anti-Pinyin, filter kata non-nama, dan proteksi nama yang sudah ada), lalu terjemahkan seluruh segmen per episode (`TRANSLATE_WORKERS=2`, `TRANSLATE_MODE="episode"`, `TRANSLATE_EPISODE_CHUNK=80`, `TRANSLATE_CONTEXT_LINES=4`, `TRANSLATE_BISECT_MIN=10`, `TRANSLATE_TIMEOUT=60`) lewat rantai default `TRANSLATE_PROVIDER="auto"`: **Gemini (`3.6-flash` → `flash-lite-latest` → `3.1-flash-lite`, mendukung multi-key `GEMINI_API_KEY_2..10` / `GEMINI_API_KEYS` & fast-skip 429 harian) → Cloudflare (`mistral-small-3.1-24b-instruct` → `llama-3.3-70b-instruct-fp8-fast`, `LLAMA_CHUNK=25`)**, dengan TipRouter (`step-3.7-flash`) opt-in via `TIPROUTER_ENABLED=True`. Dilengkapi guard pergeseran baris (`detect_batch_alignment_shift`), pembersihan otomatis `*_review.json` lama, error handling non-blocking (`FAILED_EPISODES`), strip markdown, dan validator penolak Mandarin bocor.
5. **Render, Retry & Merge (`cell_07_render.py` – `cell_09_merge_vid.py`)** — generate `.ass` dengan `PlayResX/Y` native & balanced 2-line wrap (`SUB_POS_MODE="below_zh"`, `BLUR_MODE="none"` default, atau `static`/`dynamic`), encode paralel via NVENC (`RENDER_WORKERS=2` Colab / `3` Kaggle, `NVENC_PRESET="p3"`, `NVENC_HWACCEL=True`, fallback `libx264`), cell opsional **Retry Episode Gagal (`cell_07b_retry_failed.py`)**, merge SRT + chapter timestamps + QA density, serta merge video maraton dengan normalisasi *outlier-only* sebelum `concat -c copy -movflags +faststart`.

Semua tahap resumable: fingerprint OCR ikut memvalidasi `native_crop_v3`, `v31_opt`, `det_limit: max:960`, ROI, FPS, dan profil; episode yang sudah valid dilewati saat run ulang.

## Struktur

```text
local_pipeline.py                entry point lokal (testing, cermin notebook)
gradio_app.py                    UI lokal opsional berbasis Gradio
profiles.yaml                    profil device (colab, kaggle, pc, vm, instabox)
suba_config.json                 override durasi chunk + batas episode lokal
notebook/
  build_colab_nb.py              generator deterministik notebook Colab & Kaggle V3
  colab-suba-hardsub-v3.ipynb    notebook Google Colab V3.5 (19 cell)
  kaggle-suba-hardsub-v3.ipynb   notebook Kaggle 2x T4 V3.5 (19 cell)
  src/                           sumber tiap cell (cell_00..cell_10, termasuk cell_07b_retry_failed)
    shared/                      drama_context, fingerprints, funasr_verify, job_state,
                                 media, multisub, namecard, qa_density, require,
                                 roi_probe, series_sync, srt_utils, validate, zh_norm
tests/                           unit test & smoke test (pytest)
tools/check_render.py            pembanding video source vs hasil render
docs/                            PRD V3.5, Technical Spec V3.5, panduan Kaggle/Lokal, ADR
input/                           taruh video, metadata (.json/.txt), & screenshot drama di sini (tidak di-commit)
output/                          SRT + hardsub + merged (tidak di-commit)
work/                            checkpoint & cache sementara (tidak di-commit)
```

## Quickstart (Colab / Kaggle)

1. Buka `notebook/colab-suba-hardsub-v3.ipynb` di Google Colab (atau `notebook/kaggle-suba-hardsub-v3.ipynb` di Kaggle dengan `GPU T4 x2` & `Internet On`).
2. Tambahkan API key di **Secrets** (minimal satu provider translate: `GEMINI_API_KEY` atau `CF_ACCOUNT_ID` + `CF_API_TOKEN`, atau `TIPROUTER_API_KEY` jika `TIPROUTER_ENABLED=True`).
3. Taruh episode `.mp4` dan opsional metadata lokal (`.json`/`.txt`) atau screenshot info drama (`.jpg`/`.png`) di folder input (`input/<JudulSeries>` atau `input/WAITING/<JudulSeries>` di Colab; `/kaggle/input/<dataset>` di Kaggle).
4. Jalankan cell **Setup Runtime** → **Konfigurasi Drama** (pilih series di dropdown interaktif yang otomatis mendeteksi status `ON-PROGRESS` / `WAITING` / `DONE` & menyinkronkan folder `input/` + `output/`) → **Kalibrasi Konteks & ROI** (cek `roi_preview.jpg` & daftar nama) → **Extract & OCR** → **Translate** → **Render** → *(opsional)* **Retry Episode Gagal** → **Merge**.

## Secret yang dibutuhkan

| Nama | Wajib? | Fungsi | Sumber |
|---|---|---|---|
| `GEMINI_API_KEY` | Opsional | Provider utama (`TRANSLATE_PROVIDER="auto"`) + ekstraksi konteks gambar; bisa ditambah `GEMINI_API_KEY_2..10` atau `GEMINI_API_KEYS` (project GCP berbeda) | Google AI Studio |
| `CF_ACCOUNT_ID` | Opsional | Account ID Cloudflare Workers AI (Mistral/Llama cadangan) | Dashboard Cloudflare |
| `CF_API_TOKEN` | Opsional | API token Workers AI | Dashboard Cloudflare |
| `TIPROUTER_API_KEY` | Opsional | Cadangan opt-in (`step-3.7-flash`, aktifkan `TIPROUTER_ENABLED=True`) | Akun TipRouter |
| `HF_TOKEN` | Opsional | Percepat unduh model ASR jika opt-in diaktifkan | Hugging Face |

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

Detail operasional masing-masing environment tersedia di [docs/GUIDE-KAGGLE.md](docs/GUIDE-KAGGLE.md) dan [docs/GUIDE-LOCAL.md](docs/GUIDE-LOCAL.md), serta spesifikasi lengkap di [docs/TECHNICAL-SPEC.md](docs/TECHNICAL-SPEC.md).

## Batasan

1. Hanya mendukung *hardsub* Mandarin (`zh`) ke subtitle Indonesia (`id`).
2. Untuk pemakaian pribadi atau riset.
3. Hasil terjemahan mesin perlu ditinjau bila ada baris masuk daftar `*_review.json`.

Lisensi: MIT. Lihat file [LICENSE](LICENSE).
