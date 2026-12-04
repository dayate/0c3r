# Suba

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dayate/0c3r/blob/main/notebook/colab-suba-hardsub-v3.ipynb)

Pipeline otomatisasi V3.3 berbasis notebook (Google Colab & Kaggle) untuk mengekstrak *hardsub* bahasa Mandarin dari *short drama* vertikal (9:16), menerjemahkannya secara kontekstual per episode ke bahasa Indonesia, serta merender ulang video hardsub via NVENC GPU.

**Scope saat ini: fokus Mandarin (`zh`) ke Indonesia (`id`).** Notebook Colab/Kaggle adalah jalur utama; `local_pipeline.py` dan `gradio_app.py` adalah cermin lokal untuk testing, dengan `notebook/src/` sebagai sumber kebenaran.

## Cara kerja (V3.3)

1. **Auto-Kalibrasi Konteks & ROI (`cell_02c_calibrate.py`)** — mengekstrak `drama_context.yaml` dari screenshot detail drama (judul, sinopsis, daftar tokoh/Pinyin) dan menjalankan `auto_probe_roi` (15–20 sampel frame episode 1–2) dengan padding rapat (`pad_top = min(0.04, 0.75 * med_h)`) plus output `roi_preview.jpg`.
2. **Fast Pure OCR V3.3 (`cell_04_ocr.py`)** — crop native langsung di FFmpeg (`FPS=2.5`, `UPSCALE=1`, `TEXT_GATE=False`), batas deteksi `Det.limit_type="max"` & `Det.limit_side_len=960`, *frame deduplication* sekuensial (`FRAME_DEDUPE_THRESHOLD=1.8`), RapidOCR ONNX GPU (`PP-OCRv6`), *fuzzy tracking* (`TRACK_FUZZY_MIN=0.85`) + *majority voting*, filter *noise* Latin/flash/1-karakter & *overlap* CJK horizontal, *auto-fallback* ke `WIDE_ROI` jika segmen < 3 pada episode > 45 detik, serta paralel 2 GPU di Kaggle (`OCR_WORKERS=2`).
3. **Verifikasi ASR Opsional (`cell_05_whisper.py`)** — `WHISPER_ENABLED=False` dan `ENABLE_FUNASR_VERIFY=False` secara default (mode V3 OCR murni). Tetap tersedia secara opt-in (`funasr` `paraformer-zh` untuk segmen confidence rendah/celah kosong, atau `faster-whisper`).
4. **Auto-Glossary & Translate Kontekstual (`cell_06_translate.py`)** — pass Auto-Glossary 1x dari episode awal ke `drama_context.yaml`, lalu terjemahkan seluruh segmen per episode secara berurutan (`TRANSLATE_MODE="episode"`, `TRANSLATE_EPISODE_CHUNK=80`, `TRANSLATE_CONTEXT_LINES=4`) lewat rantai free-first **Cloudflare Llama (`LLAMA_CHUNK=60`) → Gemini Flash-Lite (`3.5 → 3.1 → latest`) → TipRouter Step (`step-3.7-flash`)**. Kegagalan API bersifat non-blocking (`*_review.json`, `FAILED_EPISODES`), dan validator menolak SRT Indonesia yang masih membocorkan karakter Mandarin.
5. **Render & Merge (`cell_07_render.py` – `cell_09_merge_vid.py`)** — generate `.ass` dengan `PlayResX/Y` native (`SUB_POS_MODE="below_zh"`, `BLUR_MODE="none"` default, atau `static`/`dynamic`), encode via `hevc_nvenc`/`h264_nvenc` (fallback `libx264`), merge SRT + chapter timestamps, serta merge video maraton via `concat -c copy`.

Semua tahap resumable: fingerprint OCR ikut memvalidasi `native_crop_v3`, `v31_opt`, `det_limit: max:960`, ROI, FPS, dan profil; episode yang sudah valid dilewati saat run ulang.

## Struktur

```text
local_pipeline.py                entry point lokal (testing, cermin notebook)
gradio_app.py                    UI lokal opsional berbasis Gradio
profiles.yaml                    profil device (colab, kaggle, pc, vm, instabox)
suba_config.json                 override durasi chunk + batas episode lokal
notebook/
  build_colab_nb.py              generator deterministik notebook Colab & Kaggle V3
  colab-suba-hardsub-v3.ipynb    notebook Google Colab V3.3 (15 cell)
  kaggle-suba-hardsub-v3.ipynb   notebook Kaggle 2x T4 V3.3 (15 cell)
  src/                           sumber tiap cell + modul bersama di shared/
    shared/                      drama_context, fingerprints, funasr_verify, job_state,
                                 media, multisub, namecard, qa_density, require,
                                 roi_probe, srt_utils, validate, zh_norm
tests/                           unit test & smoke test (pytest)
tools/check_render.py            pembanding video source vs hasil render
docs/                            PRD V3.3, Technical Spec V3.3, panduan Kaggle/Lokal, ADR
glossary/                        glosarium YAML bawaan dan contoh per drama
input/                           taruh video & screenshot drama di sini (tidak di-commit)
output/                          SRT + hardsub + merged (tidak di-commit)
work/                            checkpoint & cache sementara (tidak di-commit)
```

## Quickstart (Colab / Kaggle)

1. Buka `notebook/colab-suba-hardsub-v3.ipynb` di Google Colab (atau `notebook/kaggle-suba-hardsub-v3.ipynb` di Kaggle dengan `GPU T4 x2` & `Internet On`).
2. Tambahkan API key di **Secrets** (minimal satu provider translate: `CF_ACCOUNT_ID` + `CF_API_TOKEN`, `GEMINI_API_KEY`, atau `TIPROUTER_API_KEY`).
3. Taruh episode `.mp4` dan screenshot info drama (`.jpg`/`.png`) di folder input (`DRAMA_NAME` atau `EPISODES_DIR`).
4. Jalankan cell **Setup Runtime** → **Konfigurasi Drama** → **Kalibrasi Konteks & ROI** (cek `roi_preview.jpg` & daftar nama) → **Run Pipeline Auto** → **Render** → **Merge**.

## Secret yang dibutuhkan

| Nama | Wajib? | Fungsi | Sumber |
|---|---|---|---|
| `CF_ACCOUNT_ID` | Opsional | Account ID Cloudflare Workers AI (Llama) | Dashboard Cloudflare |
| `CF_API_TOKEN` | Opsional | API token Workers AI | Dashboard Cloudflare |
| `GEMINI_API_KEY` | Opsional | Terjemahan cadangan + ekstraksi konteks gambar | Google AI Studio |
| `TIPROUTER_API_KEY` | Opsional | Cadangan terakhir (`step-3.7-flash`) | Akun TipRouter |
| `HF_TOKEN` | Opsional | Percepat unduh model ASR jika opt-in diaktifkan | Hugging Face |

Minimal satu provider terjemahan harus memiliki key; jika tidak ada satu pun, tahap `preflight` akan menghentikan pipeline sebelum OCR/translate berjalan.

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
