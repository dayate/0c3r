# Dokumentasi Suba V3.3

Dokumentasi aktif untuk pipeline **Suba Hardsub V3.3** (pure OCR, auto-ROI, dan translate kontekstual per episode). Lihat [../README.md](../README.md) untuk ringkasan cepat.

## Daftar Dokumen

| Dokumen | Tujuan |
|---|---|
| [PRD.md](PRD.md) | Ringkasan produk, masalah V2 yang diselesaikan, scope, dan target metrik V3.3 |
| [TECHNICAL-SPEC.md](TECHNICAL-SPEC.md) | Arsitektur sistem, struktur modul, spesifikasi komponen V3.3, dan konfigurasi default |
| [GUIDE-KAGGLE.md](GUIDE-KAGGLE.md) | Panduan lengkap menjalankan `kaggle-suba-hardsub-v3.ipynb` secara privat di Kaggle 2x T4 |
| [GUIDE-LOCAL.md](GUIDE-LOCAL.md) | Panduan menjalankan dan menguji pipeline secara lokal (`local_pipeline.py` / `gradio_app.py`) |
| [adr/](adr/) | Catatan keputusan arsitektur (ADR-001 s.d. ADR-005) |

## Keputusan Arsitektur Aktif (V3.3)

- **Notebook utama (15 cell):** `notebook/colab-suba-hardsub-v3.ipynb` (1x T4) dan `notebook/kaggle-suba-hardsub-v3.ipynb` (2x T4 paralel), dibangun deterministik dari `notebook/src/` oleh `notebook/build_colab_nb.py`.
- **Bahasa:** sumber hardsub Mandarin (`zh`), target subtitle Indonesia (`id`).
- **OCR V3.3:** native FFmpeg crop, `FPS=2.5`, `UPSCALE=1`, `TEXT_GATE=False`, `Det.limit_type="max"`, `Det.limit_side_len=960`, *frame dedupe* sekuensial (`1.8`), *fuzzy tracking* (`>= 0.85`) + *majority voting*, `auto_probe_roi` dengan padding rapat, dan *auto-fallback* `WIDE_ROI`.
- **ASR:** `WHISPER_ENABLED=False` dan `ENABLE_FUNASR_VERIFY=False` secara default (opt-in bila sumber video sangat rusak/tertutup watermark).
- **Terjemahan:** Auto-Glossary 1x + mode `episode` sekuensial (`TRANSLATE_EPISODE_CHUNK=80`, `LLAMA_CHUNK=60`), rantai free-first Llama → Gemini Flash-Lite → TipRouter Step, dengan error handling non-blocking (`*_review.json`).
- **Render:** default `BLUR_MODE="none"` (`SUB_POS_MODE="below_zh"`), encoding `hevc_nvenc`/`h264_nvenc` (fallback `libx264`).
