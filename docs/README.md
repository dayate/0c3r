# Dokumentasi Suba V3.5

Dokumentasi aktif untuk pipeline **Suba Hardsub V3.5** (pure OCR, auto-ROI, translate kontekstual per episode, parallel NVENC render, dan retry gagal-saja). Lihat [../README.md](../README.md) untuk ringkasan cepat.

## Daftar Dokumen

| Dokumen | Tujuan |
|---|---|
| [GLOSSARY.md](../GLOSSARY.md) | Daftar istilah resmi domain Suba (`Series`, `Stage`, `Batch Queue`, `Batch Order`, `ROI Lock`, dll.) |
| [PRD.md](PRD.md) | Ringkasan produk, masalah V2 yang diselesaikan, scope, dan target metrik V3.5 |
| [TECHNICAL-SPEC.md](TECHNICAL-SPEC.md) | Arsitektur sistem, struktur modul, spesifikasi komponen V3.5, dan konfigurasi default |
| [GUIDE-KAGGLE.md](GUIDE-KAGGLE.md) | Panduan lengkap menjalankan `kaggle-suba-hardsub-v3.ipynb` secara privat di Kaggle 2x T4 |
| [GUIDE-COLAB-CLI.md](GUIDE-COLAB-CLI.md) | Panduan menjalankan Batch Mode otomatis di GPU T4 via `colab-cli` (`colab_batch.py`) tanpa browser |
| [GUIDE-LOCAL.md](GUIDE-LOCAL.md) | Panduan menjalankan dan menguji pipeline secara lokal (`local_pipeline.py` / `gradio_app.py`) |
| [adr/](adr/) | Catatan keputusan arsitektur (ADR-001 s.d. ADR-007) |

## Keputusan Arsitektur Aktif (V3.5)

- **Notebook utama (21 cell):** `notebook/colab-suba-hardsub-v3.ipynb` (1x T4) dan `notebook/kaggle-suba-hardsub-v3.ipynb` (2x T4 paralel), dibangun deterministik dari `notebook/src/` oleh `notebook/build_colab_nb.py` dengan cell inti terpisah (Kalibrasi, **Cell 3B Batch Mode Opsional**, Extract+OCR/Whisper, Translate, Render, Retry Opsional, Merge).
- **Batch Mode & Isolasi Multi-Series (`shared/batch_runner.py`, `cell_03b_batch.py`, `shared/media.py`):** antrean banyak *Series* (`series_first` default atau `stage_first`), auto-kalibrasi non-blocking yang menghormati `roi_locked`, auto-retry 1x sebelum merge, *continue-on-error* per *Series*, isolasi cache video lokal ke `LOCAL_DIR/episodes/<series_slug>/` + pembersihan otomatis pasca-render, serta *lazy debug log* untuk mencegah blok `(rotate/empty)` di `log-colab.txt`.
- **Colab CLI Batch Mode (`colab_batch.py`, `notebook/src/colab_cli_runner.py`, `shared/gdrive_api.py`):** eksekusi Batch Mode *headless* di GPU T4 (Windows & Ubuntu/Linux) dengan *smart reuse* + auto-stop, Drive backend pure Python **Google Drive API v3** (OAuth2 diekstrak lokal dari `rclone.conf`, bebas `rclone` di VM & bebas popup, plus fallback `colab drivemount`), serta *secret injection* aman dari `.env.colab`.
- **Lifecycle & Pemilih Series (`shared/series_sync.py`):** deteksi otomatis folder series di `input/` (1–2 level di Kaggle), klasifikasi status `WAITING` / `ON-PROGRESS` / `DONE`, dropdown interaktif + filter status + tombol *Sync & Refresh* di Cell 2, serta sinkronisasi bucket folder (`input/{WAITING,ON-PROGRESS,DONE}` & `output/{ON-PROGRESS,DONE}`; khusus `/kaggle/input` yang *read-only*, sync berjalan pada sisi output).
- **Bahasa:** sumber hardsub Mandarin (`zh`), target subtitle Indonesia (`id`).
- **Konteks & Metadata:** `drama_context.yaml` mendukung parsing metadata lokal `.json`/`.txt` + screenshot detail drama, cek kelengkapan episode, dan filter anti-Pinyin di Auto-Glossary.
- **OCR V3.5:** native FFmpeg crop dengan reader thread, `OCR_HWACCEL=True` (Colab/Kaggle/PC), `FPS=2.5`, `UPSCALE=1`, `TEXT_GATE=False`, `Det.limit_type="max"`, `Det.limit_side_len=960`, *frame dedupe* sekuensial (`1.8`), *fuzzy tracking* (`>= 0.85`) + *majority voting*, filter noise V3.4–V3.5, `auto_probe_roi` dengan padding rapat, dan *auto-fallback* `WIDE_ROI`.
- **ASR Pelengkap (`funasr_verify.py`, `cell_05_whisper.py`, `cell_06_translate.py`):** `ENABLE_FUNASR_VERIFY=True` default di Colab/Kaggle/CLI (opt-out via `--no-asr`), menjalankan `paraformer-zh-v5` (`hub="hf"`) + *explicit* `fsmn-vad` speech slicing + `ct-punc` + **`funasr/fa-zh` forced alignment** (timestamp karakter 10ms, split jeda `>= 0.45s`) untuk mengisi celah dialog tanpa hardsub dan mengoreksi OCR `< 0.75`, lengkap dengan filter 1-char/weak-pair/phrase-repeat hallucination, *hotword* `drama_context.yaml`, serta tag `[ASR]` di translate (koreksi homofon kontekstual & `[DROP]` lirik BGM, *graceful fallback* jika gagal memuat model; `WHISPER_ENABLED=False` default).
- **Terjemahan:** Auto-Glossary 1x + mode `episode` sekuensial (`TRANSLATE_EPISODE_CHUNK=80`, `TRANSLATE_BISECT_MIN=10`, `LLAMA_CHUNK=25`), rantai default `TRANSLATE_PROVIDER="auto"` (Gemini 5 model → Cloudflare Sea-Lion/Llama; TipRouter opt-in via `TIPROUTER_ENABLED=True`), guard pergeseran baris (`detect_batch_alignment_shift`), pembersihan otomatis `*_review.json` lama, dan error handling non-blocking (`FAILED_EPISODES`).
- **Auto-Rename & Penamaan File Otomatis (`AUTO_RENAME_SERIES=True`, `srt_utils.py`):** folder `input/` & `output/` yang masih bernama random otomatis di-rename sesuai `title_id` (fallback `title_zh`) setelah konteks terbaca, sementara file render (`001 - <Judul>.mp4`) dan merge (`<Judul> - Full ID.srt`, `<Judul> - Full ID Hardsub.mp4`) otomatis memakai judul series (kompatibel mundur dengan file lama).
- **Render, Retry & Merge:** default `BLUR_MODE="none"` (`SUB_POS_MODE="below_zh"`), balanced 2-line wrap, encoding NVENC paralel (`RENDER_WORKERS=2` Colab/PC, `3` Kaggle, `NVENC_PRESET="p5"`, `CQ 31`, `-spatial-aq 1 -bf 3 -b_ref_mode middle`, `maxrate 2.0x / min 1.2M`, `NVENC_HWACCEL=True`), cell opsional `cell_07b_retry_failed.py`, serta normalisasi *outlier-only* sebelum merge maraton.
