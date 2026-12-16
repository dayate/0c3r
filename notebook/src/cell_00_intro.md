# Suba Hardsub Mandarin -> Indonesia V3.5 (Colab GPU)

Pipeline otomatisasi V3.5 untuk mengekstrak *hardsub* bahasa Mandarin dari *short drama* vertikal, menerjemahkannya secara kontekstual per episode ke bahasa Indonesia, serta merender ulang video hardsub via NVENC GPU:

1. **Auto-Kalibrasi Konteks & ROI** — ekstrak `drama_context.yaml` dari metadata lokal (`.json`/`.txt`) dan/atau *screenshot* detail drama (termasuk cek kelengkapan jumlah episode), serta deteksi pita dialog utama (`auto_probe_roi` dengan padding rapat `pad_top <= 0.04` + `roi_preview.jpg`) dari sampel episode 1–2.
2. **Fast Pure OCR V3.5** — crop langsung di FFmpeg dengan reader thread (`OCR_HWACCEL=True`, `UPSCALE=1`, `FPS=2.5`, `TEXT_GATE=False`), `Det.limit_type="max"` & `Det.limit_side_len=960`, *frame deduplication* sekuensial (`1.8`) + diagnostik `det`/`rec` & inspeksi provider ONNX, RapidOCR ONNX GPU, *fuzzy tracking* (`>= 0.85`) + *majority voting*, serta filter *noise* V3.4–V3.5 (horizontal gap split, strip plat/serial/badge, keypad/phone UI, outro tinggi berlebih, Latin/flash/1-karakter). Otomatis paralel di Kaggle 2x T4 (`OCR_WORKERS=2`) dan *auto-fallback* ke ROI lebar untuk episode anomali.
3. **Auto-Glossary & Translate Kontekstual per Episode** — Auto-Glossary 1x dari episode awal (filter anti-Pinyin & kata umum + proteksi nama existing), lalu kirim seluruh baris 1 episode secara berurutan (`TRANSLATE_WORKERS=2`, `TRANSLATE_TIMEOUT=60`) ke rantai default `TRANSLATE_PROVIDER="auto"` (**Gemini** `3.6-flash → flash-lite-latest → 3.1-flash-lite` dengan dukungan multi-key `GEMINI_API_KEY` / `GEMINI_API_KEY_2..10` / `GEMINI_API_KEYS` + fast-skip 429 harian → **Cloudflare** `mistral-small-3.1-24b-instruct → llama-3.3-70b-instruct-fp8-fast`, `LLAMA_CHUNK=25`; TipRouter `step-3.7-flash` opt-in via `TIPROUTER_ENABLED=True`), dengan `TRANSLATE_EPISODE_CHUNK=80`, carry-over konteks `4` baris, guard pergeseran baris (`detect_batch_alignment_shift`), pembersihan `*_review.json` lama, serta *non-blocking error handling* (`FAILED_EPISODES`).
4. **Render, Retry & Merge** — balanced 2-line `.ass` (`below_zh` atau `static` blur) via NVENC paralel (`RENDER_WORKERS=2` Colab / `3` Kaggle, `NVENC_PRESET="p3"`, `NVENC_HWACCEL=True`, `NVENC_MAXRATE_FACTOR=1.35`), cell opsional **Retry Episode Gagal (`cell_07b_retry_failed.py`)**, merge seluruh SRT + *chapter timestamps*, dan merge video maraton dengan normalisasi *outlier-only* sebelum `concat -c copy -movflags +faststart`.

Catatan blur (default `BLUR_MODE="none"`):

- `BLUR_MODE="none"` = tanpa blur — subtitle ID dibakar tepat di bawah hardsub Mandarin (`SUB_POS_MODE="below_zh"`), paling cepat.
- `BLUR_MODE="static"` / `"dynamic"` = menutup area hardsub Mandarin jika dibutuhkan.

**Alur jalankan notebook V3.5 (21 cell):**

1. **Setup Runtime** *(1x per sesi)* — mount Google Drive + sinkronkan repo GitHub Suba (`notebook/src`) + install dependensi & font (`onnxruntime-gpu`, `rapidocr`, `tqdm`, `pyyaml`, `Pillow`, `numpy`).
2. **Konfigurasi Drama** — jalankan cell untuk auto-sync folder `WAITING` / `ON-PROGRESS` / `DONE`, lalu pilih series lewat dropdown interaktif (filter status + tombol *Sync & Refresh*, mulai dari `-- Pilih Series --` bila `DRAMA_NAME` kosong) atau isi `DRAMA_NAME` secara manual.
3. **Kalibrasi Konteks & ROI** — ekstrak `drama_context.yaml`, kalibrasi ROI otomatis, lalu cek atau geser/ketik posisi ROI (`x0, y0, x1, y1`) serta ganti episode/frame preview langsung di widget interaktif sebelum OCR.
3B. **Batch Mode Auto-Run (Opsional)** — pilih banyak atau seluruh series aktif sekaligus (`series_first` atau `stage_first`), auto-kalibrasi non-blocking (menghormati `roi_locked`), auto-retry 1x sebelum merge, *continue-on-error* per series, serta isolasi & pembersihan cache video lokal per series.
4. **Extract & OCR Cepat V3 (+ Whisper/FunASR Opsional)** — `log-colab.txt` → Preflight → Extract → OCR Cepat V3.5 (+ Whisper/FunASR jika diaktifkan).
5. **Translate per Episode** — Auto-Glossary → Translate kontekstual (*Gemini → Cloudflare/Llama*, dengan TipRouter opt-in), terpisah agar mudah di-retry atau di-debug tanpa mengulang OCR.
6. **Render Hardsub Video** — burn subtitle Indonesia secara paralel via NVENC GPU.
7. **Retry Episode Gagal / Belum Lengkap (Opsional)** — deteksi dan ulangi hanya episode yang OCR/translate/render-nya gagal atau belum lengkap.
8. **Merge SRT** — gabungkan semua `*_id.srt` + chapter timestamps.
9. **Merge Video (Opsional)** — gabungkan semua episode hardsub menjadi 1 file utuh.
