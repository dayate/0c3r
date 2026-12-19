# Product Requirements Document (PRD) — Suba Hardsub Pipeline V3.5

## 1. Ringkasan Produk
**Suba Hardsub V3.5** adalah *pipeline* otomatisasi berbasis notebook (Google Colab & Kaggle) untuk mengekstrak *hardsub* bahasa Mandarin dari *short drama* vertikal (9:16), menerjemahkannya secara kontekstual per episode ke bahasa Indonesia, serta merender ulang video *hardsub* Indonesia (baik per episode maupun maraton utuh).

Seri V3 dirancang khusus untuk mengatasi dua kendala utama di V2: **kecepatan eksekusi *batch* yang lambat** dan **inkonsistensi akurasi OCR/terjemahan** pada skala 70–200 episode (durasi 1–3 menit per episode), lalu disempurnakan hingga V3.5 melalui kalibrasi metadata lokal, filter noise lanjutan, guard pergeseran terjemahan, render NVENC paralel, cell retry khusus episode gagal, dan normalisasi merge maraton *outlier-only*.

---

## 2. Latar Belakang & Masalah di V2
Berdasarkan evaluasi notebook `colab-suba-hardsub-v2`:
1. **Bottleneck Kecepatan:** Penggunaan `UPSCALE=3` (Lanczos di CPU), *pipe* frame resolusi penuh dari FFmpeg, serta eksekusi paralel Whisper `large-v3-turbo` (`beam=5`) + `rescan_misses` (yang memicu banyak *spawn* FFmpeg tambahan) membuat waktu proses batch panjang jauh di bawah target.
2. **Celah Akurasi OCR:** Sampling `FPS=1.0` terlalu jarang untuk ritme dialog cepat *short drama*, *tracking* berbasis *exact match* menyebabkan segmen mudah pecah, dan `TEXT_GATE` berbasis piksel putih murni berisiko melewatkan *hardsub* berwarna (kuning/emas/redup).
3. **Celah Konteks Terjemahan:** *Line-level cache* memotong alur dialog episode menjadi baris-baris terpisah sehingga LLM kehilangan konteks emosi dan register panggilan (*aku/kamu* vs *saya/Tuan*).
4. **Kegagalan Batch Total:** Kegagalan API pada 1 episode langsung menghentikan seluruh proses *batch* (`RuntimeError`).

---

## 3. Tujuan & Target Metrik (Target Desain V3.5)
*Catatan: angka waktu/kecepatan di bawah adalah target desain V3 berdasarkan arsitektur pure OCR dan belum seluruhnya dibenchmark ulang pada batch 150 episode di V3.5.*
* **Target Kecepatan:** Memproses *batch* 150 episode (~5 jam total video) untuk tahap OCR dalam **10–18 menit** di Kaggle 2x T4 (atau ~20–30 menit di Colab 1x T4), serta mempercepat tahap render via `RENDER_WORKERS` paralel & `NVENC_HWACCEL`.
* **Akurasi Teks & Timing:** Presisi *timing* di kisaran **±0,15–0,2 detik** dari sampling `2.5 fps` tanpa bergantung pada *alignment* audio Whisper, serta menurunkan tingkat kelolosan *hardsub* berwarna, dialog cepat (0,6–0,9 detik), dan teks noise UI/plat/outro.
* **Kualitas Terjemahan:** Konsistensi nama tokoh, gender, istilah khusus, dan gaya bahasa (*register*) terjaga lintas episode; **0% karakter Mandarin tersisa** di hasil akhir `*_id.srt` serta bebas pergeseran baris antar-segmen.
* **Ketahanan (Resilience):** *Auto-resume* per episode dengan fingerprint tervalidasi (`det_limit`, `v31_opt`, `native_crop_v3`), *non-blocking error handling* agar *batch* tetap berjalan, serta pemulihan cepat lewat cell **Retry Episode Gagal**.

---

## 4. Ruang Lingkup Fitur (Scope V3.5)

### In-Scope (Aktif di V3.5)
1. **Auto-Kalibrasi Konteks & ROI:** Ekstraksi `drama_context.yaml` dari metadata lokal `.json`/`.txt` dan/atau *screenshot* detail drama (`locked: True` & cek kelengkapan episode didukung), serta deteksi otomatis pita dialog utama dari sampel episode 1–2 (`auto_probe_roi`, `pad_top = min(0.055, 1.15 * med_h)`), dilengkapi `roi_preview.jpg`, `roi_locked`, dan *auto-fallback* ke `WIDE_ROI` jika segmen episode terlalu sedikit.
2. **OCR Murni Berkecepatan Tinggi (V3.5):** *Crop* native langsung di FFmpeg dengan reader thread (`OCR_HWACCEL=True`), sampling `2.5 fps`, tanpa *upscale* CPU (`UPSCALE=1`), tanpa `TEXT_GATE` putih-only (`TEXT_GATE=False`), batas ukuran deteksi `Det.limit_type="max"` & `Det.limit_side_len=960`, *frame deduplication* sekuensial (`1.8`), *fuzzy matching* (`>= 0.85`) + *majority voting*, serta diagnostik `det_s`/`rec_s` & inspeksi provider ONNX rekursif.
3. **Pemfilteran Noise OCR Lanjutan (V3.4–V3.5):** Pemisahan *horizontal gap* di clustering, strip plat/serial/badge pada `clean_dialog_ocr_text`, filter *noise* Latin (`is_latin_ocr_noise`), *flash gibberish*, *keypad/phone UI* (`_is_phone_ui_noise`), *outro* tinggi berlebih, 1-karakter non-dialog, dedupe *overlap* horizontal CJK, dan penanganan *name card*.
4. **Manajemen Konteks & Auto-Glossary:** *Auto-Glossary* 1x dari sampel episode awal dengan aturan spasi Pinyin, pre-filter baris noise 1-frame, filter anti-Pinyin & kata non-nama, serta proteksi terhadap nama yang sudah ada di `drama_context.yaml`.
5. **Translate Kontekstual per Episode Utuh:** Mengirim seluruh baris 1 episode secara berurutan ke rantai LLM (`TRANSLATE_PROVIDER="auto"`: **Gemini** 5 model → **Cloudflare Sea-Lion/Llama** `LLAMA_CHUNK=25`; TipRouter opt-in via `TIPROUTER_ENABLED=True`), dengan `TRANSLATE_EPISODE_CHUNK=80`, `TRANSLATE_BISECT_MIN=10`, carry-over 4 baris konteks, guard pergeseran baris (`detect_batch_alignment_shift`), pembersihan `*_review.json` lama, dan *error handling* non-blokir (`FAILED_EPISODES`).
6. **Render Paralel, Retry & Merge:** Balanced 2-line `.ass` (`below_zh` default dengan `BLUR_MODE="none"`, atau `static`/`dynamic` blur) via NVENC GPU paralel (`RENDER_WORKERS=2` Colab/PC, `3` Kaggle, `NVENC_PRESET="p5"`, `CQ 31`, `NVENC_HWACCEL=True`), cell opsional **Retry Episode Gagal (`cell_07b_retry_failed.py`)**, penamaan hasil otomatis sesuai judul (`001 - <Judul>.mp4`, `<Judul> - Full ID.srt`, `<Judul> - Full ID Hardsub.mp4`), *merge* seluruh SRT + *chapter timestamps* + QA density, dan *merge* video maraton dengan normalisasi *outlier-only* + auto-skip resume.
7. **Batch Mode, Auto-Rename & Multi-Platform:** Notebook *thin launcher* **21 cell** untuk **Colab (1x T4)** dan **Kaggle (2x T4 paralel)** lengkap dengan **Cell 3B Batch Mode Auto-Run** (`series_first` / `stage_first`, isolasi cache lokal per series, lazy log, auto-rename folder `input`/`output` via `AUTO_RENAME_SERIES=True`), jalur terminal **Colab CLI (`colab_batch.py`)** (Windows & Ubuntu/Linux) otomatis GPU T4 + sync **Google Drive API v3**, serta cermin lokal (`local_pipeline.py` & `gradio_app.py`).

### Optional / Opt-In
* **Saklar `MULTI_SUBTITLE`:** Mode opsional untuk menangkap teks sekunder (berita TV / narasi di luar pita dialog) jika dibutuhkan.
* **Layer Pelengkap & Verifikasi ASR (`ENABLE_FUNASR_VERIFY=True` di Colab/Kaggle/CLI):** Jalur default untuk menangkap dialog Mandarin tanpa hardsub (`funasr-gap`) dan mengoreksi OCR berconfidence rendah (`< 0.75`) via FunASR `paraformer-zh` + `fsmn-vad` + `ct-punc` (dapat dimatikan dengan `ENABLE_FUNASR_VERIFY=False` / `--no-asr`; `WHISPER_ENABLED` tetap opt-in).
* **TipRouter (`TIPROUTER_ENABLED`):** Cadangan LLM berbayar/eksternal (`step-3.7-flash`), nonaktif secara default.

### Out-of-Scope
* *Live streaming* / *real-time overlay* OBS.
* Bahasa sumber selain Mandarin (`zh`) atau bahasa target selain Indonesia (`id`).
* *Training* atau *fine-tuning* model OCR/ASR kustom.

---

## 5. Alur Pengguna (User Flow)
1. **Siapkan Source:** Unggah folder series berisi video episode (penamaan urut) + metadata `.json`/`.txt` dan/atau 1–2 *screenshot* info drama ke `input/` (atau dataset Kaggle).
2. **Setup, Sync & Pilih Series (atau Batch Mode):** Jalankan cell Setup → Konfigurasi Drama (otomatis menyinkronkan folder ke `WAITING` / `ON-PROGRESS` / `DONE`, lalu pilih 1 series atau lanjut ke **Cell 3B — Batch Mode Auto-Run**; alternatif tanpa browser: jalankan `python colab_batch.py run`). Saat konteks terbaca dari `series.json`/metadata, folder random otomatis di-rename sesuai judul drama (`AUTO_RENAME_SERIES=True`).
3. **Extract & OCR + Translate:** Jalankan cell **Extract & OCR Cepat V3** lalu cell **Translate per Episode** (series otomatis dipromosikan dari `WAITING` ke `ON-PROGRESS`). Episode gagal API dicatat di `FAILED_EPISODES` + `*_review.json` tanpa menghentikan batch.
4. **Render, Retry & Finishing:** Jalankan cell **Render Hardsub** → *(jika ada episode gagal/kurang)* jalankan cell **Retry Episode Gagal** → **Merge SRT** → **Merge Video Maraton** (opsional; jika 100% selesai termasuk merge video, series otomatis dipindah ke bucket `DONE`).
