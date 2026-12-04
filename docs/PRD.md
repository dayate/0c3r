# Product Requirements Document (PRD) — Suba Hardsub Pipeline V3.3

## 1. Ringkasan Produk
**Suba Hardsub V3.3** adalah *pipeline* otomatisasi berbasis notebook (Google Colab & Kaggle) untuk mengekstrak *hardsub* bahasa Mandarin dari *short drama* vertikal (9:16), menerjemahkannya secara kontekstual ke bahasa Indonesia, serta merender ulang video *hardsub* Indonesia (baik per episode maupun maraton utuh).

Seri V3 dirancang khusus untuk mengatasi dua kendala utama di V2: **kecepatan eksekusi *batch* yang lambat** dan **inkonsistensi akurasi OCR/terjemahan** pada skala 70–200 episode (durasi 1–3 menit per episode), lalu disempurnakan hingga V3.3 melalui pengetatan ROI, filter noise yang lebih presisi, dan kestabilan deteksi RapidOCR.

---

## 2. Latar Belakang & Masalah di V2
Berdasarkan evaluasi notebook `colab-suba-hardsub-v2`:
1. **Bottleneck Kecepatan:** Penggunaan `UPSCALE=3` (Lanczos di CPU), *pipe* frame resolusi penuh dari FFmpeg, serta eksekusi paralel Whisper `large-v3-turbo` (`beam=5`) + `rescan_misses` (yang memicu banyak *spawn* FFmpeg tambahan) membuat waktu proses batch panjang jauh di bawah target.
2. **Celah Akurasi OCR:** Sampling `FPS=1.0` terlalu jarang untuk ritme dialog cepat *short drama*, *tracking* berbasis *exact match* menyebabkan segmen mudah pecah, dan `TEXT_GATE` berbasis piksel putih murni berisiko melewatkan *hardsub* berwarna (kuning/emas/redup).
3. **Celah Konteks Terjemahan:** *Line-level cache* memotong alur dialog episode menjadi baris-baris terpisah sehingga LLM kehilangan konteks emosi dan register panggilan (*aku/kamu* vs *saya/Tuan*).
4. **Kegagalan Batch Total:** Kegagalan API pada 1 episode langsung menghentikan seluruh proses *batch* (`RuntimeError`).

---

## 3. Tujuan & Target Metrik (Target Desain V3.3)
*Catatan: angka waktu/kecepatan di bawah adalah target desain V3 berdasarkan arsitektur pure OCR dan belum seluruhnya dibenchmark ulang pada batch 150 episode di V3.3.*
* **Target Kecepatan:** Memproses *batch* 150 episode (~5 jam total video) untuk tahap OCR dalam **10–18 menit** di Kaggle 2x T4 (atau ~20–30 menit di Colab 1x T4).
* **Akurasi Teks & Timing:** Presisi *timing* di kisaran **±0,15–0,2 detik** dari sampling `2.5 fps` tanpa bergantung pada *alignment* audio Whisper, serta menurunkan tingkat kelolosan *hardsub* berwarna dan dialog cepat (0,6–0,9 detik).
* **Kualitas Terjemahan:** Konsistensi nama tokoh, istilah khusus, dan gaya bahasa (*register*) terjaga lintas episode; **0% karakter Mandarin tersisa** di hasil akhir `*_id.srt`.
* **Ketahanan (Resilience):** *Auto-resume* per episode dengan fingerprint tervalidasi (`det_limit`, `v31_opt`, `native_crop_v3`) dan *non-blocking error handling* agar *batch* tetap berjalan meski ada gangguan API sementara atau sesi terputus.

---

## 4. Ruang Lingkup Fitur (Scope V3.3)

### In-Scope (Aktif di V3.3)
1. **Auto-Kalibrasi Konteks & ROI:** Deteksi otomatis pita dialog utama dari sampel episode 1–2 (`auto_probe_roi`) dengan padding atas rapat (`pad_top = min(0.04, 0.75 * med_h)`), disimpan di `drama_context.yaml`, dilengkapi `roi_preview.jpg`, dukungan `roi_locked`, dan *auto-fallback* ke `WIDE_ROI` jika segmen episode terlalu sedikit.
2. **OCR Murni Berkecepatan Tinggi (V3.3):** *Crop* native langsung di FFmpeg, sampling `2.5 fps`, tanpa *upscale* CPU (`UPSCALE=1`), tanpa `TEXT_GATE` putih-only (`TEXT_GATE=False`), batas ukuran deteksi `Det.limit_type="max"` & `Det.limit_side_len=960`, *frame deduplication* sekuensial (`1.8`), *fuzzy matching* (`>= 0.85`) + *majority voting*, serta diagnostik `det_s`/`rec_s` & inspeksi provider ONNX.
3. **Pemfilteran Noise OCR:** Filter *noise* Latin (`is_latin_ocr_noise`), *flash gibberish* (`is_flash_gibberish`), 1-karakter non-dialog (`is_unverified_single_char_noise`), dedupe *overlap* horizontal CJK, dan penanganan *name card*.
4. **Manajemen Konteks Drama:** Ekstraksi `drama_context.yaml` dari *screenshot* detail drama (`locked: True` didukung) + *Auto-Glossary* 1x dari sampel episode awal dengan aturan spasi Pinyin dan pre-filter baris noise 1-frame.
5. **Translate Kontekstual per Episode Utuh:** Mengirim seluruh baris 1 episode secara berurutan ke rantai LLM (*Cloudflare Llama `LLAMA_CHUNK=60` → Gemini Flash-Lite → TipRouter Step*), dengan `TRANSLATE_EPISODE_CHUNK=80`, carry-over 4 baris konteks antar-chunk, *checkpoint* per episode, dan *error handling* non-blokir (`*_review.json`).
6. **Render & Merge:** Burn subtitle `.ass` (`below_zh` default dengan `BLUR_MODE="none"`, atau `static`/`dynamic` blur) via NVENC GPU, *merge* seluruh SRT + *chapter timestamps*, dan *merge* video maraton via `concat -c copy`.
7. **Dukungan Multi-Platform:** Notebook siap pakai 15 cell untuk **Colab (1x T4)** dan **Kaggle (2x T4 paralel)**, serta cermin lokal (`local_pipeline.py` & `gradio_app.py`) untuk pengujian.

### Optional / Opt-In
* **Saklar `MULTI_SUBTITLE`:** Mode opsional untuk menangkap teks sekunder (berita TV / narasi di luar pita dialog) jika dibutuhkan.
* **Layer Verifikasi ASR (`ENABLE_FUNASR_VERIFY` / `WHISPER_ENABLED`):** Jalur opsional (mati secara default) — FunASR `paraformer-zh` untuk verifikasi segmen berconfidence rendah atau celah dialog, maupun `faster-whisper` jika diaktifkan manual.

### Out-of-Scope
* *Live streaming* / *real-time overlay* OBS.
* Bahasa sumber selain Mandarin (`zh`) atau bahasa target selain Indonesia (`id`).
* *Training* atau *fine-tuning* model OCR/ASR kustom.

---

## 5. Alur Pengguna (User Flow)
1. **Siapkan Source:** Unggah video episode (penamaan urut) + 1–2 *screenshot* info drama ke folder drama (`DRAMA_NAME`).
2. **Setup & Kalibrasi:** Jalankan cell Setup → Konfigurasi → Kalibrasi Konteks & ROI → cek visual `roi_preview.jpg` serta daftar nama tokoh/Pinyin di `drama_context.yaml`.
3. **Eksekusi Batch Otomatis:** Jalankan cell Pipeline Auto (Log → Preflight → Extract → OCR Cepat V3.3 → Auto-Glossary → Translate per Episode). Episode gagal API dicatat di `FAILED_EPISODES` + `*_review.json` tanpa menghentikan batch.
4. **Render & Finishing:** Jalankan cell Render Hardsub (NVENC) → Merge SRT → Merge Video Maraton (opsional).
