# Suba Hardsub Mandarin -> Indonesia (Colab GPU)

Versi notebook dari pipeline lokal (`local_pipeline.py`). Pipeline dipisah
beberapa tahap yang bisa dijalankan ulang sendiri-sendiri:

1. **Extract + OCR** — episode di-copy ke disk lokal lalu frame diekstrak;
   RapidOCR (gratis) sampling `FPS=1.0` di ROI subtitle, checkpoint per chunk.
2. **Whisper (cell terpisah)** — faster-whisper `large-v3-turbo` beam 5 di
   Colab/Kaggle (profil `pc`/`vm`/`instabox` memakai `small` beam 1 karena CPU),
   bahasa Mandarin dikunci, merapikan timing OCR dari ±1 detik ke ~0,1–0,2 detik
   dan mengisi baris yang kelewat OCR.
3. **Translate** — rantai free-first: llama dulu, gagal → Gemini (3.5 → 3.1 → latest), gagal → step, gagal → daftar review. Cache per baris, jadi baris yang sudah diterjemah tidak diulang. **Tidak ada baris Mandarin yang dibiarkan di SRT Indonesia.**
4. **Blur + Burn** — band blur dihitung dari bbox teks, lalu blur + subtitle ID dibakar dalam satu pass ffmpeg.

Catatan blur (default `BLUR_MODE="none"` / V0 sejak 2026-11-28):

Default blur adalah `none`. Teks Mandarin asli tetap terlihat di bawah subtitle
Indonesia. Ubah `BLUR_MODE` kalau ingin menutupnya.

- `BLUR_MODE="none"` = tanpa blur — subtitle ID dibakar apa adanya, paling cepat.
- `ALWAYS_BLUR=True` (default) hanya berpengaruh kalau mode blur diaktifkan; selama
  `BLUR_MODE="none"` tidak ada blur yang dipasang. Kalau mode blur dipakai,
  `ALWAYS_BLUR=True` membuat band selalu blur sepanjang video sehingga subtitle
  Mandarin di celah yang tidak terdeteksi OCR tetap tertutup.
- `ALWAYS_BLUR=False` kembali ke perilaku time-gate (`enable='between(t,a,b)+...'`):
  blur hanya nyala saat ada segmen terdeteksi.
- `BLUR_MODE="dynamic"` = box per segmen (tinggi dikunci ke band), paling rapat tapi
  N× crop+blur+overlay — butuh GPU.

Subtitle burn pakai ASS dengan `PlayResX/Y` = ukuran video (bukan `force_style` di SRT,
yang di-scale libass terhadap 384x288 sehingga teks jadi raksasa).

**Isi dulu cell "3 — Konfigurasi Utama"** (path Drive + secret), lalu jalankan
cell 4 (Extract) → 5 (OCR) → 5b (Whisper) → 6 (Translate) → 7 (Blur + Burn) →
8 (Merge SRT) → 9 (Merge video, opsional).
