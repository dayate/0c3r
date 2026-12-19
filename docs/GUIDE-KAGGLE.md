# Panduan Menjalankan Suba V3.5 di Kaggle — Semua Private

Panduan menjalankan notebook `kaggle-suba-hardsub-v3.ipynb` di GPU gratis Kaggle (`T4 x2`), dengan dataset, notebook, dan output semuanya privat.

**Yang dibutuhkan:**
- Akun Kaggle (terverifikasi nomor HP agar GPU & Internet bisa dinyalakan)
- File `notebook/kaggle-suba-hardsub-v3.ipynb` (19 cell, profil `kaggle`, `OCR_WORKERS=2`, `RENDER_WORKERS=3`)
- Dataset berisi episode `.mp4` (dan opsional metadata `.json`/`.txt` serta screenshot detail drama `.jpg`/`.png`)
- Minimal satu API key provider translate di Kaggle **Secrets**:
  - `GEMINI_API_KEY` (Google AI Studio — provider utama default + konteks drama gambar), atau
  - `CF_ACCOUNT_ID` + `CF_API_TOKEN` (Cloudflare Workers AI — cadangan Mistral/Llama gratis), atau
  - `TIPROUTER_API_KEY` (TipRouter — `step-3.7-flash`, aktifkan `TIPROUTER_ENABLED=True` bila dipakai)

## 0. Sekali saja: verifikasi nomor HP
Kaggle → foto profil → **Settings** → **Phone Verification**. Tanpa ini, GPU dan Internet tidak bisa dinyalakan.

## 1. Buat dataset privat berisi episode
1. Buka `kaggle.com` → **Datasets** → **New Dataset**.
2. Title: `Duanju Episodes` → slug otomatis `duanju-episodes` (notebook mencari di `/kaggle/input/duanju-episodes`).
3. Upload episode `.mp4` (serta file metadata `.json`/`.txt` dan screenshot info drama jika ada).
4. Pastikan Sharing = **Private**, lalu klik **Create**.

## 2. Upload notebook V3.5
1. Buka `kaggle.com/code` → **New Notebook**.
2. **File → Import Notebook** → pilih `notebook/kaggle-suba-hardsub-v3.ipynb`.
3. Biarkan privat (jangan klik **Publish** / **Share**).

## 3. Atur setting notebook (panel kanan)
- **Accelerator:** `GPU T4 x2` (V3.5 otomatis membagi episode round-robin ke 2 GPU lewat `OCR_WORKERS=2`)
- **Internet:** `On` (dibutuhkan untuk download model RapidOCR dan memanggil API translate/LLM)
- **Persistence:** `Files only` (agar checkpoint di `/kaggle/working/suba_hardsub` aman saat restart sesi)
- **Add Data → Your Datasets:** pilih `duanju-episodes` sebelum menjalankan cell
- **Add-ons → Secrets:** pasang API key (`GEMINI_API_KEY`, `CF_ACCOUNT_ID`, `CF_API_TOKEN`, dan/atau `TIPROUTER_API_KEY`)

## 4. Sesuaikan config & pilih series (Cell Konfigurasi Drama)
- `PROFILE` sudah `"kaggle"`.
- Untuk uji coba cepat, set `MAX_EPISODES = 1` (atau `200` untuk full batch).
- Jalankan Cell 2: sistem otomatis mendeteksi series di `/kaggle/input/*` (1–2 level) beserta progresnya di `/kaggle/working/suba_hardsub/{ON-PROGRESS,DONE}`, lalu menampilkan dropdown pemilih series (dengan filter status & tombol *Sync & Refresh*). Pilih series dari dropdown sebelum lanjut ke Cell 3 (atau isi `DRAMA_NAME` / `EPISODES_DIR` manual). Karena `/kaggle/input` bersifat *read-only*, sinkronisasi bucket berjalan di sisi output saja.

## 5. Jalankan berurutan (19 cell)
1. **Setup Runtime Kaggle** — install `rapidocr`, `onnxruntime-gpu`, `nvidia-cudnn`, font, dan verifikasi `CUDAExecutionProvider` (tanpa Whisper agar setup cepat).
2. **Konfigurasi Drama** — terapkan profil `kaggle` dan aturan global.
3. **Kalibrasi Konteks & ROI** — ekstrak `drama_context.yaml` (dari metadata `.json`/`.txt` + screenshot), cek kelengkapan jumlah episode, jalankan `auto_probe_roi` pada sampel episode 1–2, lalu cek atau sesuaikan ROI & ganti episode/frame preview langsung di widget interaktif output cell (tanpa edit kode) agar kotak merah mencakup penuh subtitle.
4. **Extract & OCR Cepat V3 (+ Whisper/FunASR Opsional)** — `log-colab.txt` → Preflight → Extract → OCR Cepat V3.5 (2x T4 paralel, `OCR_HWACCEL=True`, `2.5 fps`, `Det.limit=max:960`).
5. **Translate per Episode** — Auto-Glossary (anti-Pinyin) → Translate per Episode (*Gemini → Cloudflare/Llama*, dengan shift-alignment guard).
6. **Render Hardsub Video** — burn `.ass` (`below_zh`, default `BLUR_MODE="none"`) secara paralel (`RENDER_WORKERS=3`) via NVENC GPU (`-preset p5`, `-cq 31`, `-hwaccel cuda`).
7. **Retry Episode Gagal / Belum Lengkap (Opsional)** — deteksi dan ulangi hanya episode yang OCR/translate/render-nya gagal atau masih punya `*_review.json`.
8. **Merge SRT** — gabungkan semua `*_id.srt` + chapter timestamps.
9. **Merge Video (Opsional)** — normalisasi *outlier-only* jika perlu, lalu gabungkan semua hardsub episode menjadi 1 MP4 utuh.

*Batasan Kaggle gratis:* sesi maks 12 jam, kuota GPU ~30 jam/minggu, disk `/kaggle/working` maks ~20 GB — unduh output sebelum sesi berakhir.

## 6. Unduh hasil & bersihkan
- Output tersimpan di `/kaggle/working/suba_hardsub/` (`per_episode/*_id.srt`, `episodes_hardsub_id/*.mp4`, `merged/`).
- Unduh lewat tab **Output** di Kaggle atau CLI: `kaggle kernels output <username>/<notebook-slug> -p ./hasil/`.
- Jika ada episode gagal API (`FAILED_EPISODES` atau `per_episode/*_review.json`), perbaiki key/kuota lalu jalankan cell **7 — Retry Episode Gagal** tanpa perlu mengulang seluruh batch.
