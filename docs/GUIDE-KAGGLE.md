# Panduan Menjalankan Suba V3.3 di Kaggle — Semua Private

Panduan menjalankan notebook `kaggle-suba-hardsub-v3.ipynb` di GPU gratis Kaggle (`T4 x2`), dengan dataset, notebook, dan output semuanya privat.

**Yang dibutuhkan:**
- Akun Kaggle (terverifikasi nomor HP agar GPU & Internet bisa dinyalakan)
- File `notebook/kaggle-suba-hardsub-v3.ipynb` (15 cell, profil `kaggle`, `OCR_WORKERS=2`)
- Dataset berisi episode `.mp4` (dan opsional screenshot detail drama `.jpg`/`.png`)
- Minimal satu API key provider translate di Kaggle **Secrets**:
  - `CF_ACCOUNT_ID` + `CF_API_TOKEN` (Cloudflare Workers AI — Llama gratis), atau
  - `GEMINI_API_KEY` (Google AI Studio — Gemini Flash-Lite + konteks drama gambar), atau
  - `TIPROUTER_API_KEY` (TipRouter — `step-3.7-flash`)

## 0. Sekali saja: verifikasi nomor HP
Kaggle → foto profil → **Settings** → **Phone Verification**. Tanpa ini, GPU dan Internet tidak bisa dinyalakan.

## 1. Buat dataset privat berisi episode
1. Buka `kaggle.com` → **Datasets** → **New Dataset**.
2. Title: `Duanju Episodes` → slug otomatis `duanju-episodes` (notebook mencari di `/kaggle/input/duanju-episodes`).
3. Upload episode `.mp4` (dan screenshot info drama jika ada).
4. Pastikan Sharing = **Private**, lalu klik **Create**.

## 2. Upload notebook V3
1. Buka `kaggle.com/code` → **New Notebook**.
2. **File → Import Notebook** → pilih `notebook/kaggle-suba-hardsub-v3.ipynb`.
3. Biarkan privat (jangan klik **Publish** / **Share**).

## 3. Atur setting notebook (panel kanan)
- **Accelerator:** `GPU T4 x2` (V3.3 otomatis membagi episode round-robin ke 2 GPU lewat `OCR_WORKERS=2`)
- **Internet:** `On` (dibutuhkan untuk download model RapidOCR dan memanggil API translate/LLM)
- **Persistence:** `Files only` (agar checkpoint di `/kaggle/working/suba_hardsub` aman saat restart sesi)
- **Add Data → Your Datasets:** pilih `duanju-episodes` sebelum menjalankan cell
- **Add-ons → Secrets:** pasang API key (`CF_ACCOUNT_ID`, `CF_API_TOKEN`, `GEMINI_API_KEY`, dan/atau `TIPROUTER_API_KEY`)

## 4. Sesuaikan config (Cell Konfigurasi Drama)
- `PROFILE` sudah `"kaggle"`.
- Untuk uji coba cepat, set `MAX_EPISODES = 1` (atau `200` untuk full batch).
- Pastikan `EPISODES_DIR` sesuai slug dataset, misalnya `/kaggle/input/duanju-episodes` (atau set `DRAMA_NAME` bila memakai subfolder).

## 5. Jalankan berurutan (15 cell)
1. **Setup Runtime Kaggle** — install `rapidocr`, `onnxruntime-gpu`, `nvidia-cudnn`, font, dan verifikasi `CUDAExecutionProvider` (tanpa Whisper agar setup cepat).
2. **Konfigurasi Drama** — terapkan profil `kaggle` dan aturan global.
3. **Kalibrasi Konteks & ROI** — ekstrak `drama_context.yaml`, jalankan `auto_probe_roi` pada sampel episode 1–2, dan tampilkan `roi_preview.jpg`.
4. **Run Pipeline Auto** — `log-colab.txt` → Preflight → Extract → OCR Cepat V3.3 (2x T4 paralel, `2.5 fps`, `Det.limit=max:960`) → Auto-Glossary → Translate per Episode.
5. **Render Hardsub Video** — burn `.ass` (`below_zh`, default `BLUR_MODE="none"`) via NVENC GPU.
6. **Merge SRT** — gabungkan semua `*_id.srt` + chapter timestamps.
7. **Merge Video (Opsional)** — gabungkan semua hardsub episode menjadi 1 MP4 utuh.

*Batasan Kaggle gratis:* sesi maks 12 jam, kuota GPU ~30 jam/minggu, disk `/kaggle/working` maks ~20 GB — unduh output sebelum sesi berakhir.

## 6. Unduh hasil & bersihkan
- Output tersimpan di `/kaggle/working/suba_hardsub/` (`per_episode/*_id.srt`, `episodes_hardsub_id/*.mp4`, `merged/`).
- Unduh lewat tab **Output** di Kaggle atau CLI: `kaggle kernels output <username>/<notebook-slug> -p ./hasil/`.
- Jika ada episode gagal API, cek daftar `FAILED_EPISODES` dan file `per_episode/*_review.json` lalu jalankan ulang setelah key/kuota beres.
