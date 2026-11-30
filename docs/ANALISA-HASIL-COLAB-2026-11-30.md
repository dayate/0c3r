# Analisa Hasil Implementasi & Testing Manual Colab T4 (2026-11-30)

**Sumber data:** [suba_hardsub/log-colab.txt](../suba_hardsub/log-colab.txt), `suba_hardsub/per_episode/*_review_*.json`, `suba_hardsub/merged/merged_all_id.srt`, `suba_hardsub/translation_cache.json`, dan inspeksi `ffprobe` pada input vs output.  
**Batch uji:** 10 episode (`Salinan 第000001集` s.d. `Salinan 第000010集`), total durasi **24 menit 38 detik** (1.478 detik video, `1080x1920`).  
**Baseline pembanding:** [BASELINE.md](BASELINE.md) (9 episode, 22,0 menit video, 2026-11-29).

---

## 1. Ringkasan Eksekutif

Implementasi perbaikan dari [Rencana-Implementasi-Perbaikan-Suba-0c3r.md](../Rencana-Implementasi-Perbaikan-Suba-0c3r.md) (Fase A–F) sudah berjalan utuh dari preflight hingga merge video maraton di Colab T4 tanpa kegagalan terjemahan maupun kebocoran karakter Mandarin:

- **Berhasil penuh:** Extract turun dari `274,5 dtk` menjadi **`1,3 dtk`**; Translate selesai **`62,6 dtk`** dengan **0 baris gagal** dan **0 Mandarin bocor** di 554 baris SRT Indonesia; log bersih tanpa spam RapidOCR/ANSI; seluruh laporan QA (`review_asr`, `review_fusi`, `review_nonzh`, kepadatan) berjalan otomatis.
- **Temuan kritis dari uji manual:** Kualitas visual output render E6 menurun/buram karena encoder `h264_nvenc` memakai batas `-b:v` 1-pass ABR (hanya mendapat **`272,2 kbps`** di Ep 1, atau `346,0 kbps` rata-rata di file gabungan, untuk resolusi `1080x1920`). Perbaikan ke mode kualitas konstan (`NVENC_CQ = 21` / `BITRATE_FACTOR = 0`) sudah dikerjakan pada commit `f622b2c` dan siap diuji ulang pada tahap Render.
- **Belum mencapai target performa:** `OCR+Whisper (wall)` masih **`1.310,7 dtk`** (target `~600–700 dtk`) dan total wall **`1.772,1 dtk`** (`1,20x realtime`, target `~1.000 dtk`).

---

## 2. Perbandingan Performa per Tahap (G1)

| Tahap | Baseline (9 ep, 22,0 mnt) | Sesudah (10 ep, 24,6 mnt) | Target | Penilaian |
|---|---:|---:|---:|---|
| **Extract** | 274,5 dtk | **1,3 dtk** | < 30 dtk | **Tercapai** (211x lebih cepat, tanpa tulis JPG) |
| **OCR** | 671,3 dtk | **885,2 dtk** | ~250 dtk | **Belum tercapai** (~1,03 dtk/frame berteks) |
| **OCR+Whisper (wall)** | 1.268 dtk (57,6 dtk/mnt) | **1.310,7 dtk** (53,2 dtk/mnt) | ~600–700 dtk | **Belum tercapai** (-7,6% per menit video) |
| **Translate** | 96,7 dtk | **62,6 dtk** | ~97 dtk | **Tercapai** (100% Gemini, 0 gagal) |
| **Render (`h264_nvenc`)** | 278,2 dtk (21,1 dtk/mnt) | **309,4 dtk** (20,9 dtk/mnt) | ~280 dtk | **Sesuai** |
| **TOTAL wall** | **~1.918 dtk** (1,45x realtime) | **1.772,1 dtk** (1,20x realtime) | ~1.000 dtk | **Belum tercapai** (-17% per menit video) |
| **Output / source** | 3,1x (lokal CPU) | **1,0x–1,6x** (77,0 / 60,7 MB = **1,27x**) | < 2,0x | **Ukuran tercapai, kualitas turun** (diperbaiki di `f622b2c`) |

### Rincian Metrik OCR & Gate (B2, E2, E3)

Dari 10 episode (`1.478` frame total @ 1,0 fps):
- **Frame lolos text gate (`berteks=`):** **856 frame** (`57,9%`), berarti **622 frame kosong (`42,1%`) berhasil dilewati** tanpa memanggil RapidOCR.
- **Dedupe frame identik (`dedupe=`):** **20 frame** dilewati karena ROI 64x16 identik.
- **Segmen OCR:** **511 segmen** awal sebelum fusi/normalisasi.
- **ONNX providers (B3):** `['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']` (CUDA aktif).

### Diagnosa Kenapa OCR+Whisper Masih `1.310,7 dtk`
1. **Kontensi 2 vCPU di Colab gratis:** Pada mode `PARALLEL_OCR_WHISPER = True`, `ffmpeg rawvideo` + PIL resize/upscale 3x + `RapidOCR` berjalan bersamaan dengan `Whisper large-v3-turbo` di mesin yang hanya punya 2 vCPU, mendorong waktu OCR menjadi `~1,03 dtk/frame berteks` (`885,2 dtk` untuk 856 frame).
2. **`rescan_misses` berurutan di dalam Whisper:** Terdapat total 78 segmen Whisper-only yang di-rescan (`ffmpeg -ss` + `load_crop` upscale 4 + `ocr_batch`), menambah waktu wall di dalam tahap Whisper.

---

## 3. Audit Kualitas Video (`ffprobe` Input vs Output)

| Parameter | Input (`input/第000001集.mp4`) | Output Run E6 (`Salinan 第000001集_id_hardsub.mp4`) | Output Gabungan (`merged_all_episodes_id_hardsub.mp4`) |
|---|---|---|---|
| **Codec video** | `hevc` (Main) | `h264` (Main, `h264_nvenc`) | `h264` |
| **Resolusi** | `1080x1920` | `1080x1920` | `1080x1920` |
| **Bitrate video** | **218,9 kbps** | **272,2 kbps** | **346,0 kbps** |
| **Codec & bitrate audio** | `aac` 64,0 kbps | `aac` 64,0 kbps | `aac` 64,1 kbps |
| **Ukuran** | 5,73 MB | 6,78 MB | 77,01 MB (total 10 ep vs 60,7 MB source) |

**Akar masalah penurunan kualitas:**
- Input asli memakai `hevc` (`219 kbps`) yang efisiensinya jauh lebih tinggi dibanding `h264`.
- Implementasi awal E6 memaksa `-b:v` dengan `BITRATE_FACTOR = 1.5` (floor 400 kbps) tanpa `-rc vbr` / `-cq`, sehingga NVENC 1-pass ABR hanya menghasilkan `272,2 kbps` H.264 di Ep 1 — terlalu rendah untuk video vertikal `1080x1920`, menyebabkan blok kompresi dan gambar buram.
- **Status perbaikan:** Diperbaiki pada commit `f622b2c` ([cell_01_config.py](../notebook/src/cell_01_config.py) dan [cell_07_render.py](../notebook/src/cell_07_render.py)) dengan mengubah default ke **`BITRATE_FACTOR = 0`** (mode kualitas konstan `-rc vbr -cq 21 -b:v 0 -profile:v high` untuk `h264_nvenc` dan `-cq 24` untuk `hevc_nvenc`). **Menunggu tes ulang render di Colab.**

---

## 4. Audit Kualitas Subtitle & QA (M2, M3, C8–C11, Glosarium)

### A. Baris ASR yang Dibuang (`*_review_asr.json` — M2)
Total **38 baris dibuang dari 587 (`6,5%`)** + **2 segmen ASR berulang** (Ep 7):
- **Mayoritas tepat dibuang:**
  - Ep 1 (11 baris): 8 baris adalah lirik lagu latar berbahasa Inggris (`"A little, little"`, `"And we're floating this down"`, `"Every drop of remorse"`, dst.), 1 halusinasi YouTube (`"优优独播剧场——YoYo Television Series Exclusive"`), dan 2 kata sangat pendek (`"是"`, `"文艺"`).
  - Ep 3, 6, 9: halusinasi watermark YouTube (`"请不吝点赞 订阅 转发 打赏支持明镜与点点栏目"`, `"字幕志愿者 李宗盛"`, `"优优独播剧场..."`) serta seruan pendek (`"嗯"`, `"啊"`, `"好"`, `"欸"`).
- **Temuan dialog asli terlewat (perlu cek visual M1):** Di **Ep 9** (`23.552–29.948 dtk`), 6 baris dialog asli (`"让我出镜"`, `"让你让我来不来"`, `"让我去哪儿啊"`, `"快点啊"`, `"我最愛"`, `"好,好,好,好"`) gagal ditemukan oleh OCR maupun re-scan.

### B. Sampel Konflik Fusi (`*_review_fusi.json` — M3)
Tercatat **164 sampel konflik** di 10 episode (`10–20` sampel per episode), dengan tiga pola utama:
1. **Konflik semu karena kalimat panjang Whisper:** Satu segmen ASR mencakup beberapa baris subtitle pendek sehingga skor kemiripan karakter jatuh di bawah `0.5`, padahal seluruh teks OCR persis ada di dalam ASR (contoh Ep 3: `OCR: "别开玩笑了"` vs `ASR: "别开玩笑了 跟你房间可是因为这母蚊子都飞不进去"`, `skor=0.357`).
2. **Perbedaan Aksara Tradisional vs Sederhana:** Contoh Ep 9: `OCR: "您这手能拿开了吗"` vs `ASR: "好 您這手能拿開的嗎"` (`skor=0.444`).
3. **Noise UI / teks non-dialog:** Contoh Ep 4 `TO DO GREATWORK 10 温薏 a`, Ep 6 `牛 房东儿子一`, Ep 9 `谢谢 R`.

*Dampak:* Saat konflik, timing OCR tetap dipertahankan sehingga isi subtitle tidak rusak, tetapi timing baris pada pola (1) dan (2) kehilangan kesempatan dirapikan oleh Whisper.

### C. Baris Non-Mandarin Lolos (`*_review_nonzh.json` — C11)
Tercatat **18 baris di 8 episode**: `C`, `ami`, `V`, `1`, `100`, `0000`, `·`, `2`, `R`, `A`, `ATW`, `GL`, `GLLI`, `N`, `sifG`, `1`, `2`.  
Seluruhnya (18/18) adalah **noise deteksi logo/teks latar**, bukan dialog sah, namun diteruskan (`passthrough`) ke `merged_all_id.srt`.

### D. Kepadatan Subtitle (C9)
Median kepadatan batch: **`23,5 baris/menit`**. Tiga episode memicu peringatan `< 70%` median (konsisten dengan baseline):
- `Salinan 第000001集`: **15,2 baris/menit** (`64%` median) — Ep 1 punya intro lagu Inggris di detik `15–33`.
- `Salinan 第000009集`: **13,4 baris/menit** (`57%` median) — sejalan dengan 6 baris dialog yang terbuang di detik `23–30`.
- `Salinan 第000010集`: **13,9 baris/menit** (`59%` median).

### E. Terjemahan & Glosarium (C4 & F9)
- **Keberhasilan teknis:** 554 blok di `merged_all_id.srt`, **0 baris gagal**, **0 karakter Mandarin tersisa**.
- **Catatan konfigurasi:** Run uji memakai `GLOSSARY_FILE = "glossary/default.yaml"`, sehingga nama `温薏` diterjemahkan tidak seragam (`Wen Yi`, `Wen Yiyi`, `Wenyu`) dan beberapa bubble chat UI dalam adegan (`前台-XinX`) ikut ter-OCR/terjemah karena berada di dalam `ROI = (0.05, 0.55, 0.95, 0.93)`. Untuk drama ini, gunakan `GLOSSARY_FILE = "glossary/han-muchen-drama.yaml"`.

---

## 5. Status Kesiapan & Rekomendasi Tindak Lanjut

| Prioritas | Item | Status |
|---|---|---|
| **Tinggi (wajib)** | Push `f622b2c` & tes ulang **Render (`cell_07_render`) + Merge Video (`cell_09_merge_vid`)** dengan `BITRATE_FACTOR = 0` (`NVENC_CQ = 21`) | Siap diuji ulang di Colab |
| **Tinggi (wajib)** | Cek visual hasil render baru vs input + uji putar Android/WhatsApp (**M5**) dan cek Ep 1/9/10 (**M1**) | Menunggu tes ulang |
| **Sedang (opsional)** | Saring `passthrough` non-Mandarin pendek (`<= 4` karakter alfanumerik/simbol) agar noise seperti `C`, `ami`, `0000`, `GLLI` tidak dibakar ke video | Belum dikerjakan |
| **Sedang (opsional)** | Tambah cek substring `ocr_text in asr_text` (+ konversi Tradisional→Sederhana) di `fuse_segments` untuk mengurangi konflik fusi semu | Belum dikerjakan |
| **Sedang (opsional)** | Uji banding `PARALLEL_OCR_WHISPER = False` vs `True` di Colab 2 vCPU untuk memastikan apakah mode paralel justru memperlambat OCR | Belum dikerjakan |
