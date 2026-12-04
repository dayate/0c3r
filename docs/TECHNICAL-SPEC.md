# Technical Specifications — Suba Hardsub Pipeline V3.3

## 1. Arsitektur Sistem & Alur Data

```text
[Source Videos + Context Screenshots]
        │
        ▼
[Cell 2–3: Config, Calibration & Context]
  ├── drama_context.py ──► drama_context.yaml (title, synopsis, names, terms, style)
  └── auto_probe_roi   ──► calibrated ROI (saved to YAML + roi_preview.jpg)
        │
        ▼
[Cell 4: Auto Pipeline — Preflight → Extract → Fast Pure OCR V3.3]
  ├── Local Scratch Copy (/content/suba_local atau /kaggle/working/suba_local)
  ├── FFmpeg Pipe: -vf "fps=2.5,crop=w:h:x:y" (RGB24, UPSCALE=1)
  ├── Sequential Frame Dedupe (64x16 grayscale L1 diff < 1.8)
  ├── RapidOCR ONNX GPU (PP-OCRv6, Det.limit_type="max", Det.limit_side_len=960, TEXT_GATE=False)
  ├── Clustering + Noise Filters (Latin noise, flash gibberish, single-char, horizontal overlap)
  ├── Fuzzy Tracking (zh_match_score >= 0.85) + Majority Voting
  ├── Per-Episode Auto-Fallback (dur > 45s & dialog < 3 ──► re-run WIDE_ROI)
  └── Kaggle 2x T4 Parallelism (OCR_WORKERS=2, round-robin CUDA_VISIBLE_DEVICES=0/1)
        │
        ├──► Output: per_episode/{stem}_ocr.json & {stem}_zh.srt
        │
[Cell 4 (lanjutan): Optional ASR & Contextual Translation]
  ├── (Opt-in) FunASR paraformer-zh / Whisper (default OFF: WHISPER_ENABLED=False, ENABLE_FUNASR_VERIFY=False)
  ├── (1x) Auto-Glossary Pass (Ep 1-10 ZH text -> merge names/terms ke drama_context.yaml)
  ├── Per-Episode Sequential Translate (TRANSLATE_EPISODE_CHUNK=80, context carry-over=4)
  ├── Provider Chain: Cloudflare Llama (LLAMA_CHUNK=60) ──► Gemini Flash-Lite ──► TipRouter Step
  ├── Non-Blocking Retry: Failed episode ──► {stem}_review.json + FAILED_EPISODES (batch lanjut)
  └── Normalization & Validation (0% CJK, <=2 lines, <=42 chars, no overlap)
        │
        ├──► Output: per_episode/{stem}_id.srt
        │
        ▼
[Cell 5–7: Render & Merge]
  ├── ASS Generator (PlayResX/Y native, below_zh / static / dynamic blur)
  ├── FFmpeg NVENC (hevc_nvenc / h264_nvenc, fallback libx264)
  ├── Merge SRT + Chapter Timestamps + QA Density Report
  └── (Optional) FFmpeg concat -c copy ──► merged_all_episodes_id_hardsub.mp4
```

---

## 2. Struktur Modul & Build Pipeline

- **Generator deterministik (`notebook/build_colab_nb.py`):** membaca `profiles.yaml` dan merakit `notebook/src/cell_*.py` + `# @include` dari `notebook/src/shared/` menjadi dua notebook 15-cell:
  - `notebook/colab-suba-hardsub-v3.ipynb` (`--profile colab`)
  - `notebook/kaggle-suba-hardsub-v3.ipynb` (`--profile kaggle`)
  - Validasi sinkronisasi dijalankan lewat `--check` (termasuk di GitHub Actions CI).
- **Susunan 15 cell notebook V3.3:**
  1. Intro (`cell_00_intro.md`)
  2. Header Setup Runtime (markdown)
  3. Setup Runtime (`cell_00a_install.py` / `cell_00b_install_kaggle.py`)
  4. Header Konfigurasi Drama (markdown)
  5. Konfigurasi (`cell_01_config.py` dengan injeksi `PROFILE` & `PROFILES`)
  6. Header Kalibrasi (markdown)
  7. Kalibrasi Konteks & ROI (`cell_02c_calibrate.py`)
  8. Header Run Pipeline Auto (markdown)
  9. Run Pipeline Auto (`cell_01b_validate.py` + `cell_01c_debug_log.py` + `cell_02_preflight.py` + `cell_03_extract.py` + `cell_04_ocr.py` + `cell_05_whisper.py` + `cell_06_translate.py`)
  10. Header Render (markdown)
  11. Render Hardsub (`cell_07_render.py`)
  12. Header Merge SRT (markdown)
  13. Merge SRT (`cell_08_merge_srt.py`)
  14. Header Merge Video (markdown)
  15. Merge Video (`cell_09_merge_vid.py`)
- **Modul bersama (`notebook/src/shared/`):**
  - `drama_context.py`: ekstraksi konteks drama dari gambar, prompt & merge Auto-Glossary.
  - `roi_probe.py`: `compute_crop_rect`, `auto_probe_roi`, dan rendering `roi_preview.jpg`.
  - `multisub.py`: clustering deteksi per frame, `track_chunk_clusters_v3`, filter noise (`is_latin_ocr_noise`, `is_flash_gibberish`, `is_unverified_single_char_noise`), `classify_episode_tracks`, dan helper render ASS/blur.
  - `zh_norm.py`: normalisasi teks Mandarin & `zh_match_score`.
  - `fingerprints.py`: `ocr_fingerprint()` dan `whisper_fingerprint()` untuk validasi resume.
  - `funasr_verify.py`: `verify_episode_funasr()` (opt-in).
  - `namecard.py`, `media.py`, `srt_utils.py`, `validate.py`, `qa_density.py`, `require.py`, `job_state.py`.
- **Jalur lokal (testing):** `local_pipeline.py` dan `gradio_app.py` (memakai ulang `notebook/src/shared/*` dan `cell_10_gradio.py`).

---

## 3. Spesifikasi Teknis per Komponen

### 3.1. Runtime & Dependensi
* **Platform:**
  * **Colab:** 1x Tesla T4 (15 GB VRAM), 2 vCPU, ~13 GB RAM. I/O kerja di `/content/suba_local`, hasil akhir disinkronkan ke Google Drive.
  * **Kaggle:** 2x Tesla T4 (paralel via `OCR_WORKERS=2` dengan pemisahan `CUDA_VISIBLE_DEVICES=0` dan `1`), 4 CPU, ~29 GB RAM, output di `/kaggle/working/suba_hardsub`.
* **Dependensi Inti Notebook:** `rapidocr`, `onnxruntime-gpu` (`>= 1.27` di Colab / sesuai versi CUDA di Kaggle), `nvidia-cudnn-cu13` (+ `nvidia-cublas-cu12` di Colab), `tqdm`, `pyyaml`, `Pillow`, `numpy`, `ffmpeg`, `fonts-noto-core`, `fonts-dejavu-core`.
* **Catatan:** `faster-whisper` dan `ctranslate2` dihapus dari instalasi default V3.

### 3.2. Auto-Kalibrasi ROI (`auto_probe_roi`)
* **Trigger:** Dijalankan di `cell_02c_calibrate.py` (`AUTO_PROBE_ROI=True`) jika key `roi` belum ada di `drama_context.yaml` (atau saat dipaksa), selama `roi_locked != True`.
* **Mekanisme:**
  1. Ambil 15–20 *timestamp* merata (default `n_frames=18`) dari episode 1 (ditambah episode 2 jika episode 1 < 60 detik).
  2. Ekstrak *frame* dengan `WIDE_ROI = (0.05, 0.50, 0.95, 0.95)` melalui `compute_crop_rect` (koordinat genap).
  3. Jalankan RapidOCR GPU (`Det.limit_type="max"`, `Det.limit_side_len=960`) dan hitung pita dialog utama (`detect_dialog_band`).
  4. Hitung batas atas/bawah memakai persentil P10–P90 (bila `>= 4` deteksi) dan padding rapat:
     * Atas: `pad_top = min(0.04, 0.75 * med_h_val)`, `y_top = max(0.0, y_min - pad_top)`.
     * Bawah: `pad_bot = 0.55 * med_h_val`, `y_bot = min(1.0, y_max + pad_bot)`.
     * Kiri/Kanan: `x: [0.04, 0.96]`.
  5. Simpan `roi` dan `roi_locked` ke `drama_context.yaml` beserta gambar `roi_preview.jpg` (kotak ROI merah pada frame sampel terbaik).

### 3.3. Engine OCR Cepat (`ocr_chunk_v3`)
* **FFmpeg Native Crop & Sampling:**
  * Hitung `(cw, ch, cx, cy)` genap via `compute_crop_rect(vw, vh, ROI)`.
  * Perintah: `ffmpeg -v error -i {src_vid} -vf "fps={FPS},crop={cw}:{ch}:{cx}:{cy}" -f rawvideo -pix_fmt rgb24 pipe:1`.
  * **Parameter Default V3.3:** `FPS = 2.5`, `UPSCALE = 1`, `TEXT_GATE = False`, `OCR_COARSE_STRIDE = 1`, `OCR_MODEL_VERSION = ""` (opsional `"PPOCRV4"`).
  * **RapidOCR Session (V3.3):** `Global.use_cls=False`, `Global.text_score=MIN_CONF`, `Det.limit_type="max"`, `Det.limit_side_len=960`, `EngineConfig.onnxruntime.use_cuda=use_cuda`. Startup engine mencatat `ONNX providers` serta `det`/`rec` session providers via `_inspect_rapidocr_providers`.
* **Frame Deduplication Sekuensial:**
  * Downscale hasil *crop* ke *grayscale* `64x16` (Bilinear).
  * Hitung `mean(abs(curr - prev))`. Jika `< FRAME_DEDUPE_THRESHOLD` (default `1.8`), *skip* inferensi GPU dan duplikasi hasil *frame* sebelumnya.
  * Output JSON chunk menyimpan metrik `frames`, `berteks`, `evals`, `dedupe`, `det_s`, `rec_s`, `fingerprint`, dan `segments`.
* **Noise Filtering, Fuzzy Tracking & Majority Voting (`track_chunk_clusters_v3`):**
  * Dedupe *overlap* horizontal pada satu frame agar fragmen terpecah tidak mengganda.
  * Tracking memakai `zh_match_score(slot["text"], txt) >= 0.85` dengan guard panjang asimetris agar teks pendek dan kalimat panjang yang tidak berhubungan tidak tergabung.
  * Setiap *slot* menyimpan `Counter` variasi teks; saat finalisasi dipilih variasi dengan frekuensi tertinggi (*majority vote*, tie-breaker teks terpanjang).
  * Di level episode (`classify_episode_tracks`), buang *noise* Latin (`is_latin_ocr_noise`, tetap mempertahankan unit valid seperti `USD`, `RMB`, `VIP`, dll.), *flash gibberish* (`dur <= 0.45` dan `>= 18` CJK), serta 1-karakter non-dialog (`is_unverified_single_char_noise`).
* **Per-Episode Auto-Fallback:**
  * Jika `dur > 45.0` detik dan jumlah segmen dialog `< 3`, otomatis jalankan ulang OCR episode tersebut memakai `WIDE_ROI = (0.05, 0.50, 0.95, 0.95)` (mengabaikan cache chunk lama) dan menandai `"roi_fallback": true`.
* **Fingerprint OCR (`ocr_fingerprint`):**
  * Mengunci `profile`, `ocr`, `fps`, `roi`, `min_conf`, `upscale`, `max_width`, `gate`, `gate_min`, `dedupe`, `batch`, `multi_subtitle`, `namecard_mode`, `dialog_band`, `overlay_roi`, `dialog_band_strict`, `track_fuzzy_min`, `native_crop_v3: 1`, `coarse_stride`, `ocr_model_version`, `v31_opt: 1`, dan `det_limit: "max:960"`.

### 3.4. Konteks & Translate (`translate_episode`)
* **Auto-Glossary (Opsional, 1x per Drama):**
  * Mengumpulkan segmen `*_ocr.json` dari hingga 10 episode pertama (dibatasi `max_lines=300`, pre-filter membuang segmen 1-frame bernoise/confidence rendah).
  * Prompt `build_auto_glossary_prompt` mewajibkan aturan Pinyin berspasi dan mengekstrak nama/istilah baru ke `drama_context.yaml` via `merge_auto_glossary` selama `locked != True`.
* **Per-Episode Sequential Context:**
  * Pada `TRANSLATE_MODE="episode"`, terjemahkan seluruh segmen 1 episode secara berurutan tanpa memotong dialog via line-level cache.
  * Jika jumlah segmen melebihi `TRANSLATE_EPISODE_CHUNK` (default `80`), dipecah per chunk dengan membawa `TRANSLATE_CONTEXT_LINES` (default `4`) baris terakhir chunk sebelumnya sebagai konteks referensi.
  * Provider chain: Cloudflare Llama (`LLAMA_CHUNK=60`) → Google Gemini (`gemini-3.5-flash-lite` → `gemini-3.1-flash-lite` → `gemini-flash-lite-latest`) → TipRouter (`step-3.7-flash`).
* **Non-Blocking Error Handling:**
  * Pada `TRANSLATE_ON_ERR="continue"`, jika episode gagal di semua provider, baris gagal ditulis ke `{stem}_review.json`, episode ditambahkan ke `FAILED_EPISODES`, SRT Indonesia belum ditulis untuk episode tersebut, dan batch berlanjut ke episode berikutnya.
  * Validasi akhir (`assert_valid_segments` + penolak Mandarin bocor) memastikan 0 karakter CJK lolos ke `*_id.srt`.

### 3.5. Render Hardsub & Merge
* **ASS Styling:** `build_ass_content` (`PlayResX/Y` native, mode `SUB_POS_MODE="below_zh"` berbasis `_median_dialog_band`, default `BLUR_MODE="none"`, tersedia juga `static` dan `dynamic` dengan batas aman `BLUR_MAX_SEGMENTS=120`).
* **Encoding:** Prioritas `hevc_nvenc` / `h264_nvenc` (`-preset p5 -rc vbr`), fallback `libx264` (`CRF=26`), render ke scratch lokal lalu pindah ke folder output.
* **Merge:** Merge semua `*_id.srt` + chapter timestamps (`cell_08_merge_srt.py`) beserta laporan kepadatan (`qa_density.py`), dan merge video maraton via `ffmpeg -f concat -safe 0 -c copy` (`cell_09_merge_vid.py`).

---

## 4. Konfigurasi Default V3.3

| Parameter | Nilai V2 | Nilai V3.3 | Catatan |
| :--- | :--- | :--- | :--- |
| `FPS` | `1.0` | `2.5` | Tangkap dialog cepat & presisi timing ±0.2s |
| `UPSCALE` | `3` (rescan `4`) | `1` | Hilangkan bottleneck Lanczos CPU |
| `TEXT_GATE` | `True` | `False` | Cegah hardsub kuning/berwarna terlewat |
| `DET_LIMIT` | Default | `max:960` | Batasi resolusi sisi terpanjang deteksi RapidOCR |
| `FRAME_DEDUPE_THRESHOLD` | `2.0` | `1.8` | Dedupe sekuensial pada ROI ketat |
| `WHISPER_ENABLED` | `True` | `False` | Mode pure OCR default (opt-in FunASR/Whisper) |
| `AUTO_PROBE_ROI` | Tidak ada | `True` | Kalibrasi pita dialog + `roi_preview.jpg` |
| `TRACK_FUZZY_MIN` | `1.0` (exact) | `0.85` | Fuzzy tracking + majority voting |
| `TRANSLATE_MODE` | Line-cache | `episode` | Konteks penuh per episode (`chunk=80`, `LLAMA_CHUNK=60`) |
| `TRANSLATE_ON_ERR` | `raise` | `continue` | Non-blocking batch dengan `*_review.json` |
| `OCR_WORKERS` | `1` | `1` (Colab) / `2` (Kaggle) | Paralel 2x T4 di Kaggle |

