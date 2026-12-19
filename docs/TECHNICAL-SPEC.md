# Technical Specifications — Suba Hardsub Pipeline V3.5

## 1. Arsitektur Sistem & Alur Data

```text
[Source Videos + Metadata (.json/.txt) + Context Screenshots]
        │
        ▼
[Cell 2–3: Config, Calibration & Context]
  ├── drama_context.py ──► drama_context.yaml (metadata + screenshot, cek jumlah episode)
  └── auto_probe_roi   ──► calibrated ROI (saved to YAML + roi_preview.jpg)
        │
        ▼
[Cell 4: Extract & Fast Pure OCR V3.5 (+ Optional Whisper/FunASR)]
  ├── Local Scratch Copy (/content/suba_local atau /kaggle/working/suba_local)
  ├── FFmpeg Pipe + Reader Thread: -vf "fps=2.5,crop=w:h:x:y" (RGB24, OCR_HWACCEL=True, UPSCALE=1)
  ├── Sequential Frame Dedupe (64x16 grayscale L1 diff < 1.8)
  ├── RapidOCR ONNX GPU (PP-OCRv6, Det.limit_type="max", Det.limit_side_len=960, TEXT_GATE=False)
  ├── Clustering (horizontal gap split) + Noise Filters (plat/badge/keypad/outro/Latin/flash/1-char)
  ├── Fuzzy Tracking (zh_match_score >= 0.85) + Majority Voting
  ├── Per-Episode Auto-Fallback (dur > 45s & dialog < 3 ──► re-run WIDE_ROI)
  ├── Kaggle 2x T4 Parallelism (OCR_WORKERS=2, round-robin CUDA_VISIBLE_DEVICES=0/1)
  └── FunASR paraformer-zh-v5 + explicit fsmn-vad + fa-zh forced alignment (default ON di Colab/Kaggle/CLI: ENABLE_FUNASR_VERIFY=True; opt-out --no-asr; WHISPER_ENABLED=False)
        │
        ├──► Output: per_episode/{stem}_ocr.json & {stem}_zh.srt
        │
        ▼
[Cell 5: Auto-Glossary & Contextual Translation]
  ├── (1x) Auto-Glossary Pass (Ep 1-10 ZH -> anti-Pinyin & non-name filter -> merge drama_context.yaml)
  ├── Per-Episode Sequential Translate (TRANSLATE_EPISODE_CHUNK=80, context=4, bisect_min=10)
  ├── Provider Chain (auto): Gemini (3 model, multi-key) ──► Cloudflare (Mistral/Llama, LLAMA_CHUNK=25) [──► TipRouter opt-in]
  ├── Alignment Shift Guard (detect_batch_alignment_shift) + Non-Blocking Retry (*_review.json)
  └── Normalization & Validation (0% CJK, <=2 lines balanced wrap, <=42 chars, no overlap)
        │
        ├──► Output: per_episode/{stem}_id.srt
        │
        ▼
[Cell 6–9: Render, Retry & Merge]
  ├── ASS Generator (PlayResX/Y native, balanced 2-line, below_zh / static / dynamic blur)
  ├── Parallel FFmpeg NVENC (RENDER_WORKERS=2/3, -preset p5, -cq 31, -spatial-aq 1, -rc-lookahead 20, -bf 3 -b_ref_mode middle, maxrate 2.0x/min 1.2M, -hwaccel cuda, fallback libx264)
  ├── (Optional) Cell 7 Retry Failed Only (cell_07b_retry_failed.py: OCR/Translate/Render yang gagal)
  ├── Merge SRT + Chapter Timestamps + QA Density Report
  └── (Optional) Outlier-Only Merge Normalization + concat -c copy -movflags +faststart
```

---

## 2. Struktur Modul & Build Pipeline

- **Generator deterministik (`notebook/build_colab_nb.py`):** membaca `profiles.yaml` dan merakit *thin launcher* **21-cell** yang memanggil `notebook/src/nb_runtime.py` (`run_config`, `run_batch`, `run_stage`) terhadap sumber `notebook/src/cell_*.py` + `# @include` dari `notebook/src/shared/`:
  - `notebook/colab-suba-hardsub-v3.ipynb` (`--profile colab`)
  - `notebook/kaggle-suba-hardsub-v3.ipynb` (`--profile kaggle`)
  - Validasi sinkronisasi dijalankan lewat `--check` (termasuk di GitHub Actions CI).
- **Susunan 21 cell notebook V3.5+:**
  1. Intro (`cell_00_intro.md`)
  2. Header Setup Runtime (markdown)
  3. Setup Runtime (`cell_00a_install.py` / `cell_00b_install_kaggle.py` + auto-sync repo)
  4. Header Konfigurasi Drama (markdown)
  5. Konfigurasi (`cell_01_config.py` dengan injeksi `PROFILE` & `PROFILES` via `run_config`)
  6. Header Kalibrasi (markdown)
  7. Kalibrasi Konteks & ROI (`cell_02c_calibrate.py`)
  8. Header Batch Mode Auto-Run (markdown)
  9. Batch Mode Auto-Run Opsional (`cell_03b_batch.py` via `run_batch`)
  10. Header Extract & OCR (markdown)
  11. Extract & OCR Cepat V3 + Whisper/FunASR Opsional (`cell_01b_validate.py` + `cell_01c_debug_log.py` + `cell_02_preflight.py` + `cell_03_extract.py` + `cell_04_ocr.py` + `cell_05_whisper.py`)
  12. Header Translate (markdown)
  13. Translate per Episode (`cell_01b_validate.py` + `cell_01c_debug_log.py` + `cell_06_translate.py`)
  14. Header Render (markdown)
  15. Render Hardsub (`cell_01b_validate.py` + `cell_07_render.py`)
  16. Header Retry Episode Gagal (markdown)
  17. Retry Episode Gagal / Belum Lengkap (`cell_01b_validate.py` + `cell_01c_debug_log.py` + `cell_07b_retry_failed.py`)
  18. Header Merge SRT (markdown)
  19. Merge SRT (`cell_01b_validate.py` + `cell_08_merge_srt.py`)
  20. Header Merge Video (markdown)
  21. Merge Video (`cell_09_merge_vid.py`)
- **Modul bersama (`notebook/src/shared/`):** `batch_runner.py`, `drama_context.py`, `roi_probe.py`, `multisub.py`, `validate.py`, `zh_norm.py`, `fingerprints.py`, `funasr_verify.py`, `gdrive_api.py`, `namecard.py`, `media.py`, `series_sync.py`, `srt_utils.py`, `qa_density.py`, `require.py`, `job_state.py`.
- **Entrypoint CLI (`colab_batch.py` + `notebook/src/colab_cli_runner.py`):** eksekusi *headless* Batch Mode di GPU T4 via `google-colab-cli` (Windows & Ubuntu/Linux), dilengkapi cold-start `uv pip` + `apt` paralel tanpa `modelscope`, retry *transient* timeout pada `upload`/`exec`, serta sync Drive API v3 (`_cached_md5`, pull selektif sesuai `--stages`, skip checkpoint `extract` & file scratch).
- **Logging thread-safe (`cell_01c_debug_log.py`):** menulis `log-colab.txt` dengan `_LOG_LOCK`, throttle flush 2s/8KB di Google Drive, serta *lazy open* saat rotasi (`_sync_debug_log_dir`) agar tidak membuat blok kosong saat pergantian series.
- **Jalur lokal (testing):** `local_pipeline.py` dan `gradio_app.py` (memakai ulang `notebook/src/shared/*` dan `cell_10_gradio.py`).

---

## 3. Spesifikasi Teknis per Komponen

### 3.1. Runtime & Dependensi
* **Platform:**
  * **Colab:** 1x Tesla T4 (15 GB VRAM), 2 vCPU, ~13 GB RAM. I/O kerja di `/content/suba_local`, hasil akhir disinkronkan ke Google Drive.
  * **Kaggle:** 2x Tesla T4 (paralel via `OCR_WORKERS=2` dengan pemisahan `CUDA_VISIBLE_DEVICES=0` dan `1`), 4 CPU, ~29 GB RAM, output di `/kaggle/working/suba_hardsub`.
* **Dependensi Inti Notebook:** `rapidocr`, `onnxruntime-gpu` (`>= 1.27` di Colab / sesuai versi CUDA di Kaggle), `nvidia-cudnn-cu13` (+ `nvidia-cublas-cu12` di Colab), `funasr`, `modelscope`, `soundfile`, `tqdm`, `pyyaml`, `Pillow`, `numpy`, `ffmpeg`, `fonts-noto-core`, `fonts-dejavu-core`.
* **Catatan:** `faster-whisper` dan `ctranslate2` dihapus dari instalasi default V3.

### 3.2. Auto-Sync Series, Dropdown Pemilih & Kalibrasi ROI (`series_sync.py`, `cell_01_config.py`, `cell_02c_calibrate.py`)
* **Deteksi & Lifecycle 3-Bucket (`series_sync.py`):**
  * **Status:** dihitung terhadap total seluruh video di folder input (bukan `MAX_EPISODES`): `WAITING` (belum ada artefak kerja/konteks), `DONE` (`N/N` episode punya OCR + SRT ID valid tanpa `*_review.json` + hardsub MP4 `>0` byte + `merged_all_id.srt` + `merged_all_episodes_id_hardsub.mp4`), dan `ON-PROGRESS` (sudah ada artefak kerja tapi belum `DONE`).
  * **Bucket Folder:** `input/{WAITING,ON-PROGRESS,DONE}/<Series>` (Colab/lokal) dan `output/{ON-PROGRESS,DONE}/<Series>` (tanpa `output/WAITING`). Di Kaggle, `/kaggle/input/*` (*read-only*) tetap di-scan 1–2 level tanpa dipindah, sementara output disinkronkan di `/kaggle/working/suba_hardsub/{ON-PROGRESS,DONE}/<Series>`.
  * **Auto-Rename Series (`AUTO_RENAME_SERIES=True`, `rename_series_dirs`, `maybe_rename_active_series`):** saat `refresh_drama_context(auto_extract=True)` memperoleh `title_id` (atau fallback `title_zh`), folder `input/ON-PROGRESS/<nama_asal>` dan `output/ON-PROGRESS/<nama_asal>` otomatis di-rename ke judul bersih (dengan akhiran `(2)` bila bentrok, sinkronisasi `_SERIES_ENTRIES` + `_SERIES_KEY_ALIASES`, serta `source_folder` di `drama_context.yaml` untuk Kaggle).
  * **Dropdown & Guard Cell 2:** `build_series_picker_ui()` menampilkan filter status (`Semua`, `Aktif (ON-PROGRESS + WAITING)`, `ON-PROGRESS`, `WAITING`, `DONE`), tombol **Sync & Refresh**, dan dropdown series. Cell 3–9 memanggil `ensure_series_on_progress()` (langsung memperbarui `_SERIES_ENTRIES`) / `require_series_selected()`, dan Cell 9 memanggil `sync_active_series_done()` setelah merge video selesai.
* **Konteks Drama:** Menggabungkan metadata lokal `.json`/`.txt` (`find_context_metadata_files`, `collect_local_metadata`) dengan *screenshot* info drama (`find_context_images`), menyimpan `expected_episode_count` & `episode_ids`, dan mencetak status kelengkapan episode saat kalibrasi.
* **Trigger ROI:** Dijalankan di `cell_02c_calibrate.py` (`AUTO_PROBE_ROI=True`) jika key `roi` belum ada di `drama_context.yaml` (atau saat dipaksa), selama `roi_locked != True`.
* **Mekanisme:**
  1. Ambil 15–20 *timestamp* merata (default `n_frames=18`) dari episode 1 (ditambah episode 2 jika episode 1 < 60 detik).
  2. Ekstrak *frame* dengan `WIDE_ROI = (0.05, 0.50, 0.95, 0.95)` melalui `compute_crop_rect` (koordinat genap).
  3. Jalankan RapidOCR GPU (`Det.limit_type="max"`, `Det.limit_side_len=960`) dan hitung pita dialog utama (`detect_dialog_band`).
  4. Hitung batas atas/bawah memakai persentil P10–P90 (bila `>= 4` deteksi) dan padding rapat:
     * Atas: `pad_top = min(0.055, 1.15 * med_h_val)`, `y_top = max(0.0, y_min - pad_top)`.
     * Bawah: `pad_bot = 0.55 * med_h_val`, `y_bot = min(1.0, y_max + pad_bot)`.
     * Kiri/Kanan: `x: [0.04, 0.96]`.
  5. Simpan `roi` dan `roi_locked` ke `drama_context.yaml` beserta gambar `roi_preview.jpg` (kotak ROI merah pada frame sampel terbaik).
* **Interactive ROI & Frame Calibrator (`build_roi_calibrator_ui`, `set_manual_roi`):**
  * Di output Cell 3 (Colab/Kaggle), menampilkan preview frame live bersama kontrol pilih episode, slider detik (`Prev -5s` / `Next +5s` / `Acak Frame`), input angka & slider 2-arah `x0, y0, x1, y1`, serta tombol **Terapkan & Kunci ROI**, **Auto-Probe Ulang** (`unlock_and_reprobe_roi`), dan **Reset WIDE_ROI**.
  * Setiap perubahan koordinat ROI yang valid langsung merender ulang kotak merah pada frame (memakai cache RGB agar instan) dan menyimpannya ke `drama_context.yaml` (`roi_locked=True`) + `roi_preview.jpg`, sehingga langsung dipakai oleh `cell_04_ocr.py`.

### 3.3. Engine OCR Cepat (`ocr_chunk_v3`)
* **FFmpeg Native Crop, Hardware Decode & Reader Thread:**
  * Hitung `(cw, ch, cx, cy)` genap via `compute_crop_rect(vw, vh, ROI)`.
  * Jika `OCR_HWACCEL=True` (default di `colab`, `kaggle`, `pc`), gunakan `-hwaccel cuda` bila tersedia, lalu baca frame lewat *background reader thread* (`queue.Queue(maxsize=16)`).
  * **Parameter Default V3.5:** `FPS = 2.5`, `UPSCALE = 1`, `TEXT_GATE = False`, `OCR_COARSE_STRIDE = 1`, `OCR_MODEL_VERSION = ""` (opsional `"PPOCRV4"`).
  * **RapidOCR Session:** `Global.use_cls=False`, `Global.text_score=MIN_CONF`, `Det.limit_type="max"`, `Det.limit_side_len=960`, `EngineConfig.onnxruntime.use_cuda=use_cuda`. Startup engine mencatat `det`/`rec` session providers secara rekursif via `_inspect_rapidocr_providers`.
* **Frame Deduplication Sekuensial:**
  * Downscale hasil *crop* ke *grayscale* `64x16` (Bilinear).
  * Hitung `mean(abs(curr - prev))`. Jika `< FRAME_DEDUPE_THRESHOLD` (default `1.8`), *skip* inferensi GPU dan duplikasi hasil *frame* sebelumnya.
  * Output JSON chunk menyimpan metrik `frames`, `berteks`, `evals`, `dedupe`, `det_s`, `rec_s`, `fingerprint`, dan `segments`.
* **Noise Filtering, Fuzzy Tracking & Majority Voting (`track_chunk_clusters_v3`):**
  * Pisahkan deteksi terpisah secara horizontal (*horizontal gap split*) serta dedupe *overlap* horizontal pada satu frame agar fragmen terpecah tidak mengganda.
  * Tracking memakai `zh_match_score(slot["text"], txt) >= 0.85` dengan guard panjang asimetris dan *majority vote* per slot.
  * Di level episode (`classify_episode_tracks`), bersihkan teks (`clean_dialog_ocr_text`: strip plat kendaraan, serial, badge), lalu buang *noise* Latin (`is_latin_ocr_noise`), *flash gibberish* (`dur <= 0.45` dan `>= 18` CJK), *keypad/phone UI* (`_is_phone_ui_noise`), segmen tinggi berlebih (*outro*), serta 1-karakter non-dialog (`is_unverified_single_char_noise`).
* **Per-Episode Auto-Fallback:**
  * Jika `dur > 45.0` detik dan jumlah segmen dialog `< 3`, otomatis jalankan ulang OCR episode tersebut memakai `WIDE_ROI = (0.05, 0.50, 0.95, 0.95)` (mengabaikan cache chunk lama) dan menandai `"roi_fallback": true`.
* **Fingerprint OCR (`ocr_fingerprint`):**
  * Mengunci `profile`, `ocr`, `fps`, `roi`, `min_conf`, `upscale`, `max_width`, `gate`, `gate_min`, `dedupe`, `batch`, `multi_subtitle`, `namecard_mode`, `dialog_band`, `overlay_roi`, `dialog_band_strict`, `track_fuzzy_min`, `native_crop_v3: 1`, `coarse_stride`, `ocr_model_version`, `v31_opt: 1`, dan `det_limit: "max:960"`.

* **FunASR Pelengkap & Verifikasi (`shared/funasr_verify.py`, `cell_05_whisper.py`):** aktif default di Colab/Kaggle/CLI (`ENABLE_FUNASR_VERIFY=True`, opt-out via `--no-asr`), memakai `paraformer-zh-v5` (`hub="hf"`) + `fsmn-vad` + `ct-punc` + `funasr/fa-zh` (*forced alignment*) + *hotword* (`names`, `terms`, `characters[].zh` dari `drama_context.yaml`):
  * Menjaga segmen OCR `conf >= 0.75` tetap utuh; hanya mengoreksi OCR `conf < 0.75` bila *overlap* `>= 45%` dan rasio panjang CJK `0.4..2.5` (`source="funasr-verify"`).
  * Mengisi celah kosong OCR `>= 1.0s` lewat *explicit* `fsmn-vad` speech-interval slicing (`_extract_vad_speech_intervals`: merge jeda `< 0.25s`, padding `0.06s`, min `0.30s`), *forced alignment* karakter 10ms (`_get_fa_model`, `_align_funasr_timestamps` via `funasr/fa-zh`), serta pemecahan token tanpa syarat (`pause_split_s=0.45`, `max_chars=20`, `source="funasr-gap"`, `bbox=None`). Filter `for_gap=True` membuang 1-char tunggal, pasangan lemah (`_WEAK_SHORT_CHARS`), fragmen 2-char `< 0.55s` atau `> 2.5s`, pengulangan senandung/SFX, serta loop halusinasi `_PHRASE_REPEAT_RE` (`>= 4x`), sementara `is_latin_ocr_noise` menyaring label UI/perangkat (`_LATIN_DEVICE_UI_RE`). *Graceful fallback* ke OCR murni bila FunASR gagal dimuat.

### 3.4. Konteks & Translate (`translate_episode`)
* **Auto-Glossary (Opsional, 1x per Drama):**
  * Mengumpulkan segmen `*_ocr.json` dari hingga 10 episode pertama (`max_lines=300`, pre-filter membuang segmen 1-frame bernoise/confidence rendah).
  * `merge_auto_glossary` mewajibkan Pinyin berspasi, menyaring Pinyin mentah (`_is_raw_pinyin_term`) dan kata umum non-nama (`_COMMON_NON_NAME_WORDS`), serta tidak menimpa nama yang sudah ada di `drama_context.yaml`.
* **Per-Episode Sequential Context & Provider Chain:**
  * Pada `TRANSLATE_MODE="episode"`, terjemahkan segmen per episode secara berurutan (`TRANSLATE_WORKERS=2` paralel antarepisode, `TRANSLATE_EPISODE_CHUNK=80`, `TRANSLATE_CONTEXT_LINES=4`, `TRANSLATE_BISECT_MIN=10`, `TRANSLATE_TIMEOUT=60`).
  * Mode `TRANSLATE_PROVIDER="auto"` (default): **Gemini** (`gemini-3.1-flash-lite` → `gemini-flash-lite-latest` → `gemini-3.5-flash-lite` → `gemini-3-flash-preview` → `gemini-3.8-flash`, rotasi multi-key round-robin `GEMINI_API_KEY`, `GEMINI_API_KEY_2..10`, `GEMINI_API_KEYS` dengan `_COLAB_SECRET_CACHE` dan bypass `userdata` saat `SUBA_DISABLE_COLAB_USERDATA=1`) → **Cloudflare** (`@cf/aisingapore/gemma-sea-lion-v4-27b-it` → `@cf/meta/llama-3.3-70b-instruct-fp8-fast`, `LLAMA_CHUNK=25`). Opsi lain: `"gemini"` atau `"cloudflare"`/`"llama"`. TipRouter (`step-3.7-flash`) hanya aktif bila `TIPROUTER_ENABLED=True`.
  * HTTP `429` dengan pesan limit harian (`PerDay`/`daily`) langsung menonaktifkan pasangan `(key, model)` tersebut untuk sisa sesi; HTTP `400`/`404` menonaktifkan sisa sesi; error `5xx`/timeout berulang memicu cooldown `30` detik. `detect_batch_alignment_shift` menolak batch yang bergeser antarbaris (mengizinkan beberapa nama pada 1 baris D-M split yang sama) dan `_clean_id` membersihkan format markdown `*...*`.
  * **Konteks & Filter Segmen ASR (`[ASR]`):** Segmen `source="funasr-gap"` (`_is_asr_gap_seg`) dikirim ke LLM dengan awalan `[ASR] ` agar model dapat mengoreksi salah dengar homofon Mandarin berdasarkan konteks dialog & `drama_context.yaml`, serta membalas `[DROP]` (1-vote) khusus jika jelas lirik lagu latar/OST atau senandung terputus total (dengan pagar pengaman agar dialog puitis drama kolosal tidak ikut terbuang); `_clean_id()` dan pengecekan `is_drop_translation()` membersihkan awalan `[ASR]` yang terpantul.
* **Non-Blocking Error Handling & Cleanup:**
  * Pada `TRANSLATE_ON_ERR="continue"`, episode gagal ditulis ke `{stem}_review.json` dan `FAILED_EPISODES`, sementara batch berlanjut. Bila episode berhasil diterjemahkan di run ulang/retry, file `*_review.json` lama dibersihkan otomatis.
  * Validasi akhir (`assert_valid_segments` + penolak Mandarin bocor) memastikan 0 karakter CJK lolos ke `*_id.srt`.

### 3.5. Render Hardsub, Retry & Merge
* **ASS Styling:** `build_ass_content` (`PlayResX/Y` native, balanced 2-line `_wrap_text`, mode `SUB_POS_MODE="below_zh"` berbasis `_median_dialog_band`, default `BLUR_MODE="none"`, tersedia juga `static` dan `dynamic` dengan batas aman `BLUR_MAX_SEGMENTS=120`).
* **Encoding Paralel & Penamaan Output:** `render_episodes` menjalankan `RENDER_WORKERS` (`2` di Colab/PC, `3` di Kaggle) dengan 1x `probe()` per episode, prioritas `hevc_nvenc` / `h264_nvenc` (`NVENC_PRESET="p5"`, `CQ 31` HEVC / `27` H.264, `-spatial-aq 1 -aq-strength 8 -rc-lookahead 20 -bf 3 -b_ref_mode middle`, `NVENC_MAXRATE_FACTOR=2.0`, `NVENC_MIN_MAXRATE=1_200_000`, `NVENC_HWACCEL=True`), fallback `libx264` (`CRF=26`), auto-rerender bila `mtime(id_srt) > mtime(hardsub) + 1s`, serta penamaan output otomatis sesuai judul (`001 - <Judul>.mp4` via `rendered_episode_filename`, kompatibel mundur dengan `*_id_hardsub.mp4` via `find_rendered_episode_path`).
* **Retry Gagal-Saja (`cell_07b_retry_failed.py`):** `find_failed_episodes` mendeteksi episode yang kehilangan `*_ocr.json`, memiliki `*_review.json` / `*_id.srt` belum lengkap, atau belum punya video hardsub (baru maupun lama), lalu mereset cooldown API (`_DOWN_UNTIL`, `_COUNT_429`) dan mengulang hanya episode gagal.
* **Merge & Fast-Skip Resume:** Merge SRT (`<Judul> - Full ID.srt`, `<Judul> - Full ZH.srt`, `<Judul> - Chapters.txt`) beserta laporan kepadatan (`qa_density.py`). Untuk video maraton (`cell_09_merge_vid.py`), output `<Judul> - Full ID Hardsub.mp4` otomatis dilewati saat resume bila sudah ada & lebih baru dari episode render; fungsi `seragam()` membandingkan `_stream_sig()` (mengabaikan `profile` dan urutan stream) sehingga episode seragam langsung digabung via `concat -c copy -movflags +faststart`, dan jika parameter stream berbeda antarepisode, hanya *outlier* yang dinormalisasi ke `work/merge_norm/` sebelum `concat`. Di `cell_03_extract.py`, episode yang sudah valid di `*_ocr.json` dilewati tanpa memanggil `ffprobe`.

### 3.6. Batch Mode & Colab CLI (`batch_runner.py`, `cell_03b_batch.py`, `colab_batch.py`)
* **Batch Mode (`Cell 3B`):** memilih banyak Series (`series_first` default atau `stage_first`), auto-kalibrasi non-blocking (`_BATCH_NON_INTERACTIVE=True`), auto-retry 1x sebelum merge, *continue-on-error* per Series, isolasi cache lokal per Series (`LOCAL_DIR/episodes/<series_slug>/`) + auto-clean pasca-render, serta laporan inkremental `batch_summary.json`.
* **Colab CLI (`colab_batch.py` + `colab_cli_runner.py` + `shared/gdrive_api.py`):** otomatis menyewa/me-reuse `--gpu T4`, mengekstrak OAuth2 (`GDRIVE_CLIENT_ID`, `GDRIVE_CLIENT_SECRET`, `GDRIVE_REFRESH_TOKEN`) dari `rclone.conf` lokal ke file sementara `/content/.suba_secrets.env` (bersama API key `.env.colab`) lalu langsung menghapusnya, dan menyinkronkan Drive di VM melalui **Google Drive API v3** pure Python (mendukung shortcut folder `shortcutDetails.targetId`, *checkpoint* per tahap dengan *server-side* `move_rename_folder`, *skip* MD5, dan *resumable upload* ber-heartbeat progres tanpa `rclone` di VM; fallback `colab drivemount` bila belum setup). Di Ubuntu/Linux tanpa Google Drive Desktop, `list` dan `--pick` otomatis membaca daftar Series via `GDriveClient`. VM dihentikan otomatis (`colab stop`) saat selesai maupun `Ctrl+C`.

---

## 4. Konfigurasi Default V3.5

| Parameter | Nilai V2 | Nilai V3.5 | Catatan |
| :--- | :--- | :--- | :--- |
| `FPS` | `1.0` | `2.5` | Tangkap dialog cepat & presisi timing ±0.2s |
| `UPSCALE` | `3` (rescan `4`) | `1` | Hilangkan bottleneck Lanczos CPU |
| `TEXT_GATE` | `True` | `False` | Cegah hardsub kuning/berwarna terlewat |
| `DET_LIMIT` | Default | `max:960` | Batasi resolusi sisi terpanjang deteksi RapidOCR |
| `OCR_HWACCEL` | `False` | `True` (Colab/Kaggle/PC) | Decode hardware + reader thread pipe |
| `FRAME_DEDUPE_THRESHOLD` | `2.0` | `1.8` | Dedupe sekuensial pada ROI ketat |
| `WHISPER_ENABLED` | `True` | `False` | Mode pure OCR default (opt-in FunASR/Whisper) |
| `AUTO_PROBE_ROI` | Tidak ada | `True` | Kalibrasi pita dialog + `roi_preview.jpg` |
| `TRACK_FUZZY_MIN` | `1.0` (exact) | `0.85` | Fuzzy tracking + majority voting |
| `TRANSLATE_PROVIDER` | Llama-first | `auto` (Gemini → CF) | TipRouter opt-in (`TIPROUTER_ENABLED=False`) |
| `TRANSLATE_MODE` | Line-cache | `episode` | Konteks penuh (`chunk=80`, `LLAMA_CHUNK=25`, `bisect_min=10`) |
| `TRANSLATE_ON_ERR` | `raise` | `continue` | Non-blocking batch dengan `*_review.json` + Cell Retry |
| `OCR_WORKERS` | `1` | `1` (Colab) / `2` (Kaggle) | Paralel 2x T4 di Kaggle |
| `RENDER_WORKERS` | `1` | `2` (Colab/PC) / `3` (Kaggle) | Render NVENC paralel (`p5`, `CQ 31`, `hwaccel=True`) |
