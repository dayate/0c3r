# Changelog Suba

Semua perubahan penting proyek ini, terbaru dulu. Tanggal WIB.

## v3.8 (2026-12-19)

Optimalisasi kecepatan setup, stabilitas, I/O Drive API, dan auto-invalidasi render untuk jalur Colab CLI:
- **Setup Colab CLI Lebih Cepat (`notebook/src/colab_cli_runner.py`):** pakai `uv pip install --system` bila tersedia (fallback `pip`), hapus `modelscope` dari daftar install default (karena semua model FunASR memakai `hub="hf"`), dan jalankan `apt-get` font secara paralel di background bersamaan dengan instalasi Python.
- **Retry Error Jaringan Transien (`colab_batch.py`):** tambah auto-retry dengan backoff di `ColabCli.upload()` (3×) dan `ColabCli.exec_code()` (2× untuk `capture=True` / error koneksi transien seperti `Read timed out`).
- **Sync Drive API v3 Lebih Hemat I/O (`shared/gdrive_api.py`, `colab_cli_runner.py`):** tambah cache MD5 berbasis `(size, mtime_ns)` (`_cached_md5`), pengecualian file sementara (`.tmp`, `.part`, `.wav`, `.pyc`, `__pycache__`) di `upload_tree()`, `skip_dirs` di `download_tree()` agar `--stages` tanpa `render`/`merge_vid` tidak mengunduh MP4 hardsub/merged, serta skip *checkpoint* push setelah `extract`.
- **Auto-Invalidasi Render (`notebook/src/cell_07_render.py`):** `render_episode()` otomatis me-render ulang bila `*_id.srt` lebih baru (`> 1.0s`) daripada file hardsub MP4 yang sudah ada.
- **Pengujian (`tests/unit/test_colab_cli_batch.py`, `tests/unit/test_v3_pipeline.py`):** tambah `test_cli_retry_md5_cache_skip_filters_and_uv_setup` dan `test_render_episode_auto_invalidates_when_id_srt_newer` (**127 passed**).

## v3.7 (2026-12-19)

Optimalisasi kualitas/ukuran render NVENC, sinkronisasi timestamp karakter `fa-zh`, serta pengetatan filter kebocoran ASR & OCR lintas judul:
- **Sweet-Spot Kualitas & Ukuran NVENC (`profiles.yaml`, `cell_01_config.py`, `cell_07_render.py`):**
  - Naikkan preset `NVENC_PRESET="p5"`, `CQ=31` (HEVC) / `27` (H.264), `NVENC_MAXRATE_FACTOR=2.0`, `NVENC_MIN_MAXRATE=1_200_000`, serta aktifkan `-spatial-aq 1 -aq-strength 8 -rc-lookahead 20 -bf 3 -b_ref_mode middle` (`-temporal-aq 1` khusus `h264_nvenc` agar aman di GPU T4 Turing).
  - Verifikasi Episode 001 Colab T4: ukuran `21.26 MB` (tepat `2.00x` source `10.61 MB`), PSNR `47.16 dB` avg / `33.47 dB` min (vs lama `43.07` / `30.19 dB`), SSIM `0.9919`, tanpa macroblocking di frame transisi.
- **Forced Alignment `funasr/fa-zh` & Filter Kebocoran ASR (`shared/funasr_verify.py`):**
  - Bump ke `paraformer-zh-v5`: tambah `_get_fa_model()` & `_align_funasr_timestamps()` (`funasr/fa-zh`) untuk menghasilkan timestamp karakter 10ms saat `paraformer-zh` tidak mengembalikan `timestamp`/`sentence_info`, hilangkan syarat `_cjk_count > max_chars` di `_parse_funasr_result()`, turunkan `pause_split_s=0.45`, dan kembalikan `fsmn-vad` natural (`pad_s=0.06`, `merge_gap_s=0.25`) agar kalimat panjang & lirik BGM utuh.
  - Tambah `for_gap=True` di `_is_valid_asr_segment()`: tolak 1-char tunggal, pasangan lemah (`_WEAK_SHORT_CHARS`), pengulangan identik (`我我`), fragmen 2-char `< 0.55s` atau `> 2.5s`, serta loop halusinasi `_PHRASE_REPEAT_RE` (`>= 4x`).
- **Filter Perangkat/UI Latin & Padding ROI (`shared/multisub.py`, `shared/roi_probe.py`):**
  - Tambah `_LATIN_DEVICE_UI_RE` di `is_latin_ocr_noise()` untuk menyaring teks bezel/UI seperti `MacBook Pro` / `iPhone 15 Pro` tanpa mengganggu dialog Inggris valid, serta lebarkan tipis `pad_top = min(0.055, 1.15 * med_h_val)` di `auto_probe_roi`.
- **Pengujian (`tests/unit/test_plan_features.py`, `tests/unit/test_v3_pipeline.py`):** tambah `test_funasr_v5_short_token_timing_and_leak_filters` & `test_funasr_fa_zh_alignment_splits_merged_utterance` (**125 passed**).

## v3.6 (2026-12-18)

Peningkatan akurasi transkripsi & terjemahan celah suara tanpa hardsub (`paraformer-zh-v4` + `[ASR]` contextual translate):
- **Explicit VAD Slicing & Noise Filter (`shared/funasr_verify.py`):**
  - Tambah `_get_vad_model()` dan `_extract_vad_speech_intervals()` (`fsmn-vad` memotong interval bicara presisi per celah OCR: merge jeda `< 0.25s`, padding `0.06s`, min `0.30s`) serta aktifkan `sentence_timestamp=True` di `_generate_funasr()`, menghilangkan cue melar belasan detik dan jeda kosong di tengah kalimat.
  - Perketat `_COMMON_SINGLE_DIALOG` (hapus pronoun tunggal `我/你/他/她/这/那/谁/哪/啥`) dan tambah filter pengulangan senandung/SFX (`_REPETITIVE_SFX_RE`, `_FILLER_CHARS`), serta perluas `build_funasr_hotwords()` ke `names` + `terms` + `characters[].zh`.
  - Pertahankan `funasr/paraformer-zh` (`hub="hf"`) sebagai model utama setelah verifikasi bahwa `funasr/SeACo-Paraformer-large` di Hugging Face belum berisi bobot dan mirror ModelScope macet di Colab US.
- **Koreksi Homofon & Drop Lirik BGM (`shared/drama_context.py`, `cell_06_translate.py`):**
  - Tambah kamus slang duanju lintas judul (`有车`, `无删减番外`, `精神食粮`, `老登`, `建模`) serta blok instruksi `ATURAN BARIS [ASR]` di `build_translate_system_prompt()` (koreksi homofon kontekstual + `[DROP]` khusus lirik OST/BGM dengan pagar pengaman dialog puitis kolosal).
  - Tandai segmen `source="funasr-gap"` dengan prefix `[ASR] ` saat dikirim ke LLM (baik mode `episode` maupun legacy), bersihkan tag `[ASR]` di `_clean_id()` dan sebelum `is_drop_translation()`, serta izinkan drop 1-vote khusus baris `funasr-gap`.
- **Pengujian (`tests/unit/test_v3_pipeline.py`):** tambah `test_funasr_v4_hotwords_vad_noise_and_asr_translate_tag` (`121 passed`) dan verifikasi live 5 episode di Colab T4 (`Menyembunyikan Permen Bintang` ep 001–005).

## v3.5 (2026-12-15)

Penyempurnaan lanjutan V3.4 dan V3.5 untuk ketahanan metadata, akurasi terjemahan/OCR pada drama nyata, kecepatan render paralel, serta pemulihan episode gagal:
- **V3.5 — Metadata Lokal, Provider Order, Render Paralel & Retry Cell:**
  - **Metadata Lokal & Anti-Pinyin (`shared/drama_context.py`, `cell_02c_calibrate.py`):** parser `parse_drama_json()` dan `parse_drama_txt()` + cek kelengkapan jumlah episode terhadap metadata; filter `_is_raw_pinyin_term()` dan `_COMMON_NON_NAME_WORDS` pada `merge_auto_glossary()`.
  - **Rantai Translate (`cell_01_config.py`, `cell_06_translate.py`, `cell_02_preflight.py`):** tambah `TRANSLATE_PROVIDER="auto"` (prioritas baru **Gemini** `gemini-3.6-flash` → `flash-lite-latest` → `3.1-flash-lite`, rotasi multi-key `GEMINI_API_KEY_2..10` / `GEMINI_API_KEYS` → **Cloudflare** `@cf/mistralai/mistral-small-3.1-24b-instruct` → `@cf/meta/llama-3.3-70b-instruct-fp8-fast`), `LLAMA_CHUNK=25`, `TRANSLATE_TIMEOUT=60`, `TRANSLATE_WORKERS=2`, `TIPROUTER_ENABLED=False` default, fast-skip 429 harian (`PerDay`) + cooldown 5xx, fix shift-guard 2 nama di 1 baris, aturan gaya standar & strip markdown `_clean_id`, auto-skip model HTTP 400/404 sisa sesi, serta pembersihan otomatis `*_review.json` lama saat episode sukses.
  - **Cell Retry Episode Gagal (`cell_07b_retry_failed.py`, `build_colab_nb.py`):** notebook menjadi **19 cell** (9 tahap) dengan cell khusus mendeteksi dan mengulang hanya episode yang OCR/translate/render-nya gagal atau belum lengkap.
  - **Render Paralel & OCR Threading (`cell_07_render.py`, `cell_04_ocr.py`, `profiles.yaml`):** `RENDER_WORKERS` (`2` Colab/PC, `3` Kaggle), `NVENC_PRESET="p3"`, `NVENC_HWACCEL=True`, `NVENC_MAXRATE_FACTOR=1.35`, `NVENC_MIN_MAXRATE=550_000`, single `probe()` per episode, `OCR_HWACCEL=True`, reader thread `queue.Queue` di pipe FFmpeg OCR, `_is_phone_ui_noise()`, dan auto-rotate `log-colab.txt` saat `BASE_OUT_DIR` berubah (`cell_01c_debug_log.py`).
  - **Perapian Repo & Sinkronisasi Docs:** hapus direktori kosong `glossary/` dan `tests/fixtures/`, hapus shim lama `notebook/src/qa_density.py`, perbaiki isolasi env `test_v02_upgrades.py`, dan sinkronkan seluruh dokumentasi ke V3.5.
  - **Auto-Deteksi Series, Lifecycle 3-Bucket & Dropdown Cell 2 (`shared/series_sync.py`, `cell_01_config.py`, Cell 3–9):** deteksi otomatis folder series di `input/` (1–2 level di Kaggle), klasifikasi status `WAITING` / `ON-PROGRESS` / `DONE` berbasis artefak output vs seluruh video input, sinkronisasi otomatis & tombol *Sync & Refresh* (`input/{WAITING,ON-PROGRESS,DONE}` & `output/{ON-PROGRESS,DONE}`; Kaggle sync sisi output saja), dropdown interaktif dengan filter status di output Cell 2, placeholder `-- Pilih Series --` dengan guard di Cell 3–9, serta transisi otomatis `WAITING -> ON-PROGRESS -> DONE`.
  - **Interactive ROI & Frame Calibrator di Cell 3 (`shared/roi_probe.py`, `cell_02c_calibrate.py`):** widget interaktif untuk ganti episode & frame (`Prev -5s`, `Next +5s`, `Acak Frame`, slider detik), ubah posisi ROI lewat ketik angka atau slider 2-arah (`x0/y0/x1/y1`), tombol *Terapkan & Kunci ROI*, *Auto-Probe Ulang* (`unlock_and_reprobe_roi`), dan *Reset WIDE_ROI* yang langsung mengunci `roi_locked=True` di `drama_context.yaml`.
- **V3.4 — Alignment Guard, Noise Filter Lanjutan & Outlier Merge:**
  - Tambah `detect_batch_alignment_shift()` (`shared/multisub.py`) untuk menolak batch LLM yang bergeser antarbaris (sambil mengizinkan split frasa D-M valid) dan turunkan `TRANSLATE_BISECT_MIN=10`.
  - Perkuat filter OCR: horizontal gap split di `cluster_frame_detections`, strip plat/serial/badge di `clean_dialog_ocr_text`, penyempurnaan `is_latin_ocr_noise`, drop segmen outro tinggi berlebih di `classify_episode_tracks`, balanced 2-line `_wrap_text` + toleransi float `1e-6` (`shared/validate.py`), inspeksi rekursif `_inspect_rapidocr_providers`, `_LOG_LOCK` thread-safe di `dlog()`, serta normalisasi *outlier-only* sebelum concat di `cell_09_merge_vid.py`.

## v3.3 (2026-12-05)

Evolusi arsitektur V3 (V3.0 → V3.1 → V3.2 → V3.3) menuju *pure OCR* berkecepatan tinggi, kalibrasi ROI otomatis, dan terjemahan kontekstual per episode:
- **V3.3 — Deteksi OCR & Filter Noise Latin:** tambah parameter RapidOCR `"Det.limit_type": "max"` dan `"Det.limit_side_len": 960` di `cell_04_ocr.py` dan `cell_02c_calibrate.py` + `ocr_fingerprint()["det_limit"] = "max:960"`, serta penyempurnaan `is_latin_ocr_noise()` untuk unit/angka valid vs noise huruf besar acak (`ANN XAS`, dll.).
- **V3.2 — Dedupe Sekuensial & Diagnostik ONNX:** hapus *coarse-stride* skipping (`OCR_COARSE_STRIDE=1`), aktifkan diagnostik `evals`/`det_s`/`rec_s` + inspeksi provider ONNX (`_inspect_rapidocr_providers`), dan atur `LLAMA_CHUNK=60`.
- **V3.1 — Pengetatan ROI & Kualitas Teks:** rapatkan padding atas `auto_probe_roi` (`pad_top = min(0.04, 0.75 * med_h)`), dedupe *overlap* CJK horizontal, filter `is_flash_gibberish()` & 1-karakter non-dialog di `classify_episode_tracks`, serta aturan spasi Pinyin + pre-filter baris 1-frame noise pada `auto_glossary`.
- **V3.0 — Pipeline Pure OCR & Translate Kontekstual:**
  - `auto_probe_roi` (`shared/roi_probe.py`) + cell kalibrasi (`cell_02c_calibrate.py`) + `roi_preview.jpg` + `roi_locked` + *auto-fallback* ke `WIDE_ROI` jika `dur > 45s` dan segmen `< 3`.
  - `ocr_chunk_v3`: native FFmpeg crop, `FPS=2.5`, `UPSCALE=1`, `TEXT_GATE=False`, *frame dedupe* `1.8`, `track_chunk_clusters_v3` (*fuzzy matching* `>= 0.85` + *majority voting*), dan paralel 2x T4 di Kaggle (`OCR_WORKERS=2`).
  - `WHISPER_ENABLED=False` secara default (ditambah opsi opt-in `verify_episode_funasr` di `shared/funasr_verify.py`).
  - Translate per episode utuh (`TRANSLATE_MODE="episode"`, `TRANSLATE_EPISODE_CHUNK=80`, `TRANSLATE_CONTEXT_LINES=4`), Auto-Glossary (`build_auto_glossary_prompt` / `merge_auto_glossary`), dan *non-blocking error handling* (`TRANSLATE_ON_ERR="continue"`, `*_review.json`, `FAILED_EPISODES`).
  - Notebook disederhanakan menjadi 15 cell (`colab-suba-hardsub-v3.ipynb` & `kaggle-suba-hardsub-v3.ipynb`).
- **Rapikan Repo & Docs (V3.3):** hapus notebook V2 dan dokumen MVP/sprint lama yang usang, perbarui seluruh dokumentasi (`README.md`, `docs/PRD.md`, `docs/TECHNICAL-SPEC.md`, `docs/GUIDE-KAGGLE.md`, `docs/GUIDE-LOCAL.md`, `docs/adr/005-v3-pure-ocr-dan-auto-roi.md`), dan bersihkan komentar/docstring non-directive.

## v0.1.0 (2026-12-01)

Rilis publik pertama (`perbaikan-log-nyata` → `main`), mencakup Fase A–G dan Sprint Penutup:
- **Fase A–B (Fondasi & Logging):** kredensial dipindah ke Colab Secrets, `dlog()` menulis log bersih ke Drive tanpa spam stdout/ANSI.
- **Fase C (Translate & QA):** glosarium YAML (`glossary/default.yaml`), skip Gemini sekali tanpa key, cooldown 429 (`60` dtk, `3x` beruntun), penolak Mandarin bocor, laporan kepadatan & `_review_*.json`.
- **Fase D–E (Preflight, Performa & Render):** guard CUDA/disk/key preflight, extract tanpa PNG, `TEXT_GATE` + dedupe + paralel OCR/Whisper, output `1080x1920` `hevc_nvenc -preset p5 -cq 28` (Colab) / `libx264 CRF 26` (lokal).
- **Fase F–G & Sprint Penutup (S1–S5):** refactor modul `notebook/src/shared/*`, CI GitHub Actions hijau (`build_colab_nb.py --check`, `requirements-ci.txt`), pemisahan timer `rescan`+`fusi`, filter noise non-Mandarin pendek (`PASSTHROUGH_MIN_LEN=5`), `tools/check_render.py`, `SECURITY.md`, fixture `tests/fixtures/sample_zh.mp4`.
- **Hasil ukur Colab T4 (`docs/PERFORMANCE.md`):** Extract `274,5 → 1,3 dtk`; paralel OCR+Whisper+Rescan `1.353,7 dtk` (`55,0 dtk/mnt`, `rescan 420,1 dtk`) vs berurutan `58,0 dtk/mnt` (`Whisper GPU` murni `8,6 dtk/mnt`); total wall `1.915,4 dtk` (10 ep, `1,30x` realtime); ASR dibuang `37/586` (`6,3%`) + `19` noise pendek dibuang; render HEVC Ep 1 `21,6 MB` (`3,8x` source), merged `254,8 MB`.

## 2026-11-30

- **Progress dynamic + log detail pindah ke file (feedback operator 30 Nov:
  bar tqdm sudah terlihat di extract dan OCR, tapi log text per baris masih
  membanjiri output cell; tanpa VM run — operator tes sendiri di Colab)**:
  1. **Tampilan notebook = bar + 1 ringkasan**: tiap cell stage kini hanya
     punya SATU `print` (ringkasan akhir, diperkaya hitungan + waktu:
     extract "`N` episode, `X` dtk", OCR "`N` episode, `M` segmen,
     `X` dtk", Whisper/translate "`N` diproses, `M` dilewati, `X` dtk",
     render "`N` dirender, `M` dilewati, `X` menit"). Semua `print`
     per episode / per chunk / per item diganti `dlog()` — termasuk
     progress ffmpeg per 10% di render dan log per rung di translate.
  2. **Bar live via `set_postfix_str`**: loop episode memakai objek bar
     (`_ext_bar`, `_ocr_bar`, dst.) yang diteruskan ke fungsi per episode
     (`bar=...`, opsional — Gradio dan tes tetap jalan tanpa bar);
     postfix di-update tiap iterasi: extract (chunk, frame, detik), OCR
     (chunk, segmen, detik), Whisper (segmen ASR, durasi ASR maks),
     translate (rung, tersimpan/total), render (persen ffmpeg, detik,
     lalu MB saat selesai).
  3. **`dlog(msg)` baru di cell debug log 3c** (`nb_new_debug_log.py`):
     menulis langsung ke handle file yang sama dengan tee (strip ANSI,
     flush per baris), tanpa menulis ke stdout — isi baris detail SAMA
     persis seperti print lama, hanya medianya yang berubah. Fail-soft
     kalau tee tidak aktif; tiap cell stage membawa fallback no-op
     (`if "dlog" not in globals()`) supaya tetap bisa jalan sendiri /
     dieksekusi terisolasi di test suite. `tqdm.write()` TIDAK dipakai
     (tetap print ke stdout). Logika skip/fingerprint tidak berubah.
  4. **Lokal (paritas)**: `StreamHandler` terminal di-set level WARNING —
     detail `log.info` per-item hanya masuk `log.txt`; terminal hanya
     menampilkan bar `[episode]` (postfix live per stage + persen ffmpeg)
     + ringkasan per episode (di-`print`) + ringkasan akhir.
  5. **Temuan kenapa bar Whisper/translate/render tidak terlihat operator**:
     bar kelima stage ADA di kode dan jalan (log run 30 Nov membuktikan
     Whisper 10 skip + 5 proses, translate 100% llama, render 5 episode)
     — tapi bar hanya maju per episode, tanpa update di dalam episode.
     Saat 10/15 episode ke-skip instan, bar melompat ke 10/15 lalu tampak
     diam bermenit-menit (satu episode Whisper/render makan 30–60+ dtk);
     widget bar menempel di ATAS output cell sementara ratusan baris print
     mengalir di bawahnya, di luar viewport. Batch ini memperbaikinya
     dengan postfix live + print per-item pindah ke file.
  - Tes: `tests/test_render.py` + `tests/test_notebook_cells.py` exit 0
    (marker baru: CELL EXTRACT DLOG OK, CELL TRANSLATE DLOG OK, CELL DLOG
    OK, LOCAL LOGGING TERMINAL OK; coverage build: tiap cell stage tepat
    1 print + `dlog` + `set_postfix_str`, tanpa `tqdm.write`; `dlog`
    menulis ke file bukan ke stdout, fail-soft tanpa tee). Notebook tetap
    Colab 28 cell, Kaggle 27 cell (tanpa cell baru). **Belum teruji di
    Colab**: bar live + output cell yang bersih — verifikasi di Colab
    (operator).

- **Loading bar tqdm + log bersih + skip extract (disetujui operator
  \"Oke kerjakan pakai tqdm dan skip extract juga sekalian\", 00:35 WIB;
  tanpa VM run — operator tes sendiri di Colab)**:
  1. **Loading bar tqdm** (notebook + lokal, paritas): satu bar per stage
     (extract, OCR, Whisper, translate, render) membungkus loop episode,
     `desc` + `total` = jumlah episode, via `from tqdm.auto import tqdm`
     — di Colab memilih widget notebook (tidak menulis ke stdout, tidak
     mengotori log), di terminal memilih tqdm standar (stderr). `tqdm`
     ditambah ke install cell (colab + kaggle) dan
     `requirements-local.txt`; lokal juga memakai bar `[episode]` di loop
     utama. `print()` log detail tetap apa adanya.
  2. **Log bersih**: (a) logger RapidOCR (`"RapidOCR"`) di-set level
     ERROR di `get_engine()` notebook (`nb_new_ocr.py`) dan lokal — INFO
     + WARNING `"text detection result is empty"` hilang (594 dari 973
     baris log 10 episode), error asli tetap tampil. **Jebakan yang
     ditemukan saat tes**: silence HARUS dipanggil SETELAH konstruksi
     engine — `RapidOCR.__init__` 3.x (main.py:46) memanggil
     `logger.setLevel()` dari `config.yaml` (`log_level: "info"`)
     sehingga silence sebelum konstruksi ditimpa. 1.2.3 lokal tidak
     memakai logger ini (pakai `print_verbose`, default off). (b) tee
     debug log (`nb_new_debug_log.py`) men-strip kode ANSI (regex CSI)
     sebelum menulis ke file — log plain text murni; tampilan notebook
     tetap menerima teks asli.
  3. **Skip extract metode A** (notebook + lokal, paritas): per episode,
     kalau `*_ocr.json` ADA dan fusi Whisper ADA dan fingerprint keduanya
     cocok → extract dilewati (`[extract] N/M <ep>: skip (ocr+whisper
     ada, config sama)`); kalau hanya satu yang ada / fingerprint tidak
     cocok / json rusak → extract seperti biasa. Memakai ulang mesin cek
     fingerprint skip OCR dan skip Whisper. Cell extract membawa duplikat
     kedua fingerprint (cell jalan sebelum OCR/Whisper); tes suite
     memeriksa duplikat tetap sama persis dengan aslinya. Lokal:
     `process_episode` melog baris yang sama saat `need_ocr` dan
     `need_whisper` sama-sama False. Hapus file hasil → extract normal
     (force/re-run tetap jalan).
  - Tes: `tests/test_render.py` + `tests/test_notebook_cells.py` exit 0
    (marker baru: CELL EXTRACT SKIP OK, CELL OCR SILENCE OK, CELL
    EXTRACT WHISPER FP OK, CELL DEBUG LOG ANSI OK, LOCAL EXTRACT SKIP
    OK; coverage build: 5 cell stage pakai tqdm, tqdm di install cell,
    strip ANSI, skip extract). Notebook tetap Colab 28 cell, Kaggle 27
    cell (bar masuk ke dalam cell stage yang sudah ada, tanpa cell baru).
    **Belum teruji di Colab**: bar per stage, log tanpa warning RapidOCR
    dan tanpa ANSI, extract ter-skip untuk episode yang sudah lengkap —
    verifikasi di Colab (operator).

## 2026-11-29

- **Batch 4 perubahan + cell debug log (disetujui operator "Kerjakan sekarang",
  18:05 WIB; VM run dibatalkan atas permintaan operator 18:08 WIB — dia tes
  sendiri di Colab)**:
  1. **Transcribe per interval VAD** (notebook + lokal, paritas):
     `vad_filter=True` DIGANTI `vad_mode: "per-chunk"` di
     `_whisper_fingerprint()` — interval speech dihitung
     `get_speech_timestamps` (default internal faster-whisper 1.2.1),
     tiap interval diiris + di-transcribe terpisah (`vad_filter=False`) +
     offset timestamp. Alasan: `vad_filter=True` menggabung chunk tanpa
     jeda sebelum decode dan membentuk segmen monster 24 dtk (run 4);
     tuning VAD (threshold/min_silence/max_speech) terbukti tidak
     memperbaiki. Eksperimen VM 2026-11-29 (small, CPU int8): 38 interval
     → 37 segmen, maks 2,1 dtk, 0 >10 dtk, 0 tumpang tindih. Temperature
     `[0.0, 0.2, 0.4]`, `no_speech_max` 0.5, `drop_repeat_asr` 3,
     `drop_failed_asr` 1, credit filter, chunking 600 dtk tetap.
     Fingerprint berubah → transcribe ulang penuh.
  2. **Model Colab kembali large-v3-turbo beam 5** (`profiles.yaml`
     profil `colab` saja; `pc` + `kaggle` tetap small beam 1).
     Fingerprint berubah → transcribe ulang penuh di Colab.
  3. **fps OCR 0.5 → 1.0** (`profiles.yaml` colab/kaggle/pc; vm/instabox
     tetap 0.5). Alasan: akurasi OCR diprioritaskan di atas waktu proses
     (keputusan operator). Fingerprint OCR berubah → OCR ulang penuh.
  4. **Unduh model via Xet, BUKAN hf_transfer**: `hf_transfer` SUDAH
     deprecated di huggingface_hub 2.x — terverifikasi di venv 2026-11-29
     (huggingface_hub 2.5.0: `HF_HUB_ENABLE_HF_TRANSFER` hanya memunculkan
     FutureWarning, tidak mempercepat; `hf-xet` sudah jadi dependensi
     huggingface_hub 2.x). Implementasi: paket `hf-xet` di install cell
     (colab + kaggle) + `HF_XET_HIGH_PERFORMANCE=1` sebelum import
     faster-whisper pertama kali (install cell + `_get_model` notebook dan
     lokal; lokal: `requirements-local.txt`). Sumber tetap Hugging Face,
     cache tetap disk lokal; kalau repo belum Xet-backed, unduhan jatuh ke
     jalur biasa. Instruksi awal menyebut hf_transfer, diganti Xet sesuai
     kata operator "hf_transfer atau yg paling cepat dan optimal".
  5. **Cell debug log 3c** (`notebook/src/nb_new_debug_log.py`, colab +
     kaggle): tee Python-level `sys.stdout`/`sys.stderr` →
     `BASE_OUT_DIR/log-colab.txt` (Colab:
     `/content/drive/MyDrive/duanju/suba_hardsub/log-colab.txt`); dijalankan
     setelah validator 3b, sebelum stage cells. Append + header sesi
     bertimestamp, flush tiap baris, idempotent (re-run tidak menumpuk
     tee), fail-soft (Drive belum di-mount → peringatan, pipeline lanjut),
     `stop_debug_log()` untuk berhenti. Batasan: tidak menangkap output
     mentah subprocess di level file-descriptor. Notebook kini Colab 28
     cell, Kaggle 27 cell.
  - Tes: `tests/test_render.py` + `tests/test_notebook_cells.py` exit 0
    (marker baru: LOCAL/CELL PER-CHUNK VAD OK, CELL DEBUG LOG OK;
    coverage fps 1.0, fingerprint `vad_mode`, model colab large-turbo,
    urutan cell debug). **Belum teruji di Colab**: per-chunk VAD +
    temperature fallback, fps 1.0 + large-turbo, Xet download, cell debug
    log — verifikasi ep 1 di Colab (operator).

- **Perbaikan 6 paket pasca-run 3 (disetujui operator, dieksekusi + dites + push
  hari yang sama)**:
  1. **Log translate jujur** (notebook + lokal, paritas): log per-rung kini
     mencetak jumlah yang benar-benar tersimpan + sisa baris; kasus
     "llama 35/35" palsu (stats akhir llama=0) kini terbaca
     "tersimpan 0/35 (sisa 35)".
  2. **Extract Colab ke JPG**: frame `f_%06d.jpg` (`-q:v 2`, dulu PNG);
     glob OCR ikut JPG; manifest tambah `"fmt": "jpg"` + skip-check
     (chunk PNG lama di-extract ulang). Ukur VM: 79 frame PNG 42,5 dtk /
     53 MB vs JPG 22,6 dtk / 6,4 MB. Lokal tidak kena (decode in-memory).
  3. **Profil PC disamakan ke Colab** (`profiles.yaml`): min_conf 0.65→0.55,
     ROI 0.62→0.55, upscale 2→3; fps 0.5 + Whisper small beam 1 tetap.
     Fingerprint OCR berubah → run lokal berikutnya OCR ulang penuh.
  4. **Segmen ASR gagal re-scan dibuang**: `rescan_misses` return 3-tuple
     `(fused, stats, dropped)`; yang gagal masuk `<stem>_review_asr.json`
     (`reason: "asr_rescan_failed"`); fingerprint tambah
     `"drop_failed_asr": 1`. Proyeksi ep 1: Colab 41→~35, lokal 36→~30
     segmen.
  5. **VAD + temperature fallback + filter ASR**: `vad_filter=True`,
     temperature `[0.0, 0.2, 0.4]`, `no_speech_prob` disimpan dan `> 0.5`
     dibuang (`NO_SPEECH_MAX`), rangkaian teks ASR sama >=3x berturut-turut
     dibuang kecuali yang pertama (`DROP_REPEAT_ASR=3`, helper
     `drop_repeat_asr()`); semua ikut fingerprint. **VAD + temperature
     fallback belum teruji di audio duanju** — verifikasi di Colab (operator).
  6. **Timing OCR dipertahankan saat konflik**: fusi menghitung konflik
     dulu; bila konflik (similarity < 0.5), start/end OCR tidak digeser ke
     word timestamp Whisper; tanpa konflik geseran seperti dulu.
  - Tes: `tests/test_render.py` + `tests/test_notebook_cells.py` diperbarui
    (rescan 3-tuple, fuse konflik, fingerprint baru, drop-repeat,
    no-speech) — keduanya exit 0. Notebook: Colab 27 cell, Kaggle 26 cell.
  - Koreksi saat integrasi: helper `drop_repeat_asr` awalnya menyimpan 2
    kemunculan pertama (bukan 1) — ditulis ulang berbasis grup sebelum tes
    (tes repo sudah mengassert perilaku "simpan pertama saja").

- **Verdict 5 paket (disetujui operator 08:52 WIB, dieksekusi + dites + push
  hari yang sama)**:
  1. **Rantai translate free-first** (notebook + lokal, paritas penuh):
     llama-3.3-70b (Cloudflare, gratis) → gemini-3.5-flash-lite →
     gemini-3.1-flash-lite → gemini-flash-lite-latest (Google, gratis) →
     step-3.7-flash (TipRouter, berbayar) → daftar review. Satu request per
     episode, cap 300 baris (teruji 300/300 di ketiga model); retry sekali
     setelah 8 dtk (503/500/timeout); 429 = provider down sisa sesi;
     NAME_OVERRIDES sebelum translate (juga memperbaiki bug lokal "Plague");
     mapping posisional + validasi jumlah; max_tokens llama 4096. Key dari
     Colab Secrets / env: CF_API_TOKEN, GEMINI_API_KEY, TIPROUTER_API_KEY.
     `TIPROUTER_BATCH=8` / `auto` dihapus dari rantai.
  2. **Render 1080p**: `OUTPUT_720P` False (notebook + lokal); NVENC
     h264 → HEVC CQ 28; crf default 23 → 26 (`profiles.yaml`); CRF notebook
     kini ikut `profiles.yaml`.
  3. **Copy episode ke /content**: cell Extract baru — episode di-copy ke
     disk lokal dulu (Drive FUSE lambat: 35,1 dtk vs 0,8 dtk), frame PNG
     per chunk + manifest resume; cell OCR tinggal baca frame.
  4. **Sederhanakan notebook**: cell 3c Tuning OCR (ipywidgets) dihapus
     (`nb_new_tune.py` + entrinya di build script); urutan dirapikan
     (mount → install → config → validator → extract → OCR → Whisper →
     translate → render → merge SRT → merge video); fungsi per-episode
     (`extract_episode`/`ocr_episode`/`whisper_episode`/`translate_episode`/
     `render_episode`) + `apply_notebook_profile()` untuk ganti profil dari
     GUI. Notebook: Colab 27 cell, Kaggle 26 cell.
  5. **GUI Gradio**: cell 10 notebook (`nb_new_gradio.py`) + `gradio_app.py`
     standalone PC lokal; panggil fungsi inti yang sudah ada (bukan
     pipeline kedua); `share=False`; job panjang di thread background +
     queue + progress per tahap; profil + blur bisa dipilih; tanpa pilihan
     translate; preview + unduh SRT ID dan MP4 hardsub. `gradio==6.32.0`
     di install cell (ganti `ipywidgets`). Smoke test VM: `gradio_app.py`
     launch, GET / 200, API merespons; cell notebook membentuk `gr.Blocks`
     tanpa launch. **Belum dites di Colab Python 3.13 + T4.**
  - Tes: `tests/test_notebook_cells.py` (BLUR_MODE pc `static` → `none`,
    tes extract/chain/chunk-300/429/retry/U+202F/Gradio baru) dan
    `tests/test_render.py` (rantai baru, OUTPUT_720P default, HEVC)
    **lolos semua**.
  - Catatan: snapshot push tidak bisa menghapus file — `nb_new_tune.py`
    masih ada di GitHub dan harus dihapus manual (web UI / push dari PC).
    Entri cache basi `"瘟疫": "Plague"` di PC lokal
    (`work/cache/translate_cache.json`) harus dihapus manual. Render ulang
    tidak terjadi kalau hardsub sudah ada (hapus MP4 lama dulu untuk
    render ulang dengan blur baru).
- **Translate lokal disamakan dengan Colab (TipRouter-only)**: jalur gratis
  DeepL → Google → MyMemory dan LLM lama dihapus dari `local_pipeline.py`.
  Sekarang `tiprouter_translate` → `step-3.7-flash` (batch 8) → `auto`
  (batch 8) → `auto` per baris, endpoint `api.ciprouter.com`, timeout 120 dtk,
  dengan prompt sistem yang identik dengan `nb_new_translate.py` (termasuk
  override nama). Cache `work/cache/translate_cache.json` +
  `translate_cache_prov.json` tetap dipakai; baris yang gagal di ketiga rung
  masuk `*_review.json` dan episode berhenti — tidak ada baris Mandarin di
  SRT ID. `TIPROUTER_API_KEY` kini **wajib**; `DEEPL_API_KEY` tidak dipakai lagi.
  Run 2026-11-29 06:51: 35 batch step, 1 batch kena 504 lalu 8 baris
  diselesaikan `auto`, hasil 37/37 segmen, gagal=0.
- **Blur profil `pc` jadi `none`**: `profiles.yaml` memakai `blur_mode: none`
  (sama dengan Colab V0), sub Indonesia di bawah video (`margin_v` =
  6% tinggi = 115 px di 1920), CRF 26. `static`/`dynamic` tetap bisa dipilih
  lewat `--blur`.
- **Re-scan tanpa PNG**: `rescan_misses()` memakai `grab_frame()` (frame RGB
  dari pipe ffmpeg) — tidak lagi menulis PNG sementara, dan tidak ada lagi
  traceback `load_crop()` karena tipe argumen.
- Tes `tests/test_render.py` disesuaikan: stub translate = `tiprouter_translate`,
  label `TRANSLATE OK / FALLBACK / FAIL / PASSTHROUGH / NAME OVERRIDE / CLEAN`.

## 2026-11-28

- **Posisi sub Indo mode V0 pindah ke bawah video**: rumus `margin_v`
  lama menaruh sub Indo di tengah band Mandarin — benar untuk mode blur
  (blur menutupi teks aslinya), tapi di V0 teks Mandarin tetap terlihat
  sehingga sub menimpanya (ep 1: margin_v=602 menimpa band 0.63–0.718,
  terbukti di frame t=1 dtk). Sekarang mode `none` pakai
  `margin_v = vh*0.06` (y ~0,92, area subtitle umum); mode blur tetap
  di tengah band. Helper baru `subtitle_margin_v` (notebook + lokal),
  dites unit + render nyata (cek MarginV di file .ass).
- **Kartu kredit dibuang + homofon nama**: segmen `字幕by索兰娅` (kartu
  kredit, bukan dialog) ikut jadi subtitle "Subtitel oleh Solanya" di
  ep 1 — sekarang dibuang di `normalize_segments` (semua salinan:
  validate + fallback render/translate + lokal) dan ikut fingerprint
  Whisper (`credit_filter`) supaya episode lama ikut dibersihkan saat
  re-run. `瘟疫` (Whisper salah dengar `温薏`) ditambah ke
  `NAME_OVERRIDES` jadi `Wen Yi` (sebelumnya "Wabah penyakit").
- **Install: onnxruntime-gpu dipasang terakhir** (notebook Colab):
  faster-whisper menarik `onnxruntime` CPU dan pip memasangnya
  belakangan sehingga menimpa file GPU — kedua paket 1.32.0 terpasang
  tapi CUDA EP tidak terdaftar (ditemukan operator di T4, 2026-11-28).
  Sekarang `onnxruntime-gpu` dipasang ulang paksa di akhir
  (`--force-reinstall --no-deps`), plus assert CUDA EP di cell install
  supaya gagal cepat. Varian Kaggle sudah memasang ORT di langkah
  terpisah, tidak berubah.
- **Batch 20–30 episode per sesi Colab** (pola pakai, bukan kode):
  `MAX_EPISODES` default 200 hanya batas atas; sesi gratis punya batas
  waktu/GPU, jadi bagi job besar jadi beberapa sesi. Checkpoint per
  episode + fingerprint membuat resume aman.
- **Re-scan target di sekitar titik Whisper** (lokal + notebook):
  segmen Whisper-only (suara ada, OCR tidak menemukan teks) di-OCR ulang
  dengan sampling rapat 0,25 dtk (interval ±0,2 dtk) + upscale 4. Segmen
  yang pulih jadi source=`ocr-rescan` (teks dari OCR, timing dari
  Whisper); yang tidak pulih tetap `asr`, tidak ada yang hilang. Kasus
  nyata: 睡了 (2 karakter kecil, ~5,5 dtk) dan 干杯 (transisi 55 dtk)
  lolos dari sampling 0,5 fps. Parameter ikut fingerprint Whisper, jadi
  ganti setting = fusi diulang. Kalau cell OCR belum jalan di sesi
  notebook yang sama, re-scan dilewati dengan pesan.
- **NVENC preset p6 → p5** (lokal + notebook): selangkah lebih lambat dari
  p6, kualitas sedikit lebih baik di T4.
- **Output 720p** (lokal + notebook): video di-scale ke sisi panjang 1280
  (1080x1920 → 720x1280, 1920x1080 → 1280x720) setelah subtitle dibakar —
  proporsi teks tetap. Video yang sudah ≤720p tidak di-scale. Matikan
  dengan `OUTPUT_720P = False`.
- **Name overrides sebelum translate** (lokal + notebook): 温薏 → Wen Yi,
  韩沐宸 → Han Muchen, 闺蜜 → sahabat — diterapkan di dalam fungsi
  translate (`tiprouter_translate` / `llm_translate`) supaya semua jalur
  kena; teks asli (`text_zh`) dan cache tidak diubah.
- **OCR 0,5 fps + Whisper small beam 1** (colab/kaggle, masih tes): ganti
  profil colab/kaggle dari 1 fps + large-v3-turbo beam 5. Perkiraan hemat
  ~60 dtk OCR + ~10-15 dtk Whisper per episode; risiko hilang ~7 baris
  (fusi Whisper menambal timing kasar). Keputusan akhir setelah tes
  episode 1 di Colab (bandingkan jumlah segmen + waktu vs run 1 fps:
  OCR 118,8 dtk, 43 segmen).
- **Blur `none` (V0) jadi default** (lokal + notebook): `build_blur`
  mengembalikan `(None, None)` untuk mode ini dan render langsung
  membakar subtitle tanpa blur. `--blur` lokal sekarang menerima
  `static` / `dynamic` / `none`. Default di `profiles.yaml`,
  `nb_new_config.py`, dan `local_pipeline.py` diganti dari `dynamic` ke
  `none` (profil pc tetap `static`). Alasan: V0 tercepat di T4 (32,3 dtk
  vs static 41,2) dan operator menerima trade-off teks Mandarin yang
  bertabrakan dengan sub ID.
- **Terjemahan TipRouter** (D1–D4): Google dihapus dari rantai notebook
  (0/41 dan 0/44 di Colab) dan NLLB dihapus total (D3: kualitas drama
  jelek). Notebook: step-3.7-flash batch 8 dulu, gagal → auto batch 8,
  gagal → auto per baris, gagal → daftar review. Key dari Colab Secrets
  `TIPROUTER_API_KEY` — tidak pernah ditulis di notebook. Benchmark 44
  baris: step 44/44 dalam 31,3 dtk; auto 44/44 dalam 74,1 dtk. Pipeline
  lokal: gratis dulu (DeepL → Google → MyMemory), sisa gagal baru LLM
  TipRouter dengan model yang sama (D4). `deep-translator` dihapus dari
  install notebook (tidak lagi dipakai).
