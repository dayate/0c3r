# Spesifikasi MVP Suba — v0.1

> Dokumen ini mengunci ruang lingkup MVP. Berbeda dari PRD §14.1, **Jalur 3 (hardsub/OCR) TIDAK ditunda** dan masuk sebagai bagian MVP.
>
> **Perubahan scope 2026-11-27 (keputusan pengguna): fokus Mandarin dulu,
> notebook-first.** Bahasa sumber hanya Mandarin, target Indonesia. Korea /
> Inggris / Jepang, softsub, dan Whisper-only ditunda. Notebook Colab adalah
> jalur utama; pipeline lokal hanya untuk testing. OCR diimplementasi dengan
> RapidOCR (bukan PaddleOCR seperti tertulis di versi awal dokumen ini).
> Terjemahan: rantai free-first llama (Cloudflare) → Gemini 3.5 → 3.1 →
> flash-lite-latest (Google) → step-3.7-flash (TipRouter, berbayar), satu
> request per episode cap 300 baris (verdict 2026-11-29, D6 di bawah);
> bukan rantai DeepL/Google/MyMemory seperti tertulis di versi awal.

## 1. Tujuan

Menghasilkan file SRT (bahasa Mandarin dan bahasa Indonesia) dan video hardsub
Indonesia dari video hardsub Mandarin yang diberikan pengguna, melalui notebook
Colab, dengan komputasi di GPU remote (Colab T4).

## 2. Keputusan yang dikunci

| # | Keputusan | Nilai |
|---|---|---|
| D1 | Bentuk produk | Notebook Colab (jalur utama) + pipeline lokal HANYA untuk testing |
| D2 | Runner berat | Google Colab, GPU **T4**, via `colab` CLI v0.8.0 |
| D3 | Bahasa sumber | `zh` saja untuk saat ini (Mandarin dulu) |
| D4 | Bahasa target | `id` |
| D5 | Format output | **SRT saja** (ASS/VTT pasca-MVP) + video hardsub ID |
| D6 | Terjemahan | Rantai free-first (verdict 2026-11-29, teruji 300/300 di ketiga model): llama-3.3-70b (Cloudflare, gratis) → gemini-3.5-flash-lite → gemini-3.1-flash-lite → gemini-flash-lite-latest (Google, gratis) → step-3.7-flash (TipRouter, berbayar) → daftar review. Satu request per episode, cap 300 baris; retry sekali setelah 8 dtk (503/500/timeout); 429 = provider down sisa sesi; NAME_OVERRIDES diterapkan sebelum translate; mapping posisional + validasi jumlah; **tidak ada baris Mandarin yang dibiarkan di SRT ID**. Kartu nama/peran difilter, tanda kutip pembungkus dibersihkan, spasi aneh (U+202F) dinormalisasi. Log per-rung mencetak jumlah yang benar-benar tersimpan + sisa baris (bukan progress) — perbaikan 2026-11-29 setelah log lokal "llama 35/35" ternyata 0 tersimpan |
| D7 | Jalur pipeline | **Jalur 3 (hardsub/OCR + Whisper timing) saja**; Jalur 1 softsub dan Jalur 2 Whisper-only ditunda |
| D8 | ASR model | Sejak 2026-11-29 (D8 DITUTUP — keputusan batch 2026-11-29): profil `colab` kembali `large-v3-turbo` beam 5 (nilai pra-D8; lokal `pc` + `kaggle` tetap `small` beam 1) — hanya untuk timing/fusi, bukan transkrip utama. Bahasa `zh` dikunci, word timestamp nyala. VAD **per interval** (`vad_mode: "per-chunk"`, menggantikan `vad_filter=True` 2026-11-29): interval speech dihitung `get_speech_timestamps` (default internal faster-whisper 1.2.1), tiap interval diiris + di-transcribe terpisah (`vad_filter=False`) + offset timestamp — `vad_filter=True` menggabung chunk tanpa jeda sebelum decode dan membentuk segmen monster 24 dtk (run 4, tuning VAD tidak bisa memperbaiki; eksperimen VM 2026-11-29: 38 interval → 37 segmen, maks 2,1 dtk, 0 >10 dtk). Temperature fallback `[0.0, 0.2, 0.4]`, segmen ASR dengan `no_speech_prob > 0.5` dibuang (`NO_SPEECH_MAX`, lebih ketat dari ambang internal faster-whisper 0.6 yang sering di-rescue logprob), rangkaian teks ASR sama >=3x berturut-turut dibuang kecuali yang pertama (`DROP_REPEAT_ASR=3`, helper `drop_repeat_asr()`). **Per-chunk VAD + temperature fallback belum teruji di Colab (operator)** — verifikasi ep 1. Unduh model HF via Xet (`HF_XET_HIGH_PERFORMANCE=1`, paket `hf-xet`; hf_transfer SUDAH deprecated di huggingface_hub 2.x, terverifikasi 2.5.0) |
| D9 | Chunk | 600 detik, idempoten, resumable |
| D10 | Privasi | File sumber hanya untuk pemrosesan; tidak untuk training |
| D11 | Mesin OCR | Tergantung profil: GPU (colab/kaggle) **RapidOCR 3.x + onnxruntime-gpu** (PP-OCRv6, `out = eng(arr)`, CUDA wajib lolos assert — tes 2026-11-27: 0,62 dtk/frame, 8,4x vs CPU, teks identik); CPU (pc/vm/instabox) **rapidocr-onnxruntime 1.2.3** (3.x di CPU malah lebih lambat, 5,25 vs 2,9 dtk/frame). Engine ikut fingerprint, jadi ganti engine = checkpoint OCR lama tidak dipakai ulang |
| D12 | Blur | `none` (V0, tanpa blur), `static` dan `dynamic` tetap tersedia sebagai opsi; default `none` sejak 2026-11-28, keputusan operator setelah perbandingan V0/static/box (V0 tercepat, 32,3 dtk vs static 41,2 di T4) |
| D13 | Profil per device | Satu kode, setting per device di `profiles.yaml` (colab, kaggle, pc, vm, instabox — Termux sengaja tidak ada, tidak direkomendasikan). Notebook: pilih PROFILE di cell config, atau `build_colab_nb.py --profile kaggle` (Colab 28 cell, Kaggle 27 cell — +1 cell debug log 3c sejak 2026-11-29; judul section jadi markdown cell, PROFILES di cell tersendiri yang pretty-print). Lokal: `local_pipeline.py --profile pc`. Ganti profil = fingerprint berubah = cache/checkpoint lama tidak dipakai. Sejak 2026-11-29 profil `pc` disamakan ke colab untuk OCR (min_conf 0.55, ROI y-start 0.55, upscale 3); **fps OCR 1.0 untuk colab/kaggle/pc** (dulu 0.5 — akurasi OCR diprioritaskan di atas waktu proses, keputusan operator 2026-11-29); Whisper colab large-v3-turbo beam 5, pc/kaggle small beam 1 |
| D14 | Re-scan baris hilang | Segmen Whisper-only di-OCR ulang dengan sampling rapat 0,25 dtk (interval ±0,2 dtk) + upscale 4; yang pulih jadi source=`ocr-rescan`. Sejak 2026-11-29 yang tidak pulih DIBUANG dari segmen final (bukan lagi dipertahankan sebagai `asr`) dan ditulis ke file review `<stem>_review_asr.json` (`{"episode", "dropped": [{start, end, text_zh, reason: "asr_rescan_failed"}]}`); fingerprint tambah `"drop_failed_asr": 1`. Parameter (`RESCAN_STEP/PAD/UPSCALE/MIN_DUR`) ikut fingerprint Whisper |
| D15 | Batch per sesi | 20–30 episode per sesi Colab (pola pakai, bukan kode; `MAX_EPISODES` default 200 hanya batas atas). Sesi Colab gratis punya batas waktu/GPU, jadi bagi job besar jadi beberapa sesi; checkpoint per episode + fingerprint membuat resume aman |
| D16 | Posisi sub Indo | Mode blur (static/dynamic): sub Indo di tengah band Mandarin (blur menutupi teks aslinya). Mode `none` (V0): sub Indo di bawah video (`margin_v = vh*0.06`, y ~0,92) — karena tanpa blur teks Mandarin tetap terlihat dan posisi tengah band menimpanya (ditemukan di ep 1, 2026-11-28: margin_v=602 menimpa band 0,63–0,718) |
| D17 | Kredit + homofon nama | Kartu kredit (`字幕by...`) dibuang di `normalize_segments` (bukan dialog) dan ikut fingerprint Whisper (`credit_filter`), supaya episode yang sudah difusi ikut dibersihkan saat re-run. Homofon nama: `瘟疫` (Whisper salah dengar `温薏`) ikut di-override jadi `Wen Yi` di `NAME_OVERRIDES` |
| D18 | Output video | Native 1080p (`OUTPUT_720P` False sejak 2026-11-29): Colab NVENC HEVC CQ 28, lokal H.264 CRF 26 (dari `profiles.yaml`). 720p lama (sisi panjang 1280) digantikan output ukuran asli |
| D19 | Extract cell | Episode di-copy ke disk lokal dulu (`/content/suba_local`, Drive FUSE lambat) baru frame diekstrak per chunk + manifest resume; cell OCR tinggal baca frame. Sejak 2026-11-29 frame ditulis JPG (`-q:v 2`, dulu PNG) — ukur VM: 79 frame PNG 42,5 dtk / 53 MB vs JPG 22,6 dtk / 6,4 MB (satu perintah ffmpeg); manifest tambah `"fmt": "jpg"` dan skip-check mensyaratkannya (chunk PNG lama di-extract ulang). Angka Colab + akurasi OCR JPG belum teruji (tugas operator, ep 1). Cell Tuning OCR (ipywidgets) dihapus 2026-11-29 — nilai tuning tetap di `profiles.yaml` |
| D20 | GUI Gradio | Cell 10 notebook (`cell_10_gradio.py`) + `gradio_app.py` standalone PC lokal; panggil fungsi inti yang sudah ada (bukan pipeline kedua); `share=False`; job panjang di background + queue; tanpa pilihan translate (rantai fixed D6); profil + blur bisa dipilih; preview + unduh SRT ID dan MP4 hardsub |
| D21 | Timing OCR saat konflik | OCR sumber terpercaya: saat teks OCR dan Whisper konflik (similarity < 0.5), start/end DAN teks OCR dipertahankan apa adanya — timing tidak digeser ke word timestamp Whisper (dulu digeser sampai 1,5 dtk; ep 1 Colab konfliknya 64%). Tanpa konflik, geseran timing seperti dulu. Sejak 2026-11-29 |
| D22 | Cell debug log | Cell 1c (`cell_01c_debug_log.py`, colab + kaggle, SETELAH validator 3b SEBELUM stage cells): tee Python-level `sys.stdout`/`sys.stderr` → `BASE_OUT_DIR/log-colab.txt` (Colab: `/content/drive/MyDrive/duanju/suba_hardsub/log-colab.txt`) — output tetap tampil normal di notebook; mode append + header sesi bertimestamp; flush tiap baris; idempotent (re-run tidak menumpuk tee); fail-soft (Drive belum di-mount / path tidak bisa ditulis → peringatan, pipeline lanjut tanpa logging); `stop_debug_log()` menghentikan perekaman. Batasan: tee Python-level menangkap semua `print()` pipeline, TIDAK menangkap output mentah subprocess di level file-descriptor (mis. stderr ffmpeg bila diwariskan). Sejak 2026-11-29. **Sejak 2026-11-30 tee men-strip kode ANSI (regex CSI) sebelum menulis ke file — log plain text murni; tampilan notebook tetap menerima teks asli apa adanya. Sejak 2026-11-30 (D25) cell ini juga mendefinisikan `dlog(msg)` untuk log detail ke file saja (tanpa tampil di notebook)** |
| D23 | Loading bar + log bersih | Satu bar per stage (extract, OCR, Whisper, translate, render) membungkus loop episode, `desc` + `total` = jumlah episode, via `from tqdm.auto import tqdm` (notebook + lokal, paritas): di Colab `auto` memilih widget notebook (tidak menulis ke stdout → tidak mengotori log), di terminal memilih tqdm standar (stderr). `tqdm.notebook` langsung TIDAK dipakai (gagal di terminal lokal), rich TIDAK dipakai. tqdm dipasang di install cell (colab + kaggle) dan `requirements-local.txt`. **Sejak 2026-11-30 (D25) `print()` log detail diganti `dlog()` — tidak ada lagi print per-item di output notebook.** **Log bersih**: (a) logger RapidOCR (`"RapidOCR"`, utils/log.py 1.2.3 dan 3.x) di-set level ERROR — INFO + WARNING `"text detection result is empty"` hilang (594 dari 973 baris log 10 episode 2026-11-30), error asli tetap tampil. WAJIB dipanggil SETELAH konstruksi engine: `RapidOCR.__init__` 3.x (main.py:46) memanggil `logger.setLevel()` dari `config.yaml` (`log_level: "info"`) sehingga silence sebelum konstruksi ditimpa (ditemukan tes 2026-11-30). 1.2.3 lokal tidak memakai logger ini (pakai `print_verbose`, default off) — panggilan di sana no-op yang aman. (b) tee debug log men-strip ANSI (lihat D22). Sejak 2026-11-30 |
| D25 | Progress dynamic + log detail ke file | **Tampilan notebook HANYA: bar tqdm per stage (status live) + SATU baris ringkasan per stage di akhir.** Tidak ada lagi print per episode / per chunk / per item di output notebook. Status live di bar via `set_postfix_str` tiap iterasi (singkat): extract (episode, chunk, frame, detik), OCR (episode, chunk, segmen, detik), Whisper (episode, segmen ASR, durasi ASR maks), translate (rung, tersimpan/total), render (episode, persen ffmpeg, detik, lalu MB saat selesai). Ringkasan akhir diperkaya hitungan + waktu: extract "`N` episode, `X` dtk", OCR "`N` episode, `M` segmen, `X` dtk", Whisper/translate "`N` diproses, `M` dilewati, `X` dtk", render "`N` dirender, `M` dilewati, `X` menit". **Log detail TETAP ADA di file, format baris SAMA seperti print lama** (`[extract] ...`, `[ocr] ...`, dst.) — hanya medianya yang berubah: helper `dlog(msg)` di cell debug log 3c menulis langsung ke handle file yang sama dengan tee (strip ANSI, flush per baris), tanpa menulis ke stdout. `tqdm.write()` TIDAK dipakai untuk detail (tetap print ke stdout dan membanjiri output). `dlog` fail-soft kalau tee tidak aktif (Drive belum di-mount / cell 3c belum jalan); tiap cell stage membawa fallback no-op `if "dlog" not in globals()` supaya tetap bisa jalan sendiri / dieksekusi terisolasi di test suite. Logika skip/fingerprint dan isi ringkasan tidak berubah. **Lokal (paritas)**: `StreamHandler` terminal di-set level WARNING — detail `log.info` per-item hanya masuk `log.txt`; terminal hanya menampilkan bar `[episode]` (postfix live per stage: ocr+whisper / translate / render, plus persen ffmpeg) + ringkasan per episode (di-`print`) + ringkasan akhir. **Temuan run 2026-11-30 (kenapa bar Whisper/translate/render tidak terlihat operator)**: bar kelima stage ADA di kode dan jalan (log membuktikan Whisper 10 skip + 5 proses, translate 100% llama, render 5 episode) — tapi bar hanya maju per episode, tanpa update di dalam episode. Saat 10/15 episode ke-skip instan, bar melompat ke 10/15 lalu tampak diam bermenit-menit (satu episode Whisper/render makan 30–60+ dtk); widget bar menempel di ATAS output cell sementara ratusan baris print mengalir di bawahnya, di luar viewport — mata mengikuti print, bukan bar. Perbaikan batch ini (postfix live per chunk/rung/persen + print per-item pindah ke file) membuat bar menjadi sinyal progres yang bergerak. Sejak 2026-11-30 |
| D24 | Skip extract | Per episode: kalau `*_ocr.json` ADA dan fusi Whisper ADA (`whisper_applied`) dan fingerprint keduanya cocok dengan config saat ini → extract dilewati, log satu baris `[extract] N/M <ep>: skip (ocr+whisper ada, config sama)`; kalau hanya satu yang ada, fingerprint tidak cocok, atau json rusak → extract seperti biasa. Memakai ULANG mesin cek fingerprint skip OCR (`"skip (json ada, config sama)"`) dan skip Whisper (`"skip (fusi sudah ada)"`) — tidak ada skema fingerprint baru. Skip TIDAK bergantung pada keberadaan frame (frame di disk lokal Colab ephemeral); aman karena dalam kondisi skip tidak ada stage yang butuh frame. Cell extract jalan SEBELUM cell OCR/Whisper, jadi ia membawa duplikat `fingerprint()` OCR + `_whisper_fingerprint()` (pola duplikasi util antar cell yang sudah ada); tiga konstanta whisper (`WHISPER_TEMPERATURES`/`NO_SPEECH_MAX`/`DROP_REPEAT_ASR`, didefinisikan di cell Whisper bukan config) dibaca via `globals().get(..., <nilai kanonis>)`. Tes suite memeriksa duplikat tetap sama persis dengan aslinya (CELL EXTRACT WHISPER FP OK). `extract_episode` saat skip mengembalikan `(vid_path, dur, vw, vh)` (path asli, bukan salinan lokal) — aman untuk Gradio yang mengabaikan return value. Lokal (`local_pipeline.py`): decode ffmpeg sudah dilewati secara implisit saat `need_ocr` dan `need_whisper` sama-sama False; sejak 2026-11-30 hal itu dilog eksplisit dengan baris yang sama. Mekanisme force/re-run tetap jalan: hapus file hasil (`*_ocr.json`) → extract normal. Sejak 2026-11-30 |

## 3. Ruang lingkup MVP

### 3.1 Masuk MVP

- [ ] Cell Extract — copy episode ke disk lokal + frame PNG (manifest resume)
- [ ] Cell OCR — Jalur 3 bagian OCR, RapidOCR di T4, ROI subtitle Mandarin
- [ ] Cell Whisper (terpisah) — timing + fusi OCR-Whisper, faster-whisper di T4
- [ ] Cell translate — rantai free-first llama → Gemini → step (D6), **jaminan 0 baris Mandarin di SRT ID**, daftar review untuk baris yang masih gagal
- [ ] Cell GUI Gradio — lapisan depan, panggil fungsi inti, `share=False` (D20)
- [ ] Cell blur + burn — mode `none`, `static` dan `dynamic` sebagai opsi
- [ ] Resume per episode dengan cek fingerprint konfigurasi
- [ ] Validator SRT: timestamp monoton, tidak overlap, ≤2 baris, ≤42 char/baris, durasi 1,0–7,0 detik, 0 baris Mandarin di SRT ID
- [ ] Manifest per job (`job.json`), status per chunk, checksum
- [ ] Glosarium JSON (nama, istilah, honorifik)
- [ ] Export SRT sumber + SRT target + video hardsub ID

### 3.2 Ditunda (pasca-MVP)

- Desktop app / CLI `suba` (probe, fetch-subs, transcribe, run, resume sebagai perintah CLI)
- Jalur 1 softsub dan Jalur 2 Whisper-only
- Bahasa Korea, Inggris, dan Jepang sebagai sumber
- Format ASS/VTT/plain text
- Konteks multimodal (keyframe ke LLM)
- UI koreksi per segmen dengan keyframe
- Billing, multi-user, retensi otomatis

### 3.3 Bukan bagian produk

- Mengunduh konten terkunci/berbayar
- Menjadi pengganti proofreading manusia untuk rilis publik
- Editor video

## 4. Kontrak antarmuka notebook

Cell dijalankan berurutan, masing-masing resumable dan boleh diulang sendiri:

```
Cell 1 — Mount Drive
Cell 2 — Install (RapidOCR, faster-whisper, Gradio, font)
Cell 3 — Konfigurasi (path Drive, API key, ROI, blur, dsb.)
Cell 3b — Validator SRT
Cell 4 — Extract (copy ke disk lokal + frame PNG, manifest resume)
Cell 5 — OCR (Mandarin, RapidOCR, checkpoint per chunk)
Cell 5b — Whisper timing + fusi (cell terpisah, boleh dilewati)
Cell 6 — Translate (llama → Gemini → step, D6)
Cell 7 — Blur + Burn (none / static / dynamic)
Cell 8 — Merge SRT
Cell 9 — Merge video (opsional)
Cell 10 — GUI Gradio (opsional)
```

Pipeline lokal (`local_pipeline.py`) hanya cermin untuk testing, bukan antarmuka
utama. Perintah CLI `suba` di versi awal dokumen ini ditunda.

## 5. Alur Jalur 3 (hardsub) — detail MVP

### 5.1 Deteksi hardsub

Indikator (urut dari paling murah):
1. Tidak ada trek subtitle **dan** rasio aspek vertikal (duanju) → curiga hardsub.
2. Sampling 10 frame acak, crop area bawah 25%, jalankan OCR cepat → jika ≥60% frame menghasilkan teks dengan confidence > 0,7 → hardsub terdeteksi.
3. Pengguna dapat override manual (`--pipeline 3`).

### 5.2 Ekstraksi OCR

- Sampling: 1 fps via `ffmpeg -vf fps=1` dengan seek per jendela (bukan decode sekuensial).
- ROI default: (0,05, 0,62, 0,95, 0,93) — area subtitle Mandarin pada video vertikal yang diuji; dapat di-override.
- Preprocessing: grayscale → upscale 2x bila tinggi teks < 20 px → threshold adaptif.
- Inferensi: RapidOCR 3.x di GPU (colab/kaggle) — satu panggilan `out = eng(arr)`
  per frame (det+cls+rec internal, PP-OCRv6); pipeline lokal tetap 1.2.3 CPU
  (det per frame + rec dibatch). API 3.x mengembalikan `RapidOCROutput`
  (`.txts`/`.scores`/`.boxes`); frame tanpa teks -> `txts`/`scores` None.
- Kartu nama/peran difilter PER DETEKSI di `ocr_batch` (3.x): nama + jabatan
  terdeteksi sebagai 2 box yang kalau digabung jadi bbox hampir persegi dan
  lolos tes tegak level segmen — per deteksi box-nya tetap tegak. Bentuk
  dihitung dari quad mentah (piksel), bukan bbox ternormalisasi, karena
  normalisasi ROI mengubah aspek box tegak jadi persegi.
- Deduplikasi: frame berurutan dengan teks identik digabung jadi satu segmen.
- Output: `chunks/<id>/ocr.json` — `[{start, end, text, conf, bbox}]`

### 5.3 Whisper timing + fusi (cell terpisah, Cell 4b)

Tujuan cell ini hanya satu: **timing yang pas dan tidak miss timing**.
OCR 1.0 fps memberi timing ±1 detik (dulu 0.5 fps = ±2 detik; fps
dinaikkan 2026-11-29 karena akurasi OCR diprioritaskan di atas waktu
proses). Whisper memberi timing kata yang jauh lebih rapat.

- Model: `large-v3-turbo` beam 5 di profil colab, `small` beam 1 di
  pc/kaggle (2026-11-29, D8), bahasa `zh` dikunci. Whisper hanya untuk
  timing, jadi model kecil sudah cukup di CPU — ~4-6x lebih cepat dari
  large-v3-turbo.
- Setting yang dipakai: transcribe **per interval VAD**
  (`vad_mode: "per-chunk"` — interval speech dihitung sendiri lalu
  tiap interval di-transcribe terpisah dengan `vad_filter=False`;
  `vad_filter=True` menggabung chunk tanpa jeda dan membentuk segmen
  monster, teruji 2026-11-29),
  `condition_on_previous_text=False`, `temperature=[0.0, 0.2, 0.4]`
  (fallback), `beam_size` dari profil, `word_timestamps=True`; segmen ASR dengan
  `no_speech_prob > 0.5` dibuang, rangkaian teks ASR sama >=3x
  berturut-turut dibuang kecuali yang pertama. **Per-chunk VAD +
  temperature fallback belum teruji di Colab (operator).**
- OCR + Whisper jalan paralel di pipeline lokal (ThreadPoolExecutor); di
  Colab cell tetap berurutan karena Whisper GPU sudah cepat.
- Audio diekstrak mono 16 kHz, diproses per chunk 600 detik yang sama dengan OCR,
  checkpoint per chunk, resumable. Cell ini boleh dilewati — kalau dilewati,
  timing tetap memakai OCR (±1 detik).
- Aturan fusi (audio dan hardsub sama-sama Mandarin, jadi teks bisa dibandingkan):
  - Teks pakai OCR, timing pakai Whisper. Start/end segmen OCR digeser ke
    word timestamp Whisper yang paling dekat, dengan batas geser wajar.
    Kecuali saat konflik (D21): timing OCR dipertahankan apa adanya.
  - Segmen OCR yang tumpang tindih dengan beberapa segmen Whisper dipecah /
    digabung mengikuti batas Whisper.
  - Baris yang hanya ada di Whisper (OCR kelewat) ditambahkan, ditandai
    `source: "asr"`, lalu di-OCR ulang (re-scan, D14): yang pulih jadi
    `ocr-rescan`, yang tidak pulih dibuang ke `<stem>_review_asr.json`
    dan TIDAK diterjemahkan.
  - Baris yang hanya ada di OCR dipertahankan, ditandai `source: "ocr"`.
  - Kalau teks OCR dan Whisper berbeda jauh pada waktu yang sama, segmen
    ditandai `conflict: true` dan masuk daftar review, teks OCR tetap dipakai.
- Output: `*_ocr.json` diperbarui (segmen terfusi + `source` per segmen),
  plus `*_whisper.json` mentah dan `*_fused.srt` / SRT Mandarin hasil fusi.
  Cell translate membaca hasil fusi ini, bukan hasil OCR mentah.

## 6. Alur terjemahan

- Unit: satu request per episode, cap 300 baris per request (teruji 300/300
  di llama, gemini-lite, dan step, 2026-11-29); episode lebih panjang
  dipotong per 300, tiap chunk lewat rantai yang sama, hasil disambung urut.
- Temperature: 0 semua provider. System prompt sama untuk ketiga provider
  (`_TIPROUTER_SYSTEM`).
- Glosarium: `NAME_OVERRIDES` diterapkan ke teks Mandarin SEBELUM translate,
  di transport tiap provider — jika nama tidak muncul sesuai glosarium,
  baris ditandai.
- Rantai (free-first, verdict 2026-11-29): llama-3.3-70b (Cloudflare, gratis)
  → gemini-3.5-flash-lite → gemini-3.1-flash-lite → gemini-flash-lite-latest
  (Google, gratis) → step-3.7-flash (TipRouter, berbayar) → daftar review.
  Retry sekali setelah 8 dtk (503/500/timeout); 429 = provider down untuk
  sisa sesi (circuit breaker, kuota Google per model terpisah).
- Mapping posisional + validasi jumlah baris (nomor yang dikembalikan model
  tidak dipercaya); spasi aneh (U+202F) dinormalisasi ke spasi biasa.
- **Jaminan tidak ada baris gagal:** baris yang masih gagal setelah semua
  provider **tidak** ditulis Mandarin ke SRT ID — baris itu ditulis ke
  `*_review.json` (teks Mandarin + alasan gagal + provider terakhir) dan
  cell translate berhenti dengan status gagal yang jelas, bukan selesai
  diam-diam. Cell translate boleh dijalankan ulang; hanya baris di daftar
  review yang dicoba lagi, baris yang sudah sukses tidak diulang (cache).
- Batas: cap 300 baris per request, timeout 120 detik per request;
  max_tokens llama 4096.
- Panjang baris: maksimum 42 karakter/baris, maksimum 2 baris, durasi tampil 1,0–7,0 detik, CPS ≤17.

## 7. Kriteria penerimaan MVP

| # | Kriteria | Verifikasi |
|---|---|---|
| A1 | Cell OCR pada klip hardsub Mandarin 10 menit selesai di T4, SRT valid | log timer + validator |
| A2 | Cell Whisper pada audio 10 menit menghasilkan SRT dengan RTF ≤0,15 di T4 (warm) | log timer |
| A3 | Cell Whisper + fusi memperbaiki timing OCR: ≥90% segmen bergeser ≤0,5 detik dari timing OCR mentah dan tidak ada segmen yang hilang karena batas chunk | bandingkan SRT sebelum/sesudah fusi |
| A4 | Job yang di-kill di tengah bisa dilanjutkan tanpa mengulang chunk selesai | test resume |
| A5 | SRT valid: timestamp monoton, tidak overlap, ≤2 baris, ≤42 char/baris, durasi 1,0–7,0 detik, **0 baris Mandarin di SRT ID** | validator |
| A6 | Terjemahan ZH→ID lulus skor ≥4,0 pada 3 adegan × 30 segmen | review manual |
| A7 | Nama dari glosarium 100% konsisten di seluruh output | script check |
| A8 | Tidak ada kredensial yang tercetak di log | grep log |
| A9 | Ganti konfigurasi (ROI/FPS) lalu resume: episode lama diulang, bukan dipakai hasil lamanya | test resume + fingerprint |
| A10 | Baris yang gagal di semua jalur translate masuk daftar review dan cell translate berhenti dengan status gagal yang jelas, bukan selesai diam-diam | test fallback |

## 8. Batasan yang diakui

- Akurasi nama diri dan idiom tetap perlu koreksi manusia.
- Jalur 3 tidak akan pernah "instan"; ETA wajib ditampilkan.
- Sesi Colab bisa mati kapan saja → resume adalah fitur inti, bukan tambahan.
- `large-v3-turbo` hanya mendukung transkripsi, bukan task translate bawaan Whisper.
- Whisper di Colab butuh GPU dan download model ~1,6 GB; cell Whisper boleh dilewati, tapi timing kembali ke ±1 detik.
- ROI hardcode untuk video vertikal yang diuji; video dengan posisi subtitle berbeda perlu override ROI manual.

## 9. Pertanyaan terbuka

1. Format ROI: apakah cukup preset untuk MVP, atau perlu editor koordinat?
2. Berapa batas ukuran file yang di-upload ke Colab (500 MB? 2 GB?)?
3. Apakah glosarium di-load otomatis dari file di folder job, atau selalu via flag?
4. Apakah cell Whisper wajib dijalankan, atau tetap opsional setelah diuji di 1–2 episode?
