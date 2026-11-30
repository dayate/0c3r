# Performa Suba — Hasil Ukur Nyata & Riset

> Status: **sudah diukur di Colab T4** (10 episode, 24 menit 37 detik = 1.477 detik video, 2026-11-30).
> Data baseline sebelumnya: 9 episode, 22,0 menit video (2026-11-29).

## 0. Perbandingan Baseline vs Sesudah (G1 — Colab T4)

| Tahap | Baseline (9 ep, 22,0 mnt) | Sesudah (10 ep, 24,6 mnt) | Target | Status |
|---|---:|---:|---:|---|
| Extract | 274,5 dtk | **1,3 dtk** | < 30 dtk | Tercapai (211x lebih cepat) |
| OCR | 671,3 dtk | **885,2 dtk** | ~250 dtk | Belum tercapai (~1,03 dtk/frame berteks; 856/1.478 frame berteks, 20 dedupe) |
| Whisper (+ fusi/rescan) | ~597 dtk | **1310,7 dtk** (wall OCR+Whisper) | ~600–700 dtk | Belum tercapai |
| OCR+Whisper (wall) | 1268 dtk (57,6 dtk/mnt video) | **1310,7 dtk** (53,2 dtk/mnt video) | ~600–700 dtk | Belum tercapai (-7,6% per menit video) |
| Translate | 96,7 dtk | **62,6 dtk** | ~97 dtk | Tercapai (0 baris gagal) |
| Render (`h264_nvenc`) | 278,2 dtk (21,1 dtk/mnt) | **309,4 dtk** (20,9 dtk/mnt) | ~280 dtk | Sesuai |
| **TOTAL wall** | **~1918 dtk** (1,45x realtime) | **1772,1 dtk** (1,20x realtime) | ~1000 dtk | Belum tercapai (-17% per menit video) |
| Output / source | 3,1x (lokal) | **1,0x – 1,6x** (77,0 MB / 60,7 MB = **1,27x**) | < 2,0x | Tercapai (catatan: kualitas visual E6 awal turun di 272 kbps, diperbaiki ke CQ di `f622b2c`) |
| Baris dibuang ASR | 28 + 2 | **38 + 2** (6,5% dari 587) | catat saja | Mayoritas lirik lagu BGM & halusinasi YouTube |
| Episode < 70% median | 3–4 (01, 09, 10, 13) | **3** (01: 64%, 09: 57%, 10: 59%; median 23,5/mnt) | catat saja | Konsisten dengan batch baseline |

**Diagnosa jujur penyebab OCR+Whisper dan Total belum mencapai target ~1000 dtk:**
1. **Task E4 + E5 di Colab 2 vCPU:** `ffmpeg rawvideo` + `PIL LANCZOS` upscale 3x + `RapidOCR` berjalan bersamaan dengan `Whisper` (`large-v3-turbo`) dan `rescan_misses` pada CPU Colab gratis yang hanya 2 vCPU, menyebabkan kontensi CPU dan waktu OCR ~1,03 dtk/frame berteks.
2. **`rescan_misses` masih dihitung di dalam wall Whisper:** 78 kali re-scan (`ffmpeg -ss` + `load_crop` upscale 4 + `ocr_batch`) berjalan berurutan setelah fusi.
3. **Sisi yang berhasil penuh:** Extract turun dari 274,5 dtk ke **1,3 dtk**, Translate turun ke **62,6 dtk** (0 gagal), sedangkan ukuran output kecil di run pertama (`1,27x`) ternyata mengorbankan kualitas gambar (sudah diperbaiki ke mode CQ konstan di `f622b2c`).

## Paralel vs berurutan (2026-12-01)

Pengukuran lanjutan di Colab T4 setelah `S4-01` (timer `rescan` + `fusi` dipisah dari `whisper`), `S4-02` (filter noise pendek), dan kembalinya default render `hevc_nvenc -preset p5 -cq 28` (`a3b574e`):
- Batch paralel (`PARALLEL_OCR_WHISPER = True`): Episode `01–10` (`1.478,0 dtk` = `24,63 menit`, `856` frame berteks, `75` segmen rescan).
- Batch berurutan (`PARALLEL_OCR_WHISPER = False`): Episode `11–15` (`603,1 dtk` = `10,05 menit`, `347` frame berteks, `34` segmen rescan; Ep `01–10` dilewati checkpoint).

| Tahap | Baseline lama (9 ep, 22,0 mnt) | Paralel (Ep 01–10, 24,63 mnt) | Berurutan (Ep 11–15, 10,05 mnt) |
|---|---:|---:|---:|
| **OCR** | 671,3 dtk | 915,2 dtk (**37,2 dtk/mnt**) | 317,5 dtk (**31,6 dtk/mnt**) |
| **Whisper (tanpa rescan)** | ~597 dtk | 933,6 dtk wall (overlap OCR; **37,9 dtk/mnt**) | **86,6 dtk** (**8,6 dtk/mnt**) |
| **Rescan** | — (tergabung di Whisper) | 420,1 dtk (`75` segmen; **17,1 dtk/mnt**) | 179,0 dtk (`34` segmen; **17,8 dtk/mnt**) |
| **OCR + Whisper + Rescan wall** | 1.268 dtk (57,6 dtk/mnt) | **1.353,7 dtk** (**55,0 dtk/mnt**) | 583,1 dtk (`317,5 + 265,6`; **58,0 dtk/mnt**) |
| **OCR + Whisper (tanpa rescan)** | — | **933,6 dtk** (**37,9 dtk/mnt**) | 404,1 dtk (`317,5 + 86,6`; **40,2 dtk/mnt**) |
| **Render (`hevc_nvenc CQ 28`)** | 278,2 dtk (HEVC) | 330,1 dtk (`10` ep; Ep 1 `21,6 MB` = `3,8x`, merged `254,8 MB`) | 134,8 dtk (`5` ep; `3,6x–4,3x` source) |
| **Total wall batch** | ~1.918 dtk | **1.915,4 dtk** (`10` ep, `1,30x` realtime) | `873,0 dtk` (`5` ep proses + `10` ep skip) |

**Keputusan `PARALLEL_OCR_WHISPER = True`:** walau OCR murni lebih cepat ~15% saat berurutan (`31,6` vs `37,2 dtk/mnt` karena 2 vCPU tidak berebut thread), `Whisper` di GPU T4 hanya membutuhkan **`8,6 dtk/mnt`**, sehingga menjalankannya paralel di balik OCR tetap lebih cepat secara wall total (**`55,0` vs `58,0 dtk/mnt`** dengan rescan; **`37,9` vs `40,2 dtk/mnt`** tanpa rescan).

**Diagnosa jujur bottleneck menuju target ~1.000 dtk:** total wall `1.915,4 dtk` pada batch 10 episode tidak lagi disebabkan oleh Whisper (`~8,6 dtk/mnt`, hanya ~9% dari waktu OCR+Whisper+Rescan), melainkan oleh **`OCR` (`915,2 dtk` = `37,2 dtk/mnt`)** dan **`rescan` (`420,1 dtk` = `17,1 dtk/mnt`, ~`5,6 dtk` per panggilan `ffmpeg -ss` + 4x OCR)** yang bersama-sama memakan >85% waktu pra-translate. Kandidat tiket optimasi berikutnya adalah mengganti resize `LANCZOS` ke `BILINEAR` di gate/upscale OCR serta mengoptimalkan atau mem-batch pemanggilan frame `rescan_misses`. Status `S3-03` (uji putar file `hevc_nvenc CQ 28` di pemutar bawaan Android dan kompresi WhatsApp) belum dicatat pada perangkat fisik.

## 1. Kesimpulan utama

1. **Kecepatan Whisper bukan risiko utama — sejak profil 2026-11-27, Whisper memakai `small` + beam 1 di profil CPU (pc/vm/instabox) dan `large-v3-turbo` + beam 5 di profil GPU (colab/kaggle), karena hanya untuk timing, bukan transkrip utama.** Model `small` ~4-6x lebih cepat dari `large-v3-turbo` di CPU; risiko sebenarnya ada di *overhead di sekitar model*: alokasi VM Colab, cold download model, upload/download file.
2. **Jalur 3 (hardsub) bukan lagi dibatasi OCR di GPU.** Sejak 2026-11-27, notebook
   Colab/Kaggle pakai RapidOCR 3.x + onnxruntime-gpu (PP-OCRv6): tes 10 frame
   episode 1 di T4 — CPU 5,25 dtk/frame vs GPU **0,62 dtk/frame (8,4x)**,
   teks identik, OCR 5 episode ~7 menit (dulu ~63 menit CPU). Syaratnya CUDA
   runtime cocok dengan build onnxruntime-gpu (Colab CUDA 13 -> ORT >=1.27
   + cuDNN cu13; build lama diam-diam fallback ke CPU — cell OCR men-assert
   CUDA sebelum jalan). Di CPU (pc/vm) OCR tetap 1.2.3 karena 3.x di CPU
   malah lebih lambat (5,25 vs 2,9 dtk/frame).
3. **Jalur 1 (softsub) paling rapuh di lingkungan cloud.** IP datacenter memicu bot-check YouTube; tanpa `curl_cffi` caption body kembali kosong tanpa error.
4. **`BatchedInferencePipeline` memberi ~3x speedup tapi menurunkan kualitas** pada audio tertentu (segmen hilang, bahasa berpindah di tengah segmen).
5. **Kuota Colab tidak bisa dijadikan SLA.** GPU tidak dijamin, VM maksimum 12 jam, tipe akselerator berubah-ubah.

## 2. Bukti eksternal

### 2.1 faster-whisper, 13 menit audio, beam 5 (issue #1030)

| Implementasi | Presisi | Waktu | Peak VRAM | WER (LibriSpeech clean) |
|---|---|---:|---:|---:|
| openai/whisper-large-v3 | fp16 | 2m23s | — | — |
| openai/whisper-turbo | fp16 | 39s | — | — |
| faster-whisper large-v3 | fp16 | 52,0s | 4.521 MB | 2,883 |
| faster-whisper large-v3 | int8 | 52,6s | 2.953 MB | 4,594 |
| faster-whisper large-v3-turbo | fp16 | **19,2s** | 2.537 MB | **1,919** |
| faster-whisper large-v3-turbo | int8 | 19,6s | 1.545 MB | 1,919 |

**Implikasi:** `int8` tidak lebih cepat dari `fp16` di GPU (19,6 vs 19,2 s) meski VRAM separuh. Di T4 (16 GB) pakai `float16`; `int8_float16` hanya jika VRAM mepet. Referensi T4 + turbo fp16 sekitar 9–12x realtime untuk audio bersih.

### 2.3 Batched vs sequential

| Mode | Speedup relatif | WER (internal MobiusML) | Risiko |
|---|---:|---:|---|
| `WhisperModel.transcribe` (sequential) | 17,4x | 6,1 | Baseline; konteks antar-30s terjaga |
| `BatchedInferencePipeline` | 86,6x | 6,5 | Segmen hilang, bahasa berpindah, `initial_prompt` bocor (issue #1179) |

**Keputusan:** sequential + `vad_filter=True` sebagai default produksi. Batching hanya untuk pass draf/ETA, dan wajib `language=` dikunci eksplisit.

### 2.4 PaddleOCR, pipeline penuh (det+rec+cls), 960 px sisi panjang

| Model | CPU | T4 |
|---|---:|---:|
| PP-OCRv2 | 330 ms | 111 ms |
| PP-OCR mobile | 356 ms | 116 ms |
| PP-OCR server | 1.056 ms | 200 ms |

**Implikasi:** T4 ≈ 9 fps single-stream (v2). PRD mencatat 1,61 s/frame di CPU — 5x lebih lambat dari benchmark CPU resmi. Selisih itu adalah overhead pipeline (decode frame, crop, loop Python), bukan model.

Pada pengukuran nyata Suba di Colab T4 (bagian 0), 856 frame berteks memakan 885,2 dtk (~1,03 dtk/frame) saat berjalan paralel dengan Whisper di VM 2 vCPU.

### 2.5 DeepL

> Catatan 2026-11-29: DeepL tidak dipakai lagi di pipeline (semua jalur pakai
> rantai free-first llama → Gemini → step). Angka di bawah tinggal baseline riset.

| Batas | Nilai |
|---|---|
| Total request | 128 KiB |
| Header | 16 KiB |
| Dokumen SRT | 150 KB / 500.000 char (free), 1.000.000 char (paid) |
| Billing | Dihitung per Unicode code point |

**Implikasi:** batch per request ≤ ~40k karakter (aman untuk CJK 3 byte/char). Baseline internal: 74k char / ~5 menit ≈ 247 char/s.

### 2.6 Colab

- Free tier: GPU **tidak dijamin**, tipe akselerator berubah-ubah, resource "not guaranteed and not unlimited".
- VM maksimum **12 jam**; sesi bisa berakhir lebih awal karena idle atau demand.
- `colab run` / `colab exec` punya `--timeout` default **30 detik tanpa output** → operasi senyap (download model) akan dianggap gagal.

## 3. Tiga koreksi terhadap asumsi PRD

### 3.1 Bottleneck Jalur 2 = lifecycle sesi, bukan ASR

| Komponen | Estimasi waktu |
|---|---:|
| `colab new --gpu T4` (alokasi + boot) | 60–120 s |
| Cold download model turbo (1,6 GB) | 60–180 s |
| Upload video 20 MB / 500 MB | 10 s / 3–5 menit |
| ASR 10 menit audio | 50–70 s |
| Download SRT | <1 s |

Untuk klip 10 menit, **ASR hanya 20–25% dari wall-clock**. Optimasi ASR lebih jauh tidak akan terasa.

**Konsekuensi:** metrik utama = *time-to-first-subtitle* dan *total wall-clock*, bukan RTF saja.

### 3.2 Bottleneck Jalur 3 = pola akses frame

Optimasi berurutan berdasarkan dampak:
1. Batched OCR inference (8–16 frame per panggilan).
2. Sampling berbasis seek (`ffmpeg -vf fps=1` per jendela) alih-alih decode sekuensial.
3. ROI crop ketat sebelum inferensi.
4. Frame differencing (prioritas terakhir).

Hasil ukur nyata 10 episode (24,6 menit) di T4: total wall 1772,1 dtk (~1,20x realtime).

### 3.3 Jalur 1 harus jalan di IP residential

| Gerbang | Gejala | Perbaikan |
|---|---|---|
| IP egress datacenter | `Sign in to confirm you're not a bot`, HTTP 429 | Proxy residential / cookies / jalankan lokal |
| TLS fingerprint bukan browser | Judul valid, caption body **0 karakter** | Install `curl_cffi` di samping yt-dlp |
| PO Token (2026) | Caption kosong tanpa error | PO token provider |

**Konsekuensi arsitektur:** `probe` + `fetch-subs` dijalankan **lokal**; hasil SRT di-upload ke Colab bila perlu terjemahan/pipeline lanjutan.

## 4. Target performa (menggantikan PRD §12.2)

| ID | Skenario | Target | Cara ukur |
|---|---|---|---|
| P1 | Softsub 15 menit, lokal | ≤15 s wall-clock | `time suba fetch-subs` |
| P2 | ASR 10 menit, T4, warm | RTF ≤0,15 (≤90 s) | log stage timer |
| P3 | ASR 10 menit, T4, cold start | ≤4 menit wall-clock | log stage timer |
| P4 | Hardsub 10 menit, T4 | ≤5 menit (RTF ≤0,5) | log stage timer |
| P5 | Time-to-first-chunk | ≤60 s | timestamp chunk pertama |
| P6 | Resume setelah kill | 0 chunk diulang | bandingkan hash chunk |
| P7 | VRAM puncak | ≤8 GB | sampling `nvidia-smi` |
| P8 | Akurasi | WER ≤0,20 (KO/ZH/EN) pada set uji; nama glossary 100% konsisten | evaluasi manual |

> Ambang P2 sengaja 0,15 — jika regresi ke 0,5 pun masih "lulus" target lama (<1,0), yang membuat target itu tidak berguna sebagai alarm.

## 5. Yang belum terukur

- Akurasi `large-v3-turbo` untuk dialog drama KO/ZH (WER 1,919 di atas adalah LibriSpeech Inggris bersih).
- Kuota Colab aktual untuk jangka panjang multi-sesi.
- Throughput per provider pada akun dengan key Cloudflare aktif (uji G1 baru memakai Gemini + TipRouter).

## 6. Sumber

1. faster-whisper benchmark turbo — issue #1030
2. faster-whisper README (batched, 13 menit → 17 s)
3. MobiusML, "Speeding up Whisper" (VAD batching, 12,5x, WER 6,1→6,5)
4. faster-whisper issue #1179 (regresi kualitas batched)
5. nikolas.blog — T4 vs faster-whisper (763 s → 172 s)
6. nexgpu.net — VRAM & sizing faster-whisper
7. PaddleOCR benchmark (CPU vs T4)
8. DeepL usage limits (128 KiB/request)
9. prepublish.ai — yt-dlp bot check & empty captions
10. Google Colab FAQ (resource tidak dijamin, 12 jam)
11. HuggingFace — whisper-large-v3-turbo (decoder 32→4 layer, transcription-only)
