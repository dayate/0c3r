# Suba Local — panduan jalan di PC sendiri

> **HANYA UNTUK TESTING.** Jalur utama adalah notebook Colab
> (`notebook/` → `colab-suba-hardsub-v2.ipynb`). File lokal ini adalah cermin
> untuk testing, bukan sumber kebenaran. Cell Whisper timing + fusi hanya ada
> di notebook; di lokal timing tetap mengikuti OCR (±1 detik).

Versi lokal dari pipeline Colab (`notebook/` → `colab-suba-hardsub-v2.ipynb`).
OCR gratis (RapidOCR/ONNX), terjemah lewat CipRouter API (sama persis dengan Colab),
hardsub MP4 + SRT. Blur area subtitle opsional — default profil `pc` = `none`.

## Spesifikasi & hasil ukur (PC ini)

| Item | Nilai |
|---|---|
| CPU / RAM | i5-3550 (4c/4t) / 15.9 GB, tanpa GPU NVIDIA |
| ffmpeg | wajib di PATH, butuh `libass` (build gyan/btbn punya) |
| Python | 3.14 (.venv di folder ini) |
| Video uji | 1080x1920, 158 s, 5.5 MB |
| Waktu proses (run 2026-11-29) | extract 0,9 s, OCR 94,2 s, Whisper 109,6 s, rescan ±78 s, translate 168 s, render 33,3 s — **total 8,1 menit** |
| Output | 9,3 MB (1,7x source), 720x1280, libx264 veryfast CRF 26 |

Translate kini memakai CipRouter (bukan translator gratis), jadi waktunya tergantung
jaringan/API: run itu 168 s karena satu batch kena 504 lalu diulang lewat `auto`.
Jalankan bertahap (`--limit`) karena script bisa resume.

## Pasang

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt
# ffmpeg harus ada di PATH: ffmpeg -version
```

Env: `TIPROUTER_API_KEY` (**wajib** untuk translate). Tanpa key ini semua baris
masuk `*_review.json` dan episode berhenti dengan status gagal — tidak ada
translator lain sebagai cadangan.

## Jalan

```powershell
.\.venv\Scripts\python.exe local_pipeline.py                 # semua video di input/
.\.venv\Scripts\python.exe local_pipeline.py --limit 1       # 1 episode (tes)
.\.venv\Scripts\python.exe local_pipeline.py --no-render     # OCR+translate+SRT saja
.\.venv\Scripts\python.exe local_pipeline.py --profile vm    # profil lain (pc, vm, instabox)
```

Profil per device ada di `profiles.yaml` (colab, kaggle, pc, vm, instabox —
Termux sengaja tidak ada, tidak direkomendasikan). Default lokal adalah `pc`.
Ganti profil = fingerprint berubah = checkpoint/cache lama tidak dipakai.

Folder: `input/` (taruh video), `output/per_episode/` (SRT + JSON), `output/hardsub/`
(MP4 per episode), `output/merged/` (gabungan + chapters), `work/` (cache & checkpoint),
`log.txt` (log lengkap tiap run, ditambah tiap run — tidak di-reset).

## Resume

Empat lapis checkpoint, aman kalau proses dimatikan kapan saja:

1. `work/chunks/<episode>/chunk_NNNNNN.json` — per 600 s. Fingerprint config disimpan;
   kalau `FPS`/`ROI`/`MAX_WIDTH` diubah, chunk otomatis diulang.
2. `output/per_episode/<episode>_ocr.json` — episode selesai OCR+translate tidak diulang,
   **kecuali fingerprint konfigurasi berubah** — kalau berubah, episode diulang.
3. `work/cache/translate_cache.json` — cache terjemahan lintas episode & lintas run.
4. `output/hardsub/*.mp4` yang sudah ada dilewati. Hapus file itu untuk render ulang.

**Terjemah tidak boleh gagal diam-diam:** rantai translate sama dengan Colab —
`llama` → `gemini-3.5-flash-lite` → `gemini-3.1-flash-lite` →
`gemini-flash-lite-latest` → `step-3.7-flash` (satu request per episode,
cap 300 baris). Baris yang
masih gagal setelah ketiganya masuk
`output/per_episode/<episode>_review.json` dan proses berhenti dengan pesan
gagal yang jelas. SRT Indonesia dijamin tidak berisi baris Mandarin; validator
SRT menolak hasil yang melanggar aturan itu, timestamp tidak monoton, overlap,
atau baris terlalu panjang.

## Knob yang sering dipakai

| Konstanta | Default | Efek |
|---|---|---|
| `FPS` | 0.5 | 1 = OCR 2x lebih lambat, timing lebih rapat |
| `MAX_WIDTH` | 1080 | 960 lebih cepat tapi baris bisa hilang (diukur) |
| `UPSCALE` | 2 | 1 = cepat, akurasi turun untuk teks kecil |
| `TEXT_GATE` | True | skip frame tanpa teks putih terang (hemat ±70% OCR) |
| `BATCH_SIZE` | 8 | batch deteksi+recognition per panggilan |
| `BLUR_RADIUS` | 20 | radius blur band subtitle (dipakai mode static/dynamic) |
| `BLUR_MODE` | "none" (profil `pc`) | `none` = tanpa blur (sama dengan Colab); `static` = 1 band; `dynamic` = box per segmen |
| `ALWAYS_BLUR` | True | `True` = band selalu blur (OCR miss tetap tertutup); `False` = time-gate lama |
| `TRANSLATE_CHUNK` | 300 | baris per request translate (sama dengan Colab) |
| `TRANSLATE_TIMEOUT` | 120 | detik per request translate |
| `TRANSLATE_RETRY_DELAY` | 8 | detik sebelum retry sekali (503/500/timeout) |
| `PROGRESS_PCT` | 10 | print progress ffmpeg tiap N persen |
| `CHUNK_SECONDS` | 600 | dari `suba_config.json` (`MAX_CHUNK_DURATION`) |

## Catatan keamanan / fisik

- **NVENC**: dicek otomatis via `nvidia-smi` + daftar encoder ffmpeg. Tanpa GPU
  (seperti PC ini) langsung pakai libx264 — tidak ada fallback diam-diam yang lambat.
  Kalau GPU ada tapi tidak punya NVENC (mis. T4 Colab), pengecekan ini juga menolak.
- **Ukuran output**: hardsub ≈ 1,7x source di profil `pc` (CRF 26, tanpa blur).
  Set `MAX_OUTPUT_MB` kalau mau peringatan di log saat melewati batas.
- **Translate (rantai free-first)**: satu request per episode (cap 300
  baris), timeout 120 dtk, retry sekali setelah 8 dtk (503/500/timeout),
  429 = provider down sisa sesi. Baris yang gagal dilaporkan di log `[tr]`
  (`llama=N/M`, `gemini35=N/M`, `gemini31=N/M`, `gemini-latest=N/M`,
  `step=N/M`, `gagal=N`) dan diulang lewat rung berikutnya, jadi batch
  lambat tidak menggagalkan episode. Key tidak pernah ditulis ke log.
- **Batching OCR bukan penghemat besar di CPU**: diukur ~1.0x (CPU sudah 4 core penuh).
  Batching menang di GPU. Penghemat nyata di sini dari sampling 1 fps + gate teks.
- **Blur — tiga mode** (`--blur none|static|dynamic`, default profil `pc` = `none`):
  - `none` (default, sama dengan Colab): tanpa blur; subtitle Indonesia dibakar di
    bawah video (`margin_v = vh*0.06`, 115 px di 1920). Teks Mandarin asli tetap
    terlihat — ini trade-off yang disepakati, bukan bug.
  - `static`: satu band vertikal fixed dari `compute_band()`, di-blur
    sekali lewat `gblur`, lalu `overlay` ditempel. Dengan `ALWAYS_BLUR=True` (default)
    overlay nyala sepanjang video: subtitle Mandarin yang tidak terdeteksi OCR tetap
    tertutup, dan subtitle ID dibakar di tengah band. `ALWAYS_BLUR=False`
    mengembalikan time-gate `enable='between(t,a,b)+...'` per segmen.
    Biaya encode sama dengan blur always-on (satu overlay).
    Terukur di ep. 1: blur nyala 47 s dari 158 s; frame 95,5 s & 97,5 s identik dengan
    source (mean abs diff 1,5 / 1,0 = noise re-encode), frame 3,5 s beda 24,7 = ter-blur.
  - `dynamic`: satu `split/crop/gblur/overlay` per segmen, tinggi box dipaksa sama
    dengan band supaya tidak melebar vertikal. Paling presisi, tapi 34 segmen = 34
    overlay (~6,4 KB filtergraph). Untuk GPU/Colab; di CPU jauh lebih lambat
    (>1 jam untuk 37 baris di i5-3550).
  - Band dari `compute_band()` membuang bbox outlier (tinggi >1,6x median atau lebar
    <0,4x median), lalu y dipotong p10–p90. Hasil di ep. 1: x 0,184–0,817,
    y 0,643–0,706 (121 px di 1080x1920).
- **Subtitle**: burn pakai ASS sementara (`work/*.ass`) dengan `PlayResX/Y` = ukuran
  video. Ini wajib: `force_style` pada SRT di-scale libass terhadap 384x288 sehingga
  teks jadi raksasa / keluar layar.
