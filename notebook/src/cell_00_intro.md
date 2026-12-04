# Suba Hardsub Mandarin -> Indonesia V3.3 (Colab GPU)

Pipeline otomatisasi V3.3 untuk mengekstrak *hardsub* bahasa Mandarin dari *short drama* vertikal, menerjemahkannya secara kontekstual per episode ke bahasa Indonesia, serta merender ulang video hardsub via NVENC GPU:

1. **Auto-Kalibrasi Konteks & ROI** — ekstrak `drama_context.yaml` dari *screenshot* detail drama dan deteksi pita dialog utama (`auto_probe_roi` dengan padding rapat `pad_top <= 0.04` + `roi_preview.jpg`) dari sampel episode 1–2.
2. **Fast Pure OCR V3.3** — crop langsung di FFmpeg (`UPSCALE=1`, `FPS=2.5`, `TEXT_GATE=False`), `Det.limit_type="max"` & `Det.limit_side_len=960`, *frame deduplication* sekuensial (`1.8`) + diagnostik `det`/`rec` & provider ONNX, RapidOCR ONNX GPU, *fuzzy tracking* (`>= 0.85`) + *majority voting*, serta filter *noise* Latin, *flash gibberish*, dan *overlap* horizontal. Otomatis paralel di Kaggle 2x T4 (`OCR_WORKERS=2`) dan *auto-fallback* ke ROI lebar untuk episode anomali.
3. **Auto-Glossary & Translate Kontekstual per Episode** — ekstrak istilah/nama baru dari episode awal (1x), lalu kirim seluruh baris 1 episode secara berurutan ke rantai LLM (*Llama `LLAMA_CHUNK=60` → Gemini → Step*, chunk episode `80` dengan carry-over konteks), tanpa *line-level cache*, serta *non-blocking error handling* (`*_review.json`).
4. **Render & Merge** — burn subtitle `.ass` (`below_zh` atau `static` blur) via NVENC, merge seluruh SRT + *chapter timestamps*, dan merge video maraton via `concat -c copy`.

Catatan blur (default `BLUR_MODE="none"`):

- `BLUR_MODE="none"` = tanpa blur — subtitle ID dibakar tepat di bawah hardsub Mandarin (`SUB_POS_MODE="below_zh"`), paling cepat.
- `BLUR_MODE="static"` / `"dynamic"` = menutup area hardsub Mandarin jika dibutuhkan.

**Alur jalankan notebook V3.3 (15 cell):**

1. **Setup Runtime** *(1x per sesi)* — mount Google Drive + install dependensi & font (`onnxruntime-gpu`, `rapidocr`, `tqdm`, `pyyaml`, `Pillow`, `numpy`).
2. **Konfigurasi Drama** — edit `DRAMA_NAME` dan setting di baris paling atas, lalu jalankan cell.
3. **Kalibrasi Konteks & ROI** — ekstrak `drama_context.yaml`, kalibrasi ROI, dan cek visual `roi_preview.jpg`.
4. **Run Pipeline Auto** — `log-colab.txt` → Preflight → Extract → OCR Cepat V3.3 → Translate per Episode.
5. **Render Hardsub Video** — burn subtitle Indonesia via NVENC GPU.
6. **Merge SRT** — gabungkan semua `*_id.srt` + chapter timestamps.
7. **Merge Video (Opsional)** — gabungkan semua episode hardsub menjadi 1 file utuh.
