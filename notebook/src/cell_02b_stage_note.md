## 4–7 — Pipeline (Extract → OCR → Whisper → Translate → Blur+Burn)

Lima cell terpisah, jalankan berurutan. Semua tahap resumable:

- **Extract** — episode di-copy ke disk lokal dulu (`/content/suba_local/episodes`, Drive lambat), lalu frame PNG diekstrak per chunk ke `/content/suba_local/frames`. Chunk yang manifest-nya sudah ada dilewati.
- **OCR** — checkpoint per chunk (`work/chunks`), hasil per episode `per_episode/*_ocr.json`. Episode yang JSON-nya sudah ada dilewati, **kecuali fingerprint konfigurasi berubah** — kalau berubah, episode diulang.
- **Whisper (cell 5b, terpisah)** — timing + fusi OCR-Whisper, checkpoint per chunk (`work/chunks/*_whisper_chunk_*.json`), hasil mentah `per_episode/*_whisper.json`. Boleh dilewati, tapi timing kembali ke ±1 detik.
- **Translate** — rantai free-first: llama (Cloudflare) → Gemini 3.5 → 3.1 → flash-lite-latest (Google) → step (TipRouter), satu request per episode cap 300 baris. Cache `work/translate_cache.json`; episode yang semua segmennya sudah diterjemah dilewati. **Tidak ada baris Mandarin yang dibiarkan di SRT ID** — baris gagal masuk `per_episode/*_review.json`.
- **Blur + Burn** — band blur dari bbox OCR, overlay + subtitle ID satu pass ffmpeg. Hardsub yang sudah ada dilewati (hapus file untuk render ulang).
