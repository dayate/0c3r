# ADR-003: Rantai Terjemahan Free-First

> **Status (V3.5):** Rantai default pada `TRANSLATE_PROVIDER="auto"` kini mengutamakan **Gemini** (`gemini-3.6-flash` → `gemini-flash-lite-latest` → `gemini-3.1-flash-lite`, mendukung rotasi multi-key `GEMINI_API_KEY` / `GEMINI_API_KEY_2..10` / `GEMINI_API_KEYS` dan fast-skip 429 harian) terlebih dulu, lalu fallback ke **Cloudflare Workers AI** (`@cf/mistralai/mistral-small-3.1-24b-instruct` → `@cf/meta/llama-3.3-70b-instruct-fp8-fast`, `LLAMA_CHUNK=25`), sedangkan TipRouter (`step-3.7-flash`) bersifat opt-in (`TIPROUTER_ENABLED=False` default). Lihat [ADR-005](005-v3-pure-ocr-dan-auto-roi.md).

- **Tanggal:** 2026-11-29 (diperbarui V3.5: 2026-12-15)
- **Konteks:** Penerjemahan berbayar per baris mahal untuk drama panjang dan translator gratis satu titik rawan rate limit / kegagalan parsing nomor.
- **Keputusan:** Gunakan rantai berurutan: Cloudflare Workers AI (`llama-3.3-70b-instruct-fp8-fast`) -> Google Gemini (`3.5-flash-lite` -> `3.1-flash-lite` -> `flash-lite-latest`) -> TipRouter (`step-3.7-flash`) -> daftar review. Parsing dilakukan secara posisional (1:1 sesuai jumlah baris), nama/istilah dari glosarium YAML diterapkan saat transport, dan kegagalan 429 memakai cooldown bertingkat.
- **Alasan:** Menekan biaya ke nol selama kuota gratis tersedia sambil menjamin 0 baris Mandarin lolos ke SRT Indonesia.

