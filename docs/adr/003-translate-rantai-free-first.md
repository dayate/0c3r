# ADR-003: Rantai Terjemahan Free-First

- **Tanggal:** 2026-11-29
- **Konteks:** Penerjemahan berbayar per baris mahal untuk drama panjang dan translator gratis satu titik rawan rate limit / kegagalan parsing nomor.
- **Keputusan:** Gunakan rantai berurutan: Cloudflare Workers AI (`llama-3.3-70b-instruct-fp8-fast`) -> Google Gemini (`3.5-flash-lite` -> `3.1-flash-lite` -> `flash-lite-latest`) -> TipRouter (`step-3.7-flash`) -> daftar review. Parsing dilakukan secara posisional (1:1 sesuai jumlah baris), nama/istilah dari glosarium YAML diterapkan saat transport, dan kegagalan 429 memakai cooldown bertingkat.
- **Alasan:** Menekan biaya ke nol selama kuota gratis tersedia sambil menjamin 0 baris Mandarin lolos ke SRT Indonesia.

