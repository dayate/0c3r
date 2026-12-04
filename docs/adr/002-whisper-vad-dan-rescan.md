# ADR-002: Whisper VAD Per-Interval dan Re-scan Target

> **Status (V3.3):** Jalur Whisper + rescan dinonaktifkan secara default (`WHISPER_ENABLED = False`) sejak V3 demi kecepatan *pure OCR*; lihat [ADR-005](005-v3-pure-ocr-dan-auto-roi.md).

- **Tanggal:** 2026-11-29
- **Konteks:** `faster-whisper` dengan `vad_filter=True` menggabungkan potongan speech tanpa jeda sehingga kata di seberang celah VAD tergabung menjadi segmen panjang (>20 dtk). Selain itu beberapa teks pendek lolos OCR awal.
- **Keputusan:** Hitung interval speech via `get_speech_timestamps` lalu decode tiap interval terpisah (`vad_filter=False`) dan offset timestamp-nya. Segmen Whisper-only di-rescan dengan step rapat (`RESCAN_STEP=0.25`) dan `RESCAN_UPSCALE=4`; yang tetap gagal dibuang dan dicatat ke `*_review_asr.json`.
- **Alasan:** Menghilangkan segmen monster lintas celah VAD sambil mempertahankan timing kata yang presisi (~0,1–0,2 dtk).

