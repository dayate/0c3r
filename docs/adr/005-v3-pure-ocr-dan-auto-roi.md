# ADR-005: Pipeline Pure OCR V3.0–V3.3, Auto-Probe ROI, dan Translate Kontekstual

- **Tanggal:** 2026-12-05
- **Status:** Aktif (menggantikan default sampling di ADR-001 dan Whisper wajib di ADR-002)
- **Konteks:** Pada skala 70–200 episode *short drama*, pipeline V2 (`FPS=1.0`, `UPSCALE=3`, `TEXT_GATE=True`, `faster-whisper` paralel + `rescan_misses`, serta *line-level translation cache*) terlalu lambat, sering melewatkan hardsub berwarna/dialog cepat, dan kehilangan konsistensi konteks panggilan antarbaris.
- **Keputusan:**
  1. **OCR Murni Native Crop (`ocr_chunk_v3`):** Crop ROI langsung di pipe FFmpeg dengan `FPS=2.5`, `UPSCALE=1`, `TEXT_GATE=False`, `FRAME_DEDUPE_THRESHOLD=1.8`, serta batas deteksi RapidOCR `"Det.limit_type": "max"` dan `"Det.limit_side_len": 960` (`V3.3`).
  2. **Auto-Kalibrasi ROI (`auto_probe_roi`):** Deteksi otomatis pita dialog utama dari 15–20 sampel frame episode 1–2 (`pad_top = min(0.04, 0.75 * med_h)`), simpan ke `drama_context.yaml` bersama `roi_preview.jpg`, dan lakukan *auto-fallback* ke `WIDE_ROI` bila episode > 45 detik menghasilkan `< 3` segmen.
  3. **Fuzzy Tracking & Noise Filtering:** Penggabungan segmen memakai `zh_match_score >= 0.85` + *majority voting*, serta filter *noise* Latin (`is_latin_ocr_noise`), *flash gibberish*, 1-karakter non-dialog, dan *overlap* CJK horizontal.
  4. **ASR Menjadi Opt-In:** `WHISPER_ENABLED=False` dan `ENABLE_FUNASR_VERIFY=False` secara default; `faster-whisper` dihapus dari instalasi default notebook dan digantikan opsi ringan `funasr_verify.py` bila diperlukan.
  5. **Translate Kontekstual per Episode:** Auto-Glossary 1x dari episode awal, penerjemahan sekuensial per episode (`TRANSLATE_EPISODE_CHUNK=80`, `LLAMA_CHUNK=60`), dan error handling non-blocking (`*_review.json`).
- **Alasan:** Memangkas overhead CPU/ASR secara drastis sekaligus meningkatkan presisi timing, konsistensi nama/register terjemahan, dan ketahanan eksekusi batch panjang.

