# ADR-001: Engine OCR dan Sampling 1.0 FPS

> **Status (V3.3):** Ketentuan `FPS = 1.0` digantikan oleh `FPS = 2.5` dan native FFmpeg crop di [ADR-005](005-v3-pure-ocr-dan-auto-roi.md); pilihan engine RapidOCR 3.x GPU di Colab/Kaggle vs 1.2.3 CPU di lokal tetap berlaku.

- **Tanggal:** 2026-11-27 (revisi 2026-11-29)
- **Konteks:** RapidOCR 1.2.3 CPU terlalu lambat di Colab (~5,25 dtk/frame) dan beberapa dialog pendek (~5,5 dtk) lolos dari sampling 0,5 fps.
- **Keputusan:** Colab/Kaggle memakai RapidOCR 3.x (`PP-OCRv6`) di GPU via `onnxruntime-gpu >= 1.27` + cuDNN cu13 dengan `FPS = 1.0`; PC lokal tetap memakai `rapidocr-onnxruntime 1.2.3` CPU. Frame dibaca langsung dari pipe `rawvideo` ffmpeg tanpa menulis JPG ke disk.
- **Alasan:** RapidOCR 3.x GPU memberi percepatan ~8,4x di T4 dengan konfiden lebih tinggi, sementara `1.0 fps` mengurangi subtitle pendek yang terlewat.

