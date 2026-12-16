# Glosarium Domain Suba

Daftar istilah resmi yang dipakai konsisten di kode, UI notebook, dan dokumentasi Suba V3.5.

| Istilah | Definisi | Tempat Dipakai |
|---|---|---|
| **Series** | Satu judul drama (folder di `input/` dan `output/`) beserta seluruh episode video, konteks drama, dan artefak prosesnya. | `shared/series_sync.py`, `cell_01_config.py`, `shared/batch_runner.py` |
| **Stage** | Satu tahap eksekusi pipeline berurutan: `calibrate`, `ocr`, `translate`, `render`, `merge_srt`, `merge_vid` (ditambah `retry` untuk pemulihan episode gagal). | `nb_runtime.py`, `shared/batch_runner.py`, Cell 3–9 |
| **Batch Queue** | Daftar terurut **Series** yang dipilih untuk diproses otomatis dalam satu sesi Batch Mode (lewat widget UI Cell 3B atau `BATCH_SERIES`). | `shared/batch_runner.py`, `cell_03b_batch.py` |
| **Batch Order** | Pola urutan eksekusi **Batch Queue**: `series_first` (selesaikan seluruh `Stage` per `Series` satu per satu; default & hemat disk) atau `stage_first` (selesaikan satu `Stage` untuk seluruh `Series` secara bergantian). | `shared/batch_runner.py`, `cell_03b_batch.py` |
| **Bucket Status** | Klasifikasi siklus hidup **Series**: `WAITING` (belum dikerjakan), `ON-PROGRESS` (sudah punya artefak kerja tetapi belum tuntas), dan `DONE` (seluruh episode + merge selesai). | `shared/series_sync.py`, `cell_01_config.py` |
| **ROI Lock (`roi_locked`)** | Flag pada `drama_context.yaml` yang mengunci koordinat area subtitle (`ROI`) hasil kalibrasi manual agar tidak ditimpa `auto_probe_roi` saat dijalankan ulang atau di Batch Mode. | `shared/roi_probe.py`, `cell_02c_calibrate.py` |
| **Local Episode Cache** | Salinan sementara file `.mp4` di disk lokal (`LOCAL_DIR/episodes/<series_slug>/`) untuk mempercepat I/O FFmpeg/OCR tanpa menyentuh file asli di Google Drive atau Kaggle Input. | `shared/media.py`, `cell_03_extract.py`, `cell_02c_calibrate.py` |
| **Drama Context** | File `drama_context.yaml` per **Series** yang menyimpan judul, daftar nama tokoh/glosarium, metadata episode, dan koordinat `ROI`. | `shared/drama_context.py`, `cell_01_config.py` |
| **Hardsub** | Subtitle yang dibakar permanen ke dalam frame video (`_id_hardsub.mp4`). | `cell_07_render.py`, `cell_09_merge_vid.py` |
