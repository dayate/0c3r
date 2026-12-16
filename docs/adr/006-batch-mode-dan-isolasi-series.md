# ADR-006: Batch Mode Auto-Run (Cell 3B), Isolasi Cache Lokal, dan Lazy Debug Log

- **Tanggal:** 2026-12-16
- **Status:** Aktif
- **Konteks:**
  Uji coba real multi-series secara bergantian (*interleaved*) di Google Colab pada 3 judul (`Menikah-Lagi`, `Tian Tianyi 2`, `Kolosal` — total 219 episode) menunjukkan pipeline V3.5 stabil secara kualitas dan kecepatan terjemahan, tetapi mengungkap kebutuhan otomatisasi batch serta tiga risiko pola kerja multi-series:
  1. **Kebutuhan Batch Mode:** Memproses banyak *Series* secara manual satu per satu di Cell 2–9 memakan waktu operator; pengguna membutuhkan antrean otomatis (*Batch Queue*) yang bisa berjalan berurutan (`series_first` atau `stage_first`).
  2. **Tabrakan & penumpukan disk lokal:** `LOCAL_DIR/episodes/` sebelumnya bersifat datar (`<nama_file>.mp4`), sehingga file dengan nama generik (mis. `001.mp4`) antar-*Series* berisiko saling menimpa dan salinan `.mp4` menumpuk melewati batas disk (terutama 20 GB di Kaggle).
  3. **Blok log kosong `(rotate/empty)`:** Rotasi `log-colab.txt` saat `sync_all_series()` atau pergantian `Series` langsung membuka file dan menulis header sesi sebelum ada output tahap yang benar-benar ditulis.
- **Keputusan:**
  1. **Batch Mode Terintegrasi (`cell_03b_batch.py` + `shared/batch_runner.py`):** Ditambahkan sebagai **Cell 3B** tepat setelah Kalibrasi di kedua notebook utama (`colab-suba-hardsub-v3.ipynb` dan `kaggle-suba-hardsub-v3.ipynb`, total 21 cell) agar tidak menggeser penomoran Cell 4–9.
  2. **Urutan & Gate Keamanan Batch:** Mendukung `series_first` (default) dan `stage_first`, *auto-calibrate* non-blocking (`_BATCH_NON_INTERACTIVE=True`) yang tetap menghormati `roi_locked=True`, **auto-retry 1x** sebelum merge bila ada episode belum lengkap, serta **continue-on-error** per *Series* (jika masih belum lengkap setelah retry, `merge_vid` dilewati dan *Series* tetap di `ON-PROGRESS`, lalu lanjut ke *Series* berikutnya dan menulis `batch_summary.json`).
  3. **Isolasi & Pembersihan Cache Lokal per Series:** Video lokal dipisah ke `LOCAL_DIR/episodes/<series_slug>/` (`series_local_slug`, dengan fallback datar saat `DRAMA_NAME` kosong demi kompatibilitas). Pada Batch Mode (`BATCH_CLEAN_LOCAL=True`), folder cache lokal *Series* dihapus otomatis setelah tahap `render` selesai; file sumber di Drive/Input dan hasil di `output/` tidak pernah disentuh.
  4. **Lazy Debug Log:** Rotasi dan resume `log-colab.txt` saat pergantian *Series* tidak membuka file maupun menulis header sesi sampai ada baris log/output nyata pertama.
  5. **Pengetatan Filter Noise Latin:** Menambahkan deteksi artefak keypad terbungkus angka (`8 ruv 0`, `4 Go 7 PQRD 8`) dan token tanpa vokal pada `is_latin_ocr_noise` sambil mempertahankan kata wajar dan angka-satuan valid.
- **Konsekuensi & Trade-Off:**
  - `series_first` menjadi default karena membebaskan ruang disk lokal setelah setiap *Series* selesai render; mode `stage_first` tetap tersedia, tetapi pada batch banyak *Series* di Kaggle 20 GB berisiko menumpuk video mentah lokal hingga masing-masing *Series* mencapai tahap `render`.
  - Penambahan Cell 3B mengubah jumlah cell notebook dari 19 menjadi 21.
