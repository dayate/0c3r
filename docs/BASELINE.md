# Baseline sebelum perbaikan (log Colab T4, 9 episode, 22,0 menit video)

Extract     274,5 dtk
OCR         671,3 dtk
Whisper     ~597 dtk
Translate    96,7 dtk
Render      278,2 dtk
TOTAL       ~1918 dtk (32,0 menit), 1,46x realtime

Baris dibuang saat re-scan Whisper-only: 28 (+2 ASR berulang) dari 544 baris akhir
Episode dengan kepadatan subtitle < 70% median: 01, 09, 10 (batch 10), 13 (batch 15)
Output vs source (lokal): 16,7 MB vs 5,5 MB = 3,1x
Lokal CPU 1 episode (158,1 dtk): OCR 417,2, Whisper 483,7, Translate 65,5, Render 50,3, wall 648,3

## Hasil test awal

Tanggal: 2026-11-30, branch `perbaikan-log-nyata`, commit `c730e63`.

- `python -m pytest tests -q` -> `collected 0 items`, `no tests ran` (exit 5).
  Isi `tests/` adalah skrip self-check (assert di level modul), bukan fungsi `test_*`,
  jadi pytest tidak mengoleksi apa pun. Ini juga akan membuat langkah CI di task F5
  gagal (exit 5) kalau tidak diubah.
- `python tests/test_notebook_cells.py` -> exit 0, semua cek lulus.
- `python tests/test_render.py` -> exit 0, semua cek lulus.
- Lingkungan venv belum punya `pytest` dan `gradio`; keduanya dipasang manual
  (`pip install pytest gradio`) supaya modul test bisa diimpor. `gradio` tidak
  tercantum di `requirements-local.txt` padahal `tests/test_render.py` mengimpornya.
