# ADR-004: Default Mode Blur `none` (V0)

- **Tanggal:** 2026-11-28
- **Konteks:** Filter blur (`static`/`dynamic`) memperlambat render dan `dynamic` dengan ratusan segmen membebani memori filter graph ffmpeg.
- **Keputusan:** Default `BLUR_MODE = "none"` (subtitle Indonesia dibakar di bagian bawah video tanpa blur); mode `static` dan `dynamic` tetap tersedia, dengan batas aman `BLUR_MAX_SEGMENTS = 120` pada `dynamic` yang otomatis turun ke `static` bila terlampaui.
- **Alasan:** Memberi render tercepat sebagai bawaan sambil menjaga fallback aman bila mode blur diaktifkan.

