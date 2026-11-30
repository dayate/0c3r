# Dokumentasi Suba

> **Status:** implementasi sudah ada — hardsub lokal dan notebook Colab, blur band
> opsional (default `none`), translate rantai free-first (llama → Gemini → step). Lihat [../README.md](../README.md)
> untuk kondisi saat ini. Dokumen di bawah adalah catatan keputusan MVP awal.

Dokumen di folder ini menjabarkan keputusan MVP dan kebutuhan teknis awal. **[PRD.md](PRD.md) tetap sumber konteks produk; dokumen MVP di sini mempersempit dan mengklarifikasi keputusan yang sudah diberikan pengguna.**

## Dokumen

| Dokumen | Tujuan |
|---|---|
| [PRD.md](PRD.md) | Konteks produk dan kebutuhan awal |
| [SPEC-MVP.md](SPEC-MVP.md) | Scope MVP, keputusan produk, alur, acceptance criteria, yang ditunda |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Komponen, alur data, tiga jalur, pemrosesan Colab dan lokal |
| [PERFORMANCE.md](PERFORMANCE.md) | Riset performa, bukti eksternal, batas klaim dan hal yang belum terukur |
| [BENCHMARK-PLAN.md](BENCHMARK-PLAN.md) | Protokol untuk mengukur end-to-end dan menguji target pada T4 |
| [BASELINE.md](BASELINE.md) | Angka baseline sebelum perbaikan dan hasil test awal |
| [ANALISA-HASIL-COLAB-2026-11-30.md](ANALISA-HASIL-COLAB-2026-11-30.md) | Analisa lengkap hasil uji Colab T4 10 episode dan audit QA |
| [PLAN-2026-11-30.md](PLAN-2026-11-30.md) | Rencana implementasi perbaikan Suba Fase A–G |
| [PLAN-SPRINT-PENUTUP.md](PLAN-SPRINT-PENUTUP.md) | Papan tiket sprint penutup sebelum merge ke `main` |
| [adr/](adr/) | Catatan keputusan arsitektur (ADR) |

## Keputusan MVP aktif

- Bentuk: Notebook Colab (jalur utama); pipeline lokal hanya untuk testing.
- Runner default: Colab T4 GPU (ketersediaannya harus dicek saat sesi dibuat).
- Source: Mandarin (`zh`) saja untuk saat ini; target: Indonesia (`id`).
- Output: SRT + video hardsub ID.
- Terjemahan: rantai free-first llama → Gemini → step (satu request per
  episode, cap 300 baris), 0 baris Mandarin di SRT ID.
- Blur: `none` (V0) default profil `pc`; `static`/`dynamic` tetap tersedia.
- Jalur hardsub/OCR + Whisper timing adalah MVP; softsub dan Whisper-only ditunda.
- Job harus bisa disambung ulang setelah sesi Colab atau koneksi terputus, dengan cek fingerprint konfigurasi per episode.

## Status bukti

- PRD berisi pengukuran internal untuk softsub, ASR CPU, hardsub CPU/T4 dan DeepL.
- Sumber luar memberi konteks, bukan jaminan hasil Suba. Perangkat, model/checkpoint, bahasa, decoder, ROI, dan pipeline berbeda dapat mengubah performa.
- Target performa final dikunci setelah protokol di [BENCHMARK-PLAN.md](BENCHMARK-PLAN.md) dijalankan di akun dan lingkungan Colab pengguna.
