# Rencana Implementasi Perbaikan Suba (0c3r)

**Untuk:** developer (Anda) dan model AI free tier dengan reasoning rendah
**Dasar:** analisis kode repo + log nyata Colab (T4) dan lokal (CPU), 29-30 Nov 2026
**Jumlah task:** 42 task otomatis (A1 sampai G1), ditambah 5 task manual yang hanya bisa dikerjakan manusia

## Ringkasan

Dokumen ini mengubah semua temuan analisis menjadi daftar task kecil. Setiap task punya: file yang disentuh, langkah bernomor, contoh kode, dan cara mengecek bahwa task sudah benar. Satu task cukup dikerjakan dalam satu sesi AI.

Urutan besarnya:

1. **Fase 0** Persiapan dan catat angka baseline.
2. **Fase A** Keamanan dan kesiapan publik (cepat, risiko rendah).
3. **Fase B** Log dan pengukuran (supaya perbaikan berikutnya bisa dibuktikan).
4. **Fase C** Kebenaran hasil: subtitle tidak hilang, normalisasi benar, validator berlaku di semua jalur.
5. **Fase D** Preflight (gagal cepat, bukan setelah 10 menit).
6. **Fase E** Performa (extract, OCR, paralel, ukuran output).
7. **Fase F** Rapikan kode dan struktur folder.
8. **Fase G** Ukur ulang dan bandingkan dengan baseline.

Yang **tidak** dikerjakan, karena log nyata membantah masalahnya: membalik urutan rantai terjemahan (Llama berhasil 459/459 baris, terjemahan hanya 5% waktu), dan menurunkan chunk Llama (chunk terbesar di log hanya 77 baris dan selalu utuh). Cooldown 429 tetap ada (task C6) tapi berprioritas rendah karena belum ada satu pun 429 di log.

---

## 1. Aturan wajib untuk AI pelaksana

Bagian ini harus selalu disertakan saat memberi task ke AI.

1. **Kerjakan satu task saja per sesi.** Jangan lompat ke task lain walau terlihat gampang.
2. **Jangan baca seluruh repo.** Buka hanya file yang disebut di task. Untuk mencari kode, pakai `grep -rn "kata_kunci" .`.
3. **Jangan menebak.** Kalau fungsi atau file yang disebut tidak ditemukan, berhenti dan tulis: "Tidak ketemu: <nama>. Menunggu arahan." Jangan membuat versi baru sendiri.
4. **Jangan mengubah hal di luar task.** Tidak ada rename, format ulang, atau perapian yang tidak diminta.
5. **Nama variabel di contoh kode hanya sketsa.** Sesuaikan dengan nama yang benar-benar ada di file. Logikanya yang harus sama.
6. **Setelah mengubah, selalu jalankan perintah di bagian "Selesai kalau".** Tempel hasilnya di jawaban.
7. **Satu task = satu commit.** Format pesan: `fix(A1): pindahkan account ID Cloudflare ke secret`.
8. **Kalau hasil cek gagal dua kali,** berhenti dan laporkan error lengkapnya. Jangan terus mencoba cara acak.
9. **Jangan pernah menulis API key, token, atau account ID asli** ke file mana pun.
10. **Bahasa komentar kode dan pesan log: Indonesia**, sama seperti kode yang sudah ada.

### Template prompt untuk AI (salin, ganti bagian dalam kurung siku)

```prompt
Kamu adalah asisten coding. Kerjakan HANYA task [ID TASK] dari dokumen "Rencana Implementasi Perbaikan Suba".

Aturan:
- Buka hanya file yang disebut di task. Cari kode dengan grep.
- Kalau sesuatu tidak ditemukan, berhenti dan laporkan. Jangan menebak.
- Jangan mengubah hal di luar task.
- Setelah selesai, jalankan perintah di bagian "Selesai kalau" dan tempel hasilnya.
- Jangan menulis key/token/account ID asli ke file.

Berikut teks task:
[TEMPEL SELURUH BAGIAN TASK DI SINI]

Balas dengan: (1) daftar file yang kamu ubah, (2) diff singkat, (3) hasil perintah cek.
```

---

## 2. Peta masalah ke task

| Masalah yang ditemukan | Task |
|---|---|
| Account ID Cloudflare tertulis di repo | A1 |
| Tidak ada LICENSE, deskripsi, topics | A2 |
| `suba_config.json` berisi path pribadi dan bahasa di luar scope | A3 |
| Sel pertama notebook (`nb_new_md0.md`) berisi angka usang | A4 |
| README tidak sinkron (key wajib, blur, provider) dan tidak ada tabel secret | A5 |
| Nama pribadi di kode, nama provider tidak konsisten | A6 |
| Catatan hukum dan scope belum ada | A7 |
| Log 90% kebisingan RapidOCR dan kode warna ANSI | B1 |
| Gate teks tidak terukur di notebook | B2 |
| Tidak ada bukti OCR pakai GPU atau CPU | B3 |
| Tidak ada ringkasan akhir per tahap di notebook | B4 |
| Ukuran output vs source tidak tercatat di Colab | B5 |
| Label "dipotong" dipakai untuk dua arti, persen render menyesatkan | B6 |
| Normalisasi tidak idempoten, bug pemecahan segmen | C1, C2 |
| Jalur merge SRT melewati validator | C3 |
| Glosarium satu drama tertanam di kode | C4 |
| Peringatan key Gemini hanya sekali, varian lain tetap dicoba | C5 |
| Circuit breaker 429 permanen per sesi | C6 |
| Merge video `-c copy` tanpa cek kompatibilitas | C7 |
| Subtitle hilang diam-diam, tanpa ringkasan | C8 |
| Kepadatan subtitle episode tidak diperiksa | C9 |
| Konflik fusi OCR-Whisper 31-43% tanpa audit | C10 |
| 10 baris non-Mandarin lolos tanpa dicek | C11 |
| Profil `pc` jatuh ke CPU tanpa peringatan | D2 |
| Pipeline baru tahu key hilang setelah 10 menit | D1 |
| Frame menumpuk di disk | E1 |
| Text gate tidak bekerja di notebook (~50% frame kosong ikut OCR) | E2 |
| Frame identik di-OCR berulang | E3 |
| Extract 17x lebih lambat dari lokal (tulis JPG) | E4 |
| OCR dan Whisper berurutan di notebook (lokal sudah paralel) | E5 |
| Output 3,1x source, HEVC berisiko di Android | E6 |
| Filter blur menumpuk untuk episode banyak segmen | E7 |
| HF Hub tanpa token | E8 |
| Duplikasi validator, kartu nama, utilitas SRT di 3 sampai 5 tempat | F1, F2, F3 |
| Nama file `nb_new_*` | F4 |
| Tidak ada CI | F5 |
| Notebook `.ipynb` tidak di-commit | F6 |
| Dua GUI duplikat | F7 |
| Struktur docs dan root berat | F8 |
| Cache terjemahan tidak dibagi Colab dan lokal | F9 |

---

## 3. Fase 0: Persiapan

### T0.1 Buat branch dan catat baseline

**Tujuan:** punya titik awal yang bisa dikembalikan, dan angka pembanding.

**Langkah:**
1. Jalankan:
```bash
git checkout -b perbaikan-log-nyata
git status
```
2. Buat file `docs/BASELINE.md` dengan isi persis di bawah ini (angka dari log nyata 29 Nov 2026, sesi Colab T4, 9 episode, 22,0 menit video).

```text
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
```

**Selesai kalau:** `git branch --show-current` menampilkan `perbaikan-log-nyata` dan file `docs/BASELINE.md` ada.

### T0.2 Jalankan test yang sudah ada

**Langkah:**
1. Jalankan `python -m pytest tests -q`. Kalau pytest belum ada: `pip install pytest`.
2. Catat hasil (berapa lulus, berapa gagal) di bagian bawah `docs/BASELINE.md` dengan judul `## Hasil test awal`.

**Selesai kalau:** ada catatan hasil test. Kalau ada test yang gagal sebelum diubah apa pun, tulis namanya, jangan diperbaiki sekarang.

---

## 4. Fase A: Keamanan dan kesiapan publik

### A1 Pindahkan account ID Cloudflare ke secret

**File:** `notebook/src/nb_new_config.py` (cari dengan `grep -rn "api.cloudflare.com" .`)

**Masalah:** `CF_API_URL` memuat account ID lengkap di repo publik.

**Langkah:**
1. Ganti URL tetap menjadi dibangun dari secret:
```python
CF_ACCOUNT_ID = _get_secret("CF_ACCOUNT_ID")  # pakai helper secret yang sudah ada
CF_API_URL = (
    f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/v1/chat/completions"
    if CF_ACCOUNT_ID else ""
)
```
2. Sesuaikan path akhir URL dengan yang lama (jangan ubah bagian setelah `/accounts/<id>/`).
3. Di fungsi yang memanggil Llama, kalau `CF_API_URL` kosong, catat satu baris log "Llama dilewati: CF_ACCOUNT_ID atau CF_API_TOKEN tidak ada" lalu lewati provider itu.
4. Tambahkan `CF_ACCOUNT_ID` ke tabel secret di README (dikerjakan penuh di A5).

**Selesai kalau:**
```bash
grep -rnE "[0-9a-f]{32}" notebook/ *.py README.md
```
tidak menampilkan account ID lama. Catatan untuk manusia: setelah ini, pertimbangkan merotasi token Cloudflare dan mengecek riwayat git, karena ID lama tetap ada di commit lama.

**Jangan:** menulis account ID baru atau lama di file mana pun.

### A2 Tambahkan LICENSE

**Langkah:**
1. Buat file `LICENSE` berisi teks MIT standar, tahun 2026, nama pemegang hak cipta: `dayate`.
2. Di README, tambahkan baris di bagian paling bawah: `Lisensi: MIT. Lihat file LICENSE.`

**Selesai kalau:** `head -3 LICENSE` menampilkan `MIT License`.

**Manual setelahnya (lihat M4):** isi deskripsi dan topics repo lewat halaman GitHub.

### A3 Bersihkan `suba_config.json`

**File:** `suba_config.json`

**Langkah:**
1. Buka file. Hapus nilai `BASE_DIR` yang berisi path `D:\...`. Ganti jadi string kosong `""`.
2. Pada `SUPPORTED_LANGUAGES`, sisakan hanya Mandarin (`zh`). Hapus `en` dan `ko`.
3. Cari kode yang membaca `BASE_DIR` dengan `grep -rn "BASE_DIR" .`. Pastikan nilai kosong tidak membuat crash: kalau kosong, pakai folder kerja saat ini.

**Selesai kalau:**
```bash
grep -n "D:\\\\" suba_config.json
python -c "import json;print(json.load(open('suba_config.json')))"
```
Perintah pertama tidak menampilkan apa pun, perintah kedua tidak error.

### A4 Perbaiki sel pertama notebook (`nb_new_md0.md`)

**Masalah:** sel ini masih menulis FPS 0,5 dan Whisper `small` beam 1, padahal config memakai 1,0 fps dan `large-v3-turbo`.

**Langkah:**
1. Buka `notebook/src/nb_new_config.py`, catat nilai sebenarnya: `FPS`, model Whisper, `BLUR_MODE`, urutan cell.
2. Buka `notebook/src/nb_new_md0.md`. Ganti SEMUA angka dan nama model supaya sama dengan config.
3. Tambahkan satu paragraf: "Default blur adalah `none`. Teks Mandarin asli tetap terlihat di bawah subtitle Indonesia. Ubah `BLUR_MODE` kalau ingin menutupnya."
4. Pastikan daftar urutan cell di sel ini sama dengan urutan cell di `build_colab_nb.py`.

**Selesai kalau:**
```bash
grep -nE "0[.,]5 ?fps|small|beam" notebook/src/nb_new_md0.md
```
tidak menampilkan angka usang.

### A5 Perbarui README

**File:** `README.md`

**Langkah:**
1. Tambahkan bagian `## Secret yang dibutuhkan` dengan tabel ini:

```text
| Nama | Wajib? | Fungsi | Cara dapat |
| CF_ACCOUNT_ID | Opsional | Akun Cloudflare untuk Llama (terjemahan gratis) | Dashboard Cloudflare |
| CF_API_TOKEN | Opsional | Token Workers AI | Dashboard Cloudflare |
| GEMINI_API_KEY | Opsional | Terjemahan cadangan gratis | Google AI Studio |
| TIPROUTER_API_KEY | Opsional | Cadangan terakhir (berbayar) | Akun TipRouter |
| HF_TOKEN | Opsional | Unduh model Whisper lebih cepat | huggingface.co/settings/tokens |
```
(Tulis dalam tabel markdown yang benar, kolom dipisah `|`.)

2. Cari kalimat yang menyebut `TIPROUTER_API_KEY` "wajib". Ubah: "Minimal satu dari tiga provider (Cloudflare, Gemini, TipRouter) harus punya key. Kalau tidak ada satu pun, pipeline berhenti di tahap preflight."
3. Cari klaim `ALWAYS_BLUR` menutup risiko Mandarin bocor. Ganti jadi penjelasan jujur: default `BLUR_MODE = "none"`, jadi `ALWAYS_BLUR` tidak berpengaruh sampai mode blur diaktifkan.
4. Tambahkan bagian `## Quickstart` berisi langkah: buka notebook (badge dikerjakan di F6), isi secret, taruh video di folder input, Run all, ambil hasil di folder merged.

**Selesai kalau:** `grep -n "wajib" README.md` tidak lagi menyebut TipRouter sebagai satu-satunya key wajib.

### A6 Konsistenkan nama provider, hapus nama pribadi

**Langkah:**
1. `grep -rniE "ciprouter|tiprouter" . --include=*.py --include=*.md`. Pilih satu ejaan (gunakan yang sama dengan nama variabel environment, yaitu `TIPROUTER`). Ganti semua yang lain.
2. `grep -rniE "taufik" . --include=*.py --include=*.md`. Ganti nama orang dengan kata netral, misalnya "keputusan 2026-11-28".

**Selesai kalau:** kedua `grep` tidak menampilkan hasil.

### A7 Tambahkan catatan hukum dan scope

**Langkah:** di README, bagian `## Batasan`, tulis tiga butir:
1. Hanya mendukung hardsub Mandarin ke subtitle Indonesia.
2. Untuk pemakaian pribadi atau riset. Mendistribusikan ulang video drama berhak cipta bisa melanggar hukum.
3. Hasil terjemahan mesin, perlu ditinjau manusia sebelum dipublikasikan.

**Selesai kalau:** bagian `## Batasan` ada di README.

---

## 5. Fase B: Log dan pengukuran

Kerjakan fase ini sebelum Fase E, karena semua klaim performa nanti dibuktikan lewat log.

### B1 Senyapkan RapidOCR dan buang kode warna ANSI

**File:** cell setup (cari `grep -rn "debug-log" notebook/src`) dan `local_pipeline.py`

**Langkah:**
1. Di awal cell setup, setelah impor, tambahkan:
```python
import logging
logging.getLogger("RapidOCR").setLevel(logging.ERROR)
```
2. Cari fungsi yang menulis output ke `log-colab.txt`. Sebelum menulis ke file, bersihkan kode ANSI:
```python
import re
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

def strip_ansi(text):
    return _ANSI_RE.sub("", text)
```
Panggil `strip_ansi(...)` pada teks yang ditulis ke file (jangan pada tampilan layar).
3. Lakukan hal yang sama untuk logger di `local_pipeline.py` jika ia menulis ke `log.txt`.

**Selesai kalau:** jalankan satu episode pendek, lalu:
```bash
grep -c "text detection result is empty" log-colab.txt
grep -c $'\x1b\\[' log-colab.txt
```
Keduanya `0` untuk sesi baru.

### B2 Cetak statistik gate teks di notebook

**File:** `notebook/src/nb_new_ocr.py`

**Langkah:**
1. Cari tempat frame dicek apakah berisi teks putih (gate). Cari dengan `grep -n "gate\|TEXT_GATE" notebook/src/nb_new_ocr.py`.
2. Hitung dua angka per episode: `total_frame` dan `frame_berteks`.
3. Ubah baris log chunk jadi seperti lokal:
```python
dlog(f"  [ocr] chunk {a}-{b}s frames={total_frame} berteks={frame_berteks} segmen={len(segs)} ocr={dt:.1f}s")
```

**Selesai kalau:** log OCR memuat `berteks=` dan angkanya lebih kecil dari `frames=` untuk episode normal.

### B3 Catat provider ONNX yang dipakai

**File:** cell OCR, tepat setelah engine RapidOCR dibuat.

**Langkah:** tambahkan:
```python
import onnxruntime as ort
dlog(f"[ocr] ONNX providers tersedia: {ort.get_available_providers()}")
```

**Selesai kalau:** log Colab T4 menampilkan `CUDAExecutionProvider`. Kalau tidak ada, itu temuan penting: laporkan ke pemilik proyek, jangan diperbaiki dalam task ini.

### B4 Ringkasan waktu per tahap di akhir run

**File:** cell terakhir sebelum merge, atau cell merge (`nb_new_merge_srt.py`).

**Langkah:**
1. Pada tiap cell tahap (extract, ocr, whisper, translate, render), simpan waktu ke satu dict global, mis. `STAGE_TIMES = {"extract":0.0, "ocr":0.0, ...}` (buat di cell config, dengan pola `if "STAGE_TIMES" not in globals(): STAGE_TIMES = {}` sementara, nanti diganti di F3).
2. Tambahkan fungsi cetak ringkasan di akhir:
```python
def print_summary(stage_times, wall_total):
    dlog("=== ringkasan tahap ===")
    for k, v in stage_times.items():
        dlog(f"  {k:<10} {v:7.1f}s")
    dlog(f"  wall total {wall_total:7.1f}s")
```
3. Panggil di cell paling akhir.

**Selesai kalau:** akhir log memuat blok `=== ringkasan tahap ===` dengan 5 baris tahap.

### B5 Catat ukuran output vs source di render

**File:** `notebook/src/nb_new_render.py`

**Langkah:** setelah render sukses, tambahkan:
```python
import os
src_mb = os.path.getsize(src_path) / 1e6
out_mb = os.path.getsize(out_path) / 1e6
dlog(f"  [render] ukuran output {out_mb:.1f} MB (source {src_mb:.1f} MB, {out_mb/src_mb:.1f}x)")
```
Sesuaikan `src_path` dan `out_path` dengan nama variabel asli.

**Selesai kalau:** log render memuat baris `ukuran output ... x)`.

### B6 Perjelas label log yang menyesatkan

**Langkah:**
1. `grep -rn "dipotong" notebook/src`. Di tahap fusi/whisper, ganti label jadi `durasi_dipangkas`. Di tahap translate, ganti jadi `teks_dipotong`.
2. `grep -n "\[render\] .*%" notebook/src/nb_new_render.py`. Ubah format agar jelas: `[render] 40% posisi video (64.2s berlalu)`. Pakai waktu dinding sejak render mulai, bukan posisi video, untuk bagian dalam kurung.

**Selesai kalau:** tidak ada lagi label `dipotong=` tanpa awalan di log baru.

---

## 6. Fase C: Kebenaran hasil

Kerjakan C1 lebih dulu. Test itu jadi jaring pengaman untuk C2.

### C1 Unit test normalisasi (termasuk idempoten)

**File baru:** `tests/unit/test_normalize.py`

**Langkah:**
1. Cari cara file validator diimpor di test yang sudah ada (`grep -rn "nb_new_validate" tests`). Pakai cara yang sama.
2. Tulis test berikut (sesuaikan nama field dengan struktur segmen asli):
```python
import copy

def seg(start, end, zh, idt):
    return {"start": start, "end": end, "text_zh": zh, "text_id": idt}

def test_idempoten():
    data = [seg(0.0, 3.0, "你好", "Halo apa kabar kamu hari ini sayang"),
            seg(3.0, 3.1, "再见", "Sampai jumpa")]
    sekali = normalize_segments(copy.deepcopy(data))
    dua_kali = normalize_segments(copy.deepcopy(sekali))
    assert sekali == dua_kali

def test_overlap_tidak_ada():
    data = [seg(0.0, 3.0, "a", "satu"), seg(2.0, 4.0, "b", "dua")]
    out = normalize_segments(copy.deepcopy(data))
    for a, b in zip(out, out[1:]):
        assert a["end"] <= b["start"] + 1e-6

def test_tidak_ada_text_id_kosong_setelah_pecah():
    panjang = " ".join(["kata"] * 60)
    data = [seg(0.0, 8.0, "你好" * 30, panjang)]
    out = normalize_segments(copy.deepcopy(data))
    assert all(s["text_id"].strip() for s in out)
```
3. Jalankan: `python -m pytest tests/unit/test_normalize.py -q`.

**Selesai kalau:** test dibuat dan dijalankan. **Diharapkan sebagian GAGAL sebelum C2** (terutama idempoten dan pecah). Itu normal. Catat mana yang gagal.

### C2 Perbaiki `normalize_segments`

**File:** `notebook/src/nb_new_validate.py` (dan salinannya sampai F2 selesai: translate dan render)

**Masalah:** (a) memanggil dua kali memberi hasil berbeda, (b) segmen lebih dari 2 baris dipecah sekali, dipandu `text_zh` dan `text_id` terpisah sehingga bisa menghasilkan `text_id` kosong.

**Aturan baru (tulis ini sebagai komentar di atas fungsi):**
1. Pemecahan dipandu hanya oleh `text_id`, karena itu yang dirender.
2. Pecah berulang sampai tiap potongan maksimal 2 baris.
3. Durasi dibagi sebanding jumlah karakter tiap potongan, tiap potongan minimal `MIN_DUR`.
4. `text_zh` hanya ditempel di potongan pertama, potongan lain `text_zh = ""`. Cek dulu apakah validator mewajibkan `text_zh` tidak kosong. Kalau ya, salin `text_zh` penuh ke semua potongan.
5. Fungsi harus menghasilkan output yang sama bila dipanggil dua kali (idempoten).

**Sketsa kode pemecah:**
```python
def _split_lines(lines, max_lines=2):
    """Kelompokkan baris jadi potongan berisi maksimal max_lines baris."""
    return [lines[i:i + max_lines] for i in range(0, len(lines), max_lines)]

def _split_segment(s):
    lines = s["text_id"].split("\n")
    if len(lines) <= 2:
        return [s]
    groups = _split_lines(lines)
    total_chars = sum(len("".join(g)) for g in groups) or 1
    dur = s["end"] - s["start"]
    out, t = [], s["start"]
    for i, g in enumerate(groups):
        share = len("".join(g)) / total_chars
        d = max(dur * share, MIN_DUR)
        out.append({**s, "start": t, "end": min(t + d, s["end"]),
                    "text_id": "\n".join(g),
                    "text_zh": s["text_zh"] if i == 0 else ""})
        t += d
    return out
```
Panggil `_split_segment` untuk tiap segmen di dalam `normalize_segments`, sebelum langkah pemangkasan overlap.

**Selesai kalau:** `python -m pytest tests/unit/test_normalize.py -q` lulus semua. Catat juga hasil `python -m pytest tests -q` tidak lebih buruk dari baseline.

**Jangan:** mengubah angka `MAX_CHARS_PER_LINE`, `MIN_DUR`, `MAX_DUR`.

### C3 Terapkan validator di merge SRT

**File:** `notebook/src/nb_new_merge_srt.py`

**Langkah:**
1. Cari tempat segmen dibaca dari `*_ocr.json` lalu langsung ditulis ke SRT.
2. Sebelum menulis, tambahkan:
```python
segs = normalize_segments(segs)
assert_valid_segments(segs, episode_name)
```
3. Kalau `normalize_segments` belum tersedia di cell ini, jangan menyalin. Tambahkan `require("normalize_segments", "cell validator")` (fungsi `require` dibuat di F3; sampai itu selesai, cukup `assert "normalize_segments" in globals(), "Jalankan cell validator dulu"`).

**Selesai kalau:** jalankan merge pada folder berisi `_ocr.json` yang sengaja diedit sehingga satu `text_id` berisi karakter Mandarin. Merge harus gagal dengan pesan jelas.

### C4 Pisahkan glosarium per drama

**File:** `notebook/src/nb_new_translate.py`, `nb_new_config.py`, plus file baru `glossary/default.yaml`

**Masalah:** nama tokoh (Han Muchen, Wen Yi) tertanam di `NAME_OVERRIDES` dan di system prompt. Aturan `"瘟疫": "Wen Yi"` merusak drama lain karena 瘟疫 artinya "wabah".

**Langkah:**
1. Buat folder `glossary/` dan dua file:
```yaml
# glossary/default.yaml
names: {}
overrides: {}
role_words: []
```
```yaml
# glossary/han-muchen-drama.yaml
names:
  韩慕辰: Han Muchen
  温怡: Wen Yi
overrides:
  瘟疫: Wen Yi   # khusus drama ini, Whisper salah dengar nama
```
2. Di config tambahkan `GLOSSARY_FILE = "glossary/default.yaml"` dan fungsi:
```python
import yaml
def load_glossary(path):
    with open(path, encoding="utf-8") as f:
        g = yaml.safe_load(f) or {}
    return g.get("names", {}), g.get("overrides", {}), g.get("role_words", [])
```
3. Ganti `NAME_OVERRIDES` yang tertanam dengan hasil `load_glossary`. Pindahkan isi lama ke `han-muchen-drama.yaml`.
4. Di system prompt (cari `grep -n "Han Muchen\|Wen Yi" notebook/src/*.py`), hapus nama tetap. Bangun kalimat nama secara dinamis dari `names`:
```python
daftar = "; ".join(f"{zh} = {idn}" for zh, idn in names.items())
prompt_nama = f"Gunakan penulisan nama ini: {daftar}." if daftar else ""
```
5. Masukkan **isi** file glosarium (bukan hanya namanya) ke fingerprint resume, supaya mengubah glosarium memproses ulang episode. Cari fungsi fingerprint dengan `grep -n "fingerprint\|config_hash" notebook/src/*.py`, lalu tambahkan hash isi file.
6. `_ROLE_WORDS` (empat salinan) pindahkan ke `role_words` di YAML default. Isinya tetap sama dengan daftar lama, jadi isi `default.yaml` dengan daftar jabatan umum yang sudah ada (bukan khusus drama).

**Selesai kalau:**
```bash
grep -rn "Han Muchen\|Wen Yi\|瘟疫" notebook/ *.py
```
tidak menampilkan apa pun di kode (hanya boleh ada di `glossary/han-muchen-drama.yaml`).

### C5 Lewati semua varian Gemini bila key tidak ada

**File:** `notebook/src/nb_new_translate.py`

**Langkah:**
1. Di awal rantai terjemahan, cek key sekali per provider:
```python
aktif = []
if CF_API_TOKEN and CF_ACCOUNT_ID: aktif.append("llama")
else: dlog("[tr] Llama dilewati: CF_API_TOKEN/CF_ACCOUNT_ID tidak ada")
if GEMINI_API_KEY: aktif += ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-flash-lite-latest"]
else: dlog("[tr] Gemini (3 varian) dilewati: GEMINI_API_KEY tidak ada")
if TIPROUTER_API_KEY: aktif.append("step")
else: dlog("[tr] Step dilewati: TIPROUTER_API_KEY tidak ada")
```
2. Jalankan rantai hanya untuk `aktif`.
3. Kalau `aktif` kosong, hentikan dengan `RuntimeError("Tidak ada provider terjemahan yang punya key")`.

**Selesai kalau:** jalankan tanpa key Gemini: log menampilkan SATU baris "Gemini (3 varian) dilewati" dan tidak ada baris "0/39" untuk varian Gemini.

### C6 Ganti circuit breaker 429 dengan cooldown (prioritas rendah)

**File:** `notebook/src/nb_new_translate.py` (cari `_DOWN_PROVIDERS`)

**Catatan:** di log nyata belum pernah ada 429. Kerjakan terakhir di fase C.

**Langkah:** ganti himpunan `_DOWN_PROVIDERS` dengan:
```python
import time
_DOWN_UNTIL = {}
_COUNT_429 = {}

def mark_429(provider):
    n = _COUNT_429.get(provider, 0) + 1
    _COUNT_429[provider] = n
    cooldown = 60 if n < 3 else 10**9   # 3x 429 baru mati permanen
    _DOWN_UNTIL[provider] = time.time() + cooldown
    dlog(f"[tr] {provider} kena 429 ke-{n}, jeda {60 if n < 3 else 'sisa sesi'}")

def is_down(provider):
    return time.time() < _DOWN_UNTIL.get(provider, 0)
```
Ganti semua pengecekan lama `provider in _DOWN_PROVIDERS` dengan `is_down(provider)`, dan semua penambahan ke himpunan dengan `mark_429(provider)`.

**Selesai kalau:** `grep -n "_DOWN_PROVIDERS" notebook/src/*.py` kosong, dan test cepat ini lulus:
```python
def test_cooldown():
    mark_429("x"); assert is_down("x")
```

### C7 Cek kompatibilitas sebelum merge video `-c copy`

**File:** `notebook/src/nb_new_merge_vid.py`

**Langkah:**
1. Tambahkan fungsi yang membaca parameter tiap episode dengan ffprobe:
```python
import subprocess, json

def probe(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "stream=codec_name,width,height,r_frame_rate,sample_rate",
        "-of", "json", path])
    return json.loads(out)["streams"]

def seragam(paths):
    ref = probe(paths[0])
    return all(probe(p) == ref for p in paths[1:])
```
2. Sebelum concat: kalau `seragam(paths)` benar, pakai `-c copy` seperti sekarang. Kalau tidak, catat daftar yang berbeda di log, lalu concat dengan encode ulang (`-c:v libx264 -c:a aac`).
3. Ganti `__import__("re").split(...)` dengan `import re` di bagian atas file.

**Selesai kalau:** merge dua video berbeda resolusi menghasilkan file yang bisa diputar, dan log menyebut "parameter tidak seragam, encode ulang".

### C8 Ringkasan baris yang dibuang

**File:** `notebook/src/nb_new_whisper.py` (tempat re-scan) dan cell akhir

**Langkah:**
1. Tiap episode, simpan `dibuang` (jumlah baris ASR gagal yang dibuang) ke dict `DROPPED[episode] = n`.
2. Di ringkasan akhir (B4), cetak:
```python
total_dibuang = sum(DROPPED.values())
total_baris = sum(LINES.values())
dlog(f"[qa] baris dibuang total {total_dibuang} dari {total_baris + total_dibuang} ({100*total_dibuang/max(1,total_baris+total_dibuang):.1f}%)")
for ep, n in sorted(DROPPED.items(), key=lambda x: -x[1])[:5]:
    dlog(f"[qa]   {ep}: {n} baris dibuang, lihat {ep}_review_asr.json")
```
3. Kalau persentase di atas 3%, cetak `WARNING` dengan pesan "Periksa file review_asr.json".

**Selesai kalau:** akhir log memuat blok `[qa] baris dibuang total`.

### C9 Gerbang kepadatan subtitle

**File:** cell ringkasan akhir (atau file baru `notebook/src/qa_density.py` lalu disisipkan lewat generator)

**Langkah:**
```python
import statistics

def density_report(episodes):
    """episodes: list of (nama, jumlah_baris, durasi_detik)"""
    rows = [(n, b / (d / 60)) for n, b, d in episodes if d > 0]
    med = statistics.median(v for _, v in rows)
    dlog(f"[qa] median kepadatan {med:.1f} baris/menit")
    for n, v in rows:
        if v < 0.7 * med:
            dlog(f"[qa] PERINGATAN {n}: {v:.1f} baris/menit ({100*v/med:.0f}% median). "
                 f"Cek ROI/MIN_CONF, mungkin subtitle terlewat.")
```
Panggil setelah semua episode selesai, dengan data jumlah baris akhir dan durasi.

**Selesai kalau:** dijalankan pada data baseline (episode 01, 09, 10) menghasilkan 3 peringatan. Uji cepat:
```python
density_report([("a",48,123.6),("b",25,103.1),("c",60,166.6)])
```
harus memperingatkan hanya `b`.

### C10 Ekspor sampel konflik fusi untuk audit

**File:** `notebook/src/nb_new_whisper.py`

**Langkah:** setelah fusi, untuk segmen berstatus "konflik", tulis maksimal 20 per episode ke `per_episode/<nama>_review_fusi.json` dengan isi: `start`, `end`, `text_zh` (OCR), `asr_text` (Whisper), `skor_cocok`. Jangan ubah logika fusi.

**Selesai kalau:** file `_review_fusi.json` muncul dan berisi paling banyak 20 entri.

### C11 Catat baris non-Mandarin yang lolos

**File:** validator

**Langkah:** pada segmen yang `text_zh` tidak mengandung karakter CJK, tulis ke `per_episode/<nama>_review_nonzh.json` (teks, waktu). Jangan menolak segmen, hanya mencatat.

**Selesai kalau:** jumlah entri file ini cocok dengan angka "non-Mandarin" yang dicetak log.

---

## 7. Fase D: Preflight

### D1 Cell preflight

**File baru:** `notebook/src/nb_new_preflight.py` (disisipkan sebelum cell extract di generator)

**Langkah:**
```python
import os, shutil

def preflight(min_free_gb=10, need_one_provider=True):
    masalah, info = [], []

    # 1. ffmpeg
    for exe in ("ffmpeg", "ffprobe"):
        if not shutil.which(exe):
            masalah.append(f"{exe} tidak ditemukan")

    # 2. provider terjemahan
    provider = []
    if CF_API_TOKEN and CF_ACCOUNT_ID: provider.append("llama")
    if GEMINI_API_KEY: provider.append("gemini")
    if TIPROUTER_API_KEY: provider.append("step")
    if need_one_provider and not provider:
        masalah.append("Tidak ada key terjemahan (Cloudflare/Gemini/TipRouter)")
    info.append(f"provider aktif: {provider}")

    # 3. GPU
    try:
        import ctranslate2
        gpu = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        gpu = False
    info.append(f"GPU CUDA: {'ada' if gpu else 'TIDAK ADA (CPU, jauh lebih lambat)'}")

    # 4. disk
    free_gb = shutil.disk_usage(".").free / 1e9
    info.append(f"disk bebas: {free_gb:.1f} GB")
    if free_gb < min_free_gb:
        masalah.append(f"Disk bebas {free_gb:.1f} GB < {min_free_gb} GB")

    for line in info: dlog(f"[preflight] {line}")
    if masalah:
        for m in masalah: dlog(f"[preflight] MASALAH: {m}")
        raise RuntimeError("Preflight gagal: " + "; ".join(masalah))
    dlog("[preflight] OK")
```
Panggil `preflight()` di awal cell extract.

**Selesai kalau:** jalankan tanpa satu pun key: pipeline berhenti dalam hitungan detik dengan pesan "Tidak ada key terjemahan", sebelum extract dimulai.

### D2 Peringatan keras saat CPU

**Langkah:** di `preflight`, kalau `gpu` salah dan profil bukan `cpu`, hitung perkiraan waktu dan tanyakan konfirmasi (di notebook: cetak peringatan, di lokal: `input("Lanjut? [y/N]")`):
```python
est_menit = total_durasi_video_detik * 4.0 / 60   # dari log lokal: ~4x realtime end-to-end di CPU, estimasi
dlog(f"[preflight] PERINGATAN CPU: perkiraan {est_menit:.0f} menit untuk {total_durasi_video_detik/60:.1f} menit video")
```

**Selesai kalau:** dijalankan di mesin tanpa GPU menampilkan baris `PERINGATAN CPU`.

---

## 8. Fase E: Performa

Setiap task di fase ini harus diakhiri dengan mengukur ulang pada **batch 10 episode yang sama** dan mencatat hasilnya di `docs/PERFORMANCE.md` (tabel sebelum/sesudah). Perbaikan tanpa angka tidak dianggap selesai.

### E1 Opsi `KEEP_FRAMES` dan cek disk

**File:** `nb_new_config.py`, `nb_new_ocr.py`

**Langkah:**
1. Config: `KEEP_FRAMES = False`.
2. Di cell OCR, setelah `*_ocr.json` berhasil ditulis, kalau `not KEEP_FRAMES`: `shutil.rmtree(frame_dir, ignore_errors=True)`.
3. Sebelum tiap episode, kalau disk bebas < 3 GB, hentikan dengan pesan jelas.

**Selesai kalau:** setelah satu episode selesai, folder frame episode itu tidak ada lagi (cek dengan `ls`).

### E2 Perbaiki text gate di notebook

**File:** `nb_new_ocr.py`; rujukan: `local_pipeline.py`

**Langkah:**
1. Di `local_pipeline.py` cari fungsi gate (`grep -n "gate" local_pipeline.py`). Baca cara ia memutuskan frame berisi teks putih.
2. Di `nb_new_ocr.py` pastikan memakai logika yang sama persis: salin fungsi gate itu ke cell OCR notebook lewat perantara F1 nanti. Untuk sementara, salin utuh dan beri komentar `# SALIN dari local_pipeline.py, hapus di F2`.
3. Frame yang gagal gate tidak boleh masuk `engine(...)`.

**Selesai kalau:** pada episode 2 (124 frame), log B2 menunjukkan `berteks` sekitar separuh dari `frames`, dan waktu OCR turun dari 69,8 detik. Catat angkanya.

### E3 Dedupe frame identik (ROI sama)

**File:** `nb_new_ocr.py`

**Langkah:**
```python
import numpy as np

def roi_sama(a, b, ambang=2.0):
    """a, b: array ROI grayscale yang sudah diperkecil. True kalau hampir identik."""
    if a is None or b is None or a.shape != b.shape:
        return False
    return float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16)))) < ambang
```
Di loop frame:
1. Kecilkan ROI ke 64x16 grayscale untuk perbandingan.
2. Kalau `roi_sama(sekarang, sebelumnya)`, pakai ulang hasil OCR frame sebelumnya (jangan panggil engine).
3. Tambahkan `FRAME_DEDUPE_THRESHOLD = 2.0` di config dan cetak `dedupe=N` di log OCR.

**Selesai kalau:** log menampilkan `dedupe=` lebih dari 0, jumlah segmen akhir episode 2 tetap 45 atau selisih paling banyak 1 (kalau lebih, turunkan ambang ke 1.0).

### E4 Satukan extract ke OCR (streaming tanpa JPG)

**File:** `nb_new_extract.py`, `nb_new_ocr.py`; rujukan: `local_pipeline.py`

**Langkah:**
1. Di `local_pipeline.py`, cari fungsi yang membaca frame via `rawvideo` (`grep -n "rawvideo" local_pipeline.py`). **Pakai ulang logikanya, jangan menulis dari nol.**
2. Di cell OCR, ganti pembacaan JPG dari disk dengan pembacaan rawvideo dari pipe ffmpeg, frame demi frame, langsung dipotong ROI.
3. Cell extract: ubah jadi cell kecil yang hanya membaca info video (durasi, resolusi) dengan ffprobe. Cetak `[extract] N/M nama | durasi resolusi`.
4. Hapus ketergantungan cell OCR pada folder frame. Sesudah ini E1 (KEEP_FRAMES) tidak relevan lagi: tandai `KEEP_FRAMES` sebagai dihapus dan hapus kodenya.
5. Pastikan resume berjalan: kalau `*_ocr.json` ada dan config sama, episode dilewati sebelum ffmpeg dijalankan.

**Selesai kalau:** episode 1 (158 frame) tidak lagi menulis file JPG (`ls` folder scratch kosong), dan waktu extract+decode turun dari ~27,9 detik ke di bawah 5 detik. Catat angkanya.

### E5 Jalankan OCR dan Whisper paralel per episode

**File:** cell OCR dan Whisper, atau fungsi orkestrasi per episode; rujukan: `local_pipeline.py`

**Langkah:**
1. Di `local_pipeline.py`, temukan bagian yang menjalankan OCR dan Whisper bersamaan (`grep -n "Thread\|concurrent" local_pipeline.py`).
2. Di notebook, per episode jalankan keduanya dalam `ThreadPoolExecutor(max_workers=2)`:
```python
from concurrent.futures import ThreadPoolExecutor

with ThreadPoolExecutor(max_workers=2) as ex:
    f_ocr = ex.submit(jalankan_ocr, episode)
    f_asr = ex.submit(jalankan_whisper, episode)
    segs_ocr = f_ocr.result()
    segs_asr = f_asr.result()
fusi(segs_ocr, segs_asr)
```
3. Fusi tetap berjalan setelah keduanya selesai. Tahap fusi dipindah dari cell Whisper ke setelah kedua hasil siap.
4. Tambahkan config `PARALLEL_OCR_WHISPER = True` supaya bisa dimatikan kalau T4 kehabisan VRAM.
5. Log `OOM` atau `CUDA out of memory`: kalau terjadi, otomatis ulangi episode itu dalam mode berurutan dan catat WARNING.

**Selesai kalau:** pada batch uji, waktu OCR+Whisper (wall) mendekati yang terbesar dari dua tahap, bukan jumlahnya. Target pada 9 episode: sekitar 600-700 detik, bukan 1.268 detik. Hasil fusi episode 2 harus tetap menghasilkan 45 segmen OCR dan jumlah baris akhir yang sama dengan sebelumnya (48).

### E6 Batasi bitrate output, pilih codec aman

**File:** `nb_new_render.py`, `nb_new_config.py`

**Langkah:**
1. Config: `VIDEO_CODEC = "h264"` (pilihan: `h264`, `hevc`) dan `BITRATE_FACTOR = 1.5`.
2. Baca bitrate source dengan ffprobe:
```python
def source_bitrate(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=bit_rate", "-of", "csv=p=0", path])
    try: return int(out.strip())
    except ValueError: return 800_000   # cadangan kalau tidak terbaca
```
3. Pilih encoder: GPU + h264 → `h264_nvenc`, GPU + hevc → `hevc_nvenc`, CPU → `libx264`.
4. Tambahkan ke perintah ffmpeg: `-b:v {int(br*BITRATE_FACTOR)} -maxrate {int(br*BITRATE_FACTOR*1.5)} -bufsize {int(br*BITRATE_FACTOR*3)}`.
5. Batas bawah bitrate: 400 kbps supaya subtitle tetap tajam.

**Selesai kalau:** log B5 menunjukkan rasio output/source di bawah 2,0x, dan hasil bisa diputar di pemutar Android (manual: buka file di HP).

### E7 Batasi filter blur dinamis

**File:** `nb_new_render.py`

**Langkah:** di mode blur `dynamic`, kalau jumlah segmen > `BLUR_MAX_SEGMENTS` (config, default 120), otomatis pakai mode `static` (satu band tetap) dan catat WARNING. Default `BLUR_MODE` tetap `none`.

**Selesai kalau:** uji dengan data 300 segmen dan mode `dynamic`: log menyebut peralihan ke `static` dan render selesai tanpa error memori.

### E8 Pakai `HF_TOKEN` bila ada

**Langkah:** di cell setup, kalau secret `HF_TOKEN` ada, set `os.environ["HF_TOKEN"] = nilai` sebelum model Whisper dimuat. Kalau tidak ada, tidak ada perubahan.

**Selesai kalau:** dengan token terisi, peringatan "unauthenticated requests to the HF Hub" tidak muncul.

---

## 9. Fase F: Rapikan kode dan struktur

Fase ini mengubah struktur banyak file. Kerjakan hanya setelah Fase C dan E punya test dan angka. Setiap task harus dites dengan `python -m pytest tests -q` dan build notebook.

### F1 Tambahkan direktif `@include` di generator

**File:** `notebook/build_colab_nb.py`

**Langkah:**
1. Buat folder `notebook/src/shared/`.
2. Di generator, saat membaca file sumber sebuah cell, ganti tiap baris berpola `# @include nama_file.py` dengan isi file `notebook/src/shared/nama_file.py`:
```python
import re
from pathlib import Path

INCLUDE_RE = re.compile(r"^# @include (\S+)\s*$", re.MULTILINE)

def expand_includes(text, shared_dir):
    def repl(m):
        return (Path(shared_dir) / m.group(1)).read_text(encoding="utf-8")
    return INCLUDE_RE.sub(repl, text)
```
3. Panggil `expand_includes` pada setiap sumber cell sebelum dimasukkan ke notebook.

**Selesai kalau:** buat file uji berisi `# @include x.py` dan pastikan hasil build memuat isi `x.py`.

### F2 Hapus salinan duplikat (satu sumber di `shared/`)

**Langkah (satu fungsi per commit, dalam urutan ini):**
1. `natural_key` (5 salinan), `fmt_srt_time`, `write_srt`, `write_json_atomic` → `shared/srt_utils.py`.
2. `normalize_segments`, `validate_segments`, `assert_valid_segments`, `_wrap_text`, `_is_credit_line`, `has_mandarin` → `shared/validate.py` (ambil versi dari `nb_new_validate.py` yang sudah dites di C1/C2).
3. `is_name_card`, `drop_name_cards`, `_ROLE_WORDS`, `_is_name_card_det` → `shared/namecard.py`. Satukan dua fungsi nama kartu jadi `is_name_card(segment, mode="final" | "detect")`. Kalau ambangnya berbeda, jadikan parameter, jangan dipilih salah satu secara acak, dan catat perbedaannya di komentar.
4. Di tiap cell yang tadinya punya salinan, hapus fungsi lalu ganti dengan satu baris `# @include nama_file.py`.
5. Tiap salinan yang dihapus: cek dulu apakah isinya berbeda dengan versi utama (`diff`). Catat perbedaan di pesan commit.

**Selesai kalau:**
```bash
grep -rn "def natural_key\|def normalize_segments\|def is_name_card" notebook/src/
```
hanya menampilkan file di `notebook/src/shared/`, dan `python -m pytest tests -q` lulus.

### F3 Ganti pola `if "x" not in globals()` dengan `require()`

**Langkah:**
1. Tambahkan di `shared/require.py`:
```python
def require(name, hint):
    if name not in globals():
        raise RuntimeError(f"{name} belum ada. Jalankan cell '{hint}' dulu.")
```
2. `grep -rn "not in globals()" notebook/src/`. Untuk setiap hasil: kalau isinya mendefinisikan ulang fungsi, hapus (sudah ditangani F2) dan ganti dengan `require(...)`. Kalau isinya nilai default config, biarkan.
3. Ganti `STAGE_TIMES` dari task B4 menjadi dibuat sekali di cell config.

**Selesai kalau:** menjalankan cell translate tanpa cell validator menghasilkan error jelas dalam satu detik.

### F4 Ganti nama file `nb_new_*`

**Langkah:**
1. Rename dengan `git mv`:

```text
nb_new_md0.md        -> cell_00_intro.md
nb_new_config.py     -> cell_01_config.py
nb_new_preflight.py  -> cell_02_preflight.py
nb_new_extract.py    -> cell_03_extract.py
nb_new_ocr.py        -> cell_04_ocr.py
nb_new_whisper.py    -> cell_05_whisper.py
nb_new_translate.py  -> cell_06_translate.py
nb_new_render.py     -> cell_07_render.py
nb_new_merge_srt.py  -> cell_08_merge_srt.py
nb_new_merge_vid.py  -> cell_09_merge_vid.py
nb_new_gradio.py     -> cell_10_gradio.py
```
(Sesuaikan urutan dengan urutan cell nyata di `build_colab_nb.py`.)
2. Perbarui semua referensi: `grep -rn "nb_new_" . --include=*.py --include=*.md --include=*.yml`.
3. Jalankan build notebook dan test.

**Selesai kalau:** `grep -rn "nb_new_" .` kosong, build berhasil.

### F5 Tambahkan CI GitHub Actions

**File baru:** `.github/workflows/ci.yml`

```yaml
name: ci
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install pytest pyyaml numpy
      - run: python -m pytest tests -q
      - name: Build notebook harus sama dengan yang di-commit
        run: |
          python notebook/build_colab_nb.py
          git diff --exit-code -- notebook/*.ipynb
```

**Selesai kalau:** push ke GitHub, tab Actions hijau. Kalau gagal karena import berat (torch, rapidocr), pindahkan import itu ke dalam fungsi, jangan hapus test.

### F6 Commit notebook hasil build dan tambah badge

**Langkah:**
1. Di `.gitignore`, cari baris `*.ipynb`. Tambahkan setelahnya:
```text
!notebook/colab-suba-hardsub-v2.ipynb
!notebook/kaggle-suba-hardsub.ipynb
```
Sesuaikan nama dengan nama file hasil build yang benar.
2. Jalankan generator, lalu `git add notebook/*.ipynb`.
3. Di README paling atas tambahkan badge (ganti nama file bila perlu):
```text
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dayate/0c3r/blob/main/notebook/colab-suba-hardsub-v2.ipynb)
```

**Selesai kalau:** `git ls-files notebook | grep ipynb` menampilkan notebook, dan badge ada di README.

### F7 Satukan dua GUI (prioritas rendah)

**File:** `gradio_app.py` dan `notebook/src/nb_new_gradio.py` (atau `cell_10_gradio.py`)

**Langkah:**
1. Bandingkan keduanya: `diff gradio_app.py notebook/src/cell_10_gradio.py`.
2. Pindahkan state machine job (kelas atau fungsi yang melacak status job) ke `shared/job_state.py` dan pakai dengan `@include` di notebook, `import` biasa di `gradio_app.py`.
3. Biarkan perbedaan wajar (path Colab vs lokal) sebagai argumen, bukan salinan kode.

**Selesai kalau:** logika job hanya ada di satu file, kedua GUI masih bisa dibuka (`python gradio_app.py` menampilkan URL tanpa error).

### F8 Rapikan root dan docs

**Langkah:**
1. `git mv PRD.md docs/PRD.md`. Perbarui link di README.
2. Buat folder `docs/adr/`. Untuk tiap docstring panjang berisi riwayat keputusan (cari `grep -rn "keputusan" notebook/src/`), pindahkan paragraf ke file `docs/adr/NNN-judul.md` dengan isi: Konteks, Keputusan, Alasan, Tanggal. Sisakan di docstring maksimal 5 baris: tujuan, input, output.
3. Di `docs/README.md`, hapus link ke `REVIEW-2026-11-27.md` bila filenya tidak ada.
4. Hapus komentar benchmark di kode yang dibantah log nyata (misal klaim Llama 42 detik vs Gemini 5,8 detik). Ganti dengan satu baris: `# Ukuran nyata: lihat docs/PERFORMANCE.md`.

**Selesai kalau:** root hanya berisi README, LICENSE, CHANGELOG, profiles.yaml, requirements, entry point, dan folder.

### F9 Cache terjemahan bersama (opsional)

**Langkah:** pindahkan lokasi default cache ke satu file JSON yang dapat disalin antara Colab dan lokal (`translation_cache.json` di folder output). Tambahkan kunci cache berisi hash teks Mandarin + hash glosarium, supaya perubahan glosarium tidak memakai terjemahan lama.

**Selesai kalau:** jalankan episode yang sama dua kali; kali kedua log menunjukkan `cache terjemahan dimuat: N entri` dengan N lebih dari 0 dan tidak ada panggilan provider.

---

## 10. Fase G: Ukur ulang dan tutup

### G1 Batch uji ulang dan bandingkan baseline

**Dikerjakan manusia di Colab T4** (AI hanya membantu mengisi tabel).

**Langkah:**
1. Bersihkan hasil lama (OCR, Whisper, render) untuk 10 episode yang sama dengan baseline, atau gunakan folder output baru.
2. Jalankan batch.
3. Isi `docs/PERFORMANCE.md` dengan tabel:

```text
| Tahap | Baseline | Sesudah | Target |
| Extract | 274,5 dtk | ? | < 30 |
| OCR | 671,3 dtk | ? | ~250 |
| Whisper | ~597 dtk | ? | 597 |
| OCR+Whisper (wall) | 1268 dtk | ? | ~600-700 |
| Translate | 96,7 dtk | ? | ~97 |
| Render | 278,2 dtk | ? | ~280 |
| TOTAL | ~1918 dtk | ? | ~1000 |
| Ukuran output / source | 3,1x lokal | ? | < 2,0x |
| Baris dibuang | 28 + 2 | ? | catat saja |
| Episode < 70% median | 3-4 | ? | catat saja |
```
4. Kalau total sesudah tidak mendekati target, jangan klaim berhasil. Tulis apa adanya dan pilih task E yang paling mungkin penyebabnya.

**Selesai kalau:** `docs/PERFORMANCE.md` hanya berisi angka hasil ukur, tanpa label `[estimasi]`.

---

## 11. Task manual (tidak bisa dikerjakan AI)

| ID | Pekerjaan | Kapan | Waktu |
|---|---|---|---|
| M1 | Buka episode 01, 09, 10, 13. Bandingkan video dengan SRT. Tentukan penyebab subtitle kurang: ROI, `MIN_CONF`, atau gaya font. | Setelah C9 | 1 jam |
| M2 | Baca semua `*_review_asr.json`. Apakah isinya dialog sungguhan? Kalau ya, strategi re-scan Whisper-only perlu diubah. | Setelah C8 | 30 menit |
| M3 | Audit `*_review_fusi.json`: untuk 20 pasangan per episode, tandai benar/salah. Kalau akurasi di bawah 95%, ketatkan ambang pencocokan sebelum Fase E. | Setelah C10 | 1 jam |
| M4 | Isi deskripsi repo, topics, siapkan klip sampel 10 detik bebas hak cipta di `tests/fixtures/`, buat tag `v0.1.0`. Rotasi token Cloudflare setelah A1. | Setelah A1-A7 | 45 menit |
| M5 | Putar hasil render di HP Android dan WhatsApp untuk memastikan codec h264 aman. | Setelah E6 | 15 menit |

---

## 12. Urutan eksekusi dan ketergantungan

| Urutan | Task | Bergantung pada |
|---|---|---|
| 1 | T0.1, T0.2 | tidak ada |
| 2 | A1, A2, A3, A4, A6 | T0 |
| 3 | A5, A7 | A1 |
| 4 | B1, B2, B3, B5, B6 | T0 |
| 5 | B4 | B2, B5 |
| 6 | C1 | T0 |
| 7 | C2 | C1 |
| 8 | C3, C4, C5, C7, C8, C10, C11 | C2 |
| 9 | C9 | C8, B4 |
| 10 | M1, M2, M3 | C8, C9, C10 |
| 11 | D1, D2 | C5 |
| 12 | E2, E3 | B2, M3 |
| 13 | E4 | E2 |
| 14 | E5 | E4, C10 |
| 15 | E6, E7, E8, E1 (lewati E1 bila E4 selesai) | B5 |
| 16 | F1 | semua test hijau |
| 17 | F2, F3 | F1 |
| 18 | F4, F5, F6 | F2 |
| 19 | F7, F8, F9, C6 | F4 |
| 20 | G1, M4, M5 | semua |

Aturan praktis: **jangan mulai Fase E sebelum Fase B selesai**, dan **jangan mulai Fase F sebelum C1 dan C2 lulus test**.

## 13. Kalau ada yang salah

- **Test yang tadinya lulus sekarang gagal:** `git diff` untuk melihat perubahan, lalu `git checkout -- <file>` untuk mengembalikan file itu saja, dan ulangi task dengan langkah lebih kecil.
- **Notebook tidak bisa dibuild:** jalankan `python notebook/build_colab_nb.py` dan baca error pertama. Biasanya nama file `@include` salah ketik.
- **AI menulis fungsi baru padahal sudah ada:** tolak hasilnya. Minta jalankan `grep -rn "def nama_fungsi" .` dulu.
- **AI mengubah banyak file di luar task:** `git checkout -- .` lalu ulangi dengan template prompt dan tekankan aturan nomor 4.
- **Hasil performa lebih buruk:** kembalikan commit task tersebut dengan `git revert <hash>`, jangan menumpuk perbaikan di atasnya.

## Next steps

1. Jalankan T0.1 dan T0.2 hari ini, lalu A1 sampai A7 (sekitar 2 jam kerja termasuk review).
2. Besok kerjakan B1 sampai B6 dan C1 sampai C2. Setelah itu satu run Colab biasa sudah memberi log yang bersih dan ringkasan kualitas.
3. Gunakan log run itu untuk M1, M2, dan M3 sebelum menyentuh Fase E, karena hasil M3 menentukan apakah ambang pencocokan fusi perlu diperketat dulu.
4. Berikan task ke AI satu per satu memakai template di bagian 1. Jangan gabungkan lebih dari satu task per sesi.
5. Tutup dengan G1 dan tulis angka nyata ke `docs/PERFORMANCE.md`.