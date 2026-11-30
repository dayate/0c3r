# Papan Tiket Penyelesaian Suba (0c3r) — Sprint Penutup

**Branch:** `perbaikan-log-nyata` (HEAD `f622b2c`, belum di-merge ke `main`)
**Tujuan sprint:** CI hijau, sisa inkonsistensi bersih, render E6 terverifikasi, angka performa final, merge ke `main`, tag `v0.1.0`.
**Jumlah tiket:** 24 (18 untuk agent AI, 6 manual)
**Cara pakai:** salin satu tiket utuh ke agent memakai template di bagian 2. Satu tiket = satu sesi = satu commit.

## Ringkasan

Fase A sampai G dari rencana sebelumnya sudah ada di kode. Yang tersisa adalah pekerjaan "penutup" yang justru menentukan apakah semua itu bisa dipercaya:

1. **CI merah di semua run.** Durasi 38-47 detik dan exit code 2 menunjukkan pytest berhenti saat mengumpulkan test (import gagal), bukan test yang gagal. Selama ini merah, tidak ada jaring pengaman.
2. **Komentar dan dokumen yang berbohong tentang kodenya sendiri** (circuit breaker 429, CQ 28, nomor cell lama di README). Agent berikutnya akan "memperbaiki" kode berdasarkan komentar yang salah.
3. **Target performa belum tercapai** (OCR+Whisper 1.310 dtk vs target 600-700). Ada satu eksperimen murah yang belum dijalankan: `PARALLEL_OCR_WHISPER = False`.
4. **Render CQ 21 belum diverifikasi** di HP dan WhatsApp.
5. **`main` masih berisi kode lama.** Badge Colab di README mengarah ke notebook lama.

---

## 1. Papan tiket

Status: `TODO` belum mulai, `DOING` sedang dikerjakan, `BLOCKED` menunggu tiket lain, `DONE` selesai dan di-commit.

| ID | Judul | Prioritas | Pelaksana | Bergantung pada | Status |
|---|---|---|---|---|---|
| S1-01 | Reproduksi kegagalan CI secara lokal | P0 | Agent | - | TODO |
| S1-02 | Import berat di test jadi lazy / importorskip | P0 | Agent | S1-01 | TODO |
| S1-03 | Build notebook deterministik (LF, urutan key) | P0 | Agent | S1-01 | TODO |
| S1-04 | `requirements-ci.txt` + perbarui `ci.yml` | P0 | Agent | S1-02, S1-03 | TODO |
| S1-05 | Verifikasi CI hijau di GitHub | P0 | Manual | S1-04 | TODO |
| S2-01 | Perbaiki komentar usang di `cell_01_config.py` | P1 | Agent | S1-05 | TODO |
| S2-02 | Perbaiki docstring `_translate_via_api` | P1 | Agent | S1-05 | TODO |
| S2-03 | Hapus undangan "tempel key di sini" | P1 | Agent | S1-05 | TODO |
| S2-04 | Tandai domain `ciprouter` sebagai disengaja | P2 | Agent | S1-05 | TODO |
| S2-05 | `FRAME_DEDUPE_THRESHOLD` masuk fingerprint OCR | P1 | Agent | S1-05 | TODO |
| S2-06 | Pindahkan rencana ke `docs/`, perbarui link | P2 | Agent | S1-05 | TODO |
| S2-07 | README: nomor cell dan urutan sesuai generator | P1 | Agent | S1-05 | TODO |
| S2-08 | Unit test C5: Gemini dilewati sekali tanpa key | P1 | Agent | S1-05 | TODO |
| S3-01 | Skrip `tools/check_render.py` (ffprobe → tabel) | P1 | Agent | S1-05 | TODO |
| S3-02 | Render ulang 3 episode dengan CQ 21 di Colab | P1 | Manual | S3-01 | TODO |
| S3-03 | Uji putar Android + WhatsApp (M5) | P1 | Manual | S3-02 | TODO |
| S3-04 | Catat hasil S3 ke `docs/PERFORMANCE.md` | P1 | Agent | S3-03 | TODO |
| S4-01 | Pisahkan waktu `rescan` dari wall Whisper | P1 | Agent | S1-05 | TODO |
| S4-02 | Saring passthrough non-Mandarin pendek | P2 | Agent | S1-05 | TODO |
| S4-03 | Batch 10 episode `PARALLEL_OCR_WHISPER = False` | P1 | Manual | S4-01 | TODO |
| S4-04 | Tetapkan default paralel dari hasil S4-03 | P1 | Agent | S4-03 | TODO |
| S5-01 | PR `perbaikan-log-nyata` → `main` | P0 | Manual | S1-05, S2-*, S3-04, S4-04 | TODO |
| S5-02 | Rotasi token Cloudflare, deskripsi repo, topics (M4) | P1 | Manual | S5-01 | TODO |
| S5-03 | Tag `v0.1.0` + CHANGELOG | P1 | Agent | S5-02 | TODO |

### Todolist urutan kerja

- [ ] Hari 1: S1-01 → S1-02 → S1-03 → S1-04 → S1-05 (CI hijau dulu, tidak ada yang lain sebelum ini)
- [ ] Hari 2: S2-01 sampai S2-08 (delapan commit kecil, boleh berurutan dalam satu hari)
- [ ] Hari 2: S3-01 dan S4-01, S4-02 (agent), lalu S3-02 dan S4-03 dijalankan di Colab (manual, bisa satu run yang sama)
- [ ] Hari 3: S3-03 (HP), S3-04, S4-04
- [ ] Hari 3: S5-01 → S5-02 → S5-03

---

## 2. Cara memberi tiket ke agent

### Template prompt (salin, ganti bagian dalam kurung siku)

```prompt
Kamu asisten coding untuk repo dayate/0c3r, branch perbaikan-log-nyata. Kerjakan HANYA tiket [ID] di bawah.

Aturan:
1. Buka hanya file yang disebut di tiket. Cari kode dengan grep, jangan baca seluruh repo.
2. Kalau file/fungsi tidak ditemukan, berhenti dan tulis "Tidak ketemu: <nama>. Menunggu arahan."
3. Jangan mengubah apa pun di luar tiket: tidak ada rename, format ulang, atau perapian tambahan.
4. Jangan menulis API key, token, atau account ID ke file mana pun.
5. Komentar kode dan pesan log dalam bahasa Indonesia.
6. Setelah selesai, jalankan SEMUA perintah di bagian "Selesai kalau" dan tempel outputnya apa adanya.
7. Kalau cek gagal dua kali, berhenti dan laporkan error lengkap.
8. Commit dengan pesan persis seperti di bagian "Commit".

Tiket:
[TEMPEL SELURUH TIKET DI SINI]

Balas dengan: (1) daftar file yang diubah, (2) diff, (3) output perintah cek, (4) pesan commit.
```

### Definition of Done untuk setiap tiket

Tiket dianggap selesai hanya kalau keempatnya terpenuhi:
1. Semua perintah di "Selesai kalau" lulus, outputnya ditempel.
2. `python -m pytest tests -q` tidak lebih buruk dari sebelum tiket.
3. `python notebook/build_colab_nb.py && python notebook/build_colab_nb.py --profile kaggle` berhasil (kecuali tiket yang hanya menyentuh `docs/`).
4. Satu commit dengan pesan sesuai tiket.

---

## 3. Epic S1: CI hijau

### S1-01 Reproduksi kegagalan CI secara lokal

**Konteks:** tiga run CI gagal dalam 38-47 detik dengan `Process completed with exit code 2`. Pytest mengembalikan exit code 2 saat terjadi error pengumpulan test (misalnya `ImportError` saat mengimpor `rapidocr`, `onnxruntime`, `faster_whisper`, atau `torch` di level modul). Daftar `pip install` di `ci.yml` hanya memasang `pytest pyyaml numpy pillow tqdm gradio`, jadi library berat itu memang tidak ada di CI.

**File:** `.github/workflows/ci.yml`, `tests/test_notebook_cells.py`, `tests/test_render.py`, `tests/unit/test_plan_features.py`, `tests/unit/test_normalize.py`

**Langkah:**
1. Buat venv bersih dan pasang persis seperti CI:
```bash
python -m venv .venv-ci
.venv-ci/bin/pip install pytest pyyaml numpy pillow tqdm gradio
.venv-ci/bin/python -m pytest tests -q 2>&1 | tee docs/ci-debug.txt
echo "exit=$?" >> docs/ci-debug.txt
```
(Windows: `.venv-ci\Scripts\python.exe`.)
2. Baca 30 baris pertama output. Catat setiap file test yang memunculkan `ERROR collecting` dan nama modul yang gagal diimpor.
3. Kalau pytest lulus, jalankan dua perintah build lalu `git status --porcelain notebook/` dan catat apakah `.ipynb` berubah. Kalau berubah, penyebabnya adalah tiket S1-03.
4. Tulis temuan ke `docs/ci-debug.txt` dalam format:
```text
PENYEBAB: collection-error | build-diff | test-gagal
FILE: ...
MODUL: ...
```

**Selesai kalau:** `docs/ci-debug.txt` ada dan berisi baris `PENYEBAB:`. **Jangan memperbaiki apa pun di tiket ini.**

**Commit:** `chore(S1-01): catat penyebab CI gagal`

### S1-02 Import berat di test jadi lazy / importorskip

**Bergantung pada:** S1-01 menunjukkan `PENYEBAB: collection-error`.

**File:** hanya file test yang disebut di `docs/ci-debug.txt`, plus `notebook/src/shared/*.py` kalau import berat ada di sana.

**Langkah:**
1. Di setiap file test yang gagal dikumpulkan, cari import level modul dari `rapidocr`, `onnxruntime`, `faster_whisper`, `ctranslate2`, `torch`, `cv2`.
2. Untuk test yang **memang butuh** library itu, ganti import dengan:
```python
import pytest
rapidocr = pytest.importorskip("rapidocr")
```
di dalam fungsi test atau di awal modul (importorskip di level modul membuat seluruh file di-skip, itu dapat diterima untuk smoke test GPU).
3. Untuk test yang **tidak butuh** library itu tapi ikut gagal karena mengimpor cell utuh (`exec` isi `cell_04_ocr.py` misalnya), pindahkan `exec` ke dalam fungsi test dan bungkus dengan `pytest.importorskip`.
4. Pastikan test murni (normalize, qa_density, srt_utils, namecard, require, cooldown 429) **tetap dijalankan**, bukan di-skip. Hitung: `pytest -q -rs` harus menunjukkan jumlah `passed` lebih dari 0 dan daftar `SKIPPED` hanya berisi test yang menyentuh OCR/Whisper/render ffmpeg GPU.

**Selesai kalau:**
```bash
.venv-ci/bin/python -m pytest tests -q -rs
echo "exit=$?"
```
exit = 0, dan baris ringkasan memuat `passed`.

**Commit:** `fix(S1-02): import berat di test jadi lazy supaya CI bisa mengumpulkan test`

### S1-03 Build notebook deterministik

**Konteks:** langkah CI `git diff --exit-code -- notebook/*.ipynb` gagal kalau notebook yang di-commit dibuat di Windows (CRLF) atau dengan `profiles.yaml` yang berbeda. Notebook sekarang berukuran ~200 KB, jadi selisih satu byte pun membuat CI merah.

**File:** `.gitattributes` (baru), `notebook/build_colab_nb.py`, `notebook/*.ipynb`

**Langkah:**
1. Buat `.gitattributes` di root:
```text
*.ipynb text eol=lf
*.py text eol=lf
*.yaml text eol=lf
*.md text eol=lf
```
2. Di `build_colab_nb.py`, pada `json.dump(...)`, tambahkan `sort_keys=False` secara eksplisit (sudah default, ditulis agar tidak berubah) dan pastikan file dibuka dengan `newline="\n"`:
```python
with open(out, "w", encoding="utf-8", newline="\n") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
    f.write("\n")
```
3. Tambahkan opsi `--check` ke generator: build ke file sementara, bandingkan byte dengan file yang ada, keluar dengan kode 1 dan pesan `notebook tidak sinkron: jalankan python notebook/build_colab_nb.py` kalau beda. Ini pengganti `git diff` yang lebih jelas pesannya.
4. Jalankan `git add --renormalize .` lalu build ulang kedua notebook dan commit hasilnya.

**Selesai kalau:**
```bash
python notebook/build_colab_nb.py && python notebook/build_colab_nb.py --profile kaggle
git status --porcelain notebook/
python notebook/build_colab_nb.py --check && python notebook/build_colab_nb.py --profile kaggle --check
```
Perintah kedua tidak menampilkan apa pun; perintah ketiga exit 0. Ulangi `--check` sekali lagi: harus tetap 0 (idempoten).

**Commit:** `fix(S1-03): build notebook deterministik (LF, --check)`

### S1-04 `requirements-ci.txt` dan perbarui `ci.yml`

**File:** `requirements-ci.txt` (baru), `.github/workflows/ci.yml`

**Langkah:**
1. Buat `requirements-ci.txt`:
```text
pytest==8.*
pyyaml
numpy
pillow
tqdm
gradio
```
2. Tulis ulang `ci.yml`:
```yaml
name: ci
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v5
      - uses: actions/setup-python@v6
        with:
          python-version: "3.11"
          cache: pip
      - run: sudo apt-get update && sudo apt-get install -y ffmpeg
      - run: pip install -r requirements-ci.txt
      - run: python -m pytest tests -q -rs
      - name: Notebook hasil build harus sama dengan yang di-commit
        run: |
          python notebook/build_colab_nb.py --check
          python notebook/build_colab_nb.py --profile kaggle --check
```
(Versi `checkout@v5` dan `setup-python@v6` menghilangkan peringatan Node 20 yang muncul di run sebelumnya. Kalau versi itu tidak tersedia saat dijalankan, kembalikan ke v4/v5 dan catat.)

**Selesai kalau:** `python -c "import yaml;yaml.safe_load(open('.github/workflows/ci.yml'))"` tidak error, dan tes lokal S1-02 masih exit 0 dengan `pip install -r requirements-ci.txt`.

**Commit:** `ci(S1-04): requirements-ci.txt, build --check, actions terbaru`

### S1-05 Verifikasi CI hijau (manual)

1. Push branch. Buka tab Actions, tunggu run selesai.
2. Kalau merah: buka log langkah yang gagal, salin 30 baris terakhir ke `docs/ci-debug.txt`, dan berikan ke agent sebagai tiket S1-01 ulang.
3. Kalau hijau: hapus `docs/ci-debug.txt`, commit `chore(S1-05): CI hijau, hapus catatan debug`.
4. Di Settings → Branches, buat rule untuk `main`: wajib CI lulus sebelum merge (opsional tapi disarankan).

**Selesai kalau:** badge run terakhir hijau. **Tidak ada tiket S2 sampai S5 yang boleh dimulai sebelum ini.**

---

## 4. Epic S2: Kode dan dokumen jujur tentang dirinya sendiri

### S2-01 Komentar usang di `cell_01_config.py`

**File:** `notebook/src/cell_01_config.py`

**Langkah:** ganti tiga komentar berikut, tanpa mengubah nilai variabel:
1. Blok komentar di atas `CF_API_URL` yang berbunyi `429 = provider down untuk sisa sesi` → `429 = jeda 60 dtk, tiga kali berturut = sisa sesi (mark_429 di cell translate)`.
2. Komentar di `OUTPUT_720P` yang menyebut `Colab HEVC CQ 28, lokal H.264 CRF 26` → `codec dan kualitas lihat VIDEO_CODEC, NVENC_CQ, CRF di bawah (keputusan f622b2c: CQ 21 h264 / CRF 23)`.
3. Komentar di `OCR_ENGINE` yang menyebut `8,4x lebih cepat dari CPU, 0,62 vs 5,25 dtk/frame` → `angka nyata: lihat docs/PERFORMANCE.md`.

**Selesai kalau:**
```bash
grep -nE "sisa sesi|CQ 28|CRF 26|8,4x" notebook/src/cell_01_config.py
```
hanya menampilkan baris komentar baru nomor 1 (yang menyebut "tiga kali berturut = sisa sesi"), tidak ada yang lain.

**Commit:** `docs(S2-01): komentar config sesuai kode (429, CQ, OCR)`

### S2-02 Docstring `_translate_via_api`

**File:** `notebook/src/cell_06_translate.py`

**Langkah:** di docstring `_translate_via_api`, ganti kalimat `429 menandai down_key down untuk sisa sesi (circuit breaker, jangan diulang di chunk berikut)` dengan `429 memanggil mark_429(down_key): jeda 60 dtk, tiga kali berturut = sisa sesi`.

**Selesai kalau:** `grep -n "circuit breaker" notebook/src/cell_06_translate.py` kosong.

**Commit:** `docs(S2-02): docstring translate sesuai cooldown 429`

### S2-03 Hapus undangan "tempel key di sini"

**File:** `notebook/src/cell_01_config.py`

**Langkah:**
1. Ganti baris `TIPROUTER_API_KEY = ""   # <-- tempel di sini kalau tidak pakai Colab secret` menjadi `TIPROUTER_API_KEY = ""   # JANGAN tulis key di sini; pakai Colab Secrets atau env var`.
2. Ganti komentar `# API key: pakai Colab Secret "TIPROUTER_API_KEY" / env var, atau tempel di sini` menjadi `# API key hanya dari Colab Secret / env var (lihat _get_secret).`

**Selesai kalau:** `grep -ni "tempel" notebook/src/cell_01_config.py` kosong.

**Commit:** `fix(S2-03): hapus ajakan menulis key di notebook`

### S2-04 Tandai domain `ciprouter` sebagai disengaja

**File:** `notebook/src/cell_01_config.py`

**Langkah:** tepat di atas `TIPROUTER_URL = "https://api.ciprouter.com/..."` tambahkan komentar: `# Domain API resmi memang "ciprouter" walau nama produk TipRouter. Jangan "dikoreksi".` Kalau ternyata domain itu salah ketik (cek dengan `curl -sI https://api.ciprouter.com` dan bandingkan dengan dokumentasi provider), laporkan dan jangan ubah.

**Selesai kalau:** komentar ada, dan `grep -rniE "ciprouter" . --include=*.py --include=*.md` hanya menampilkan baris URL dan komentar ini.

**Commit:** `docs(S2-04): tandai domain ciprouter sebagai disengaja`

### S2-05 `FRAME_DEDUPE_THRESHOLD` masuk fingerprint OCR

**Konteks:** dedupe mengubah hasil OCR (frame yang dianggap sama memakai hasil frame sebelumnya), tapi `fingerprint()` di `cell_04_ocr.py` belum memuat ambangnya. Mengubah ambang tidak memicu OCR ulang.

**File:** `notebook/src/cell_04_ocr.py`, `local_pipeline.py` (kalau punya `fingerprint()` sendiri, samakan)

**Langkah:** di `fingerprint()`, tambahkan dua kunci:
```python
"dedupe": float(globals().get("FRAME_DEDUPE_THRESHOLD", 2.0)),
"batch": BATCH_SIZE,
```
`PARALLEL_OCR_WHISPER` **tidak** dimasukkan karena tidak mengubah hasil, hanya urutan eksekusi.

**Selesai kalau:** `grep -n '"dedupe"' notebook/src/cell_04_ocr.py` menampilkan baris di dalam `fingerprint()`. Catatan untuk manusia: run berikutnya akan mengulang OCR semua episode karena fingerprint berubah; itu disengaja, satu kali.

**Commit:** `fix(S2-05): ambang dedupe masuk fingerprint OCR`

### S2-06 Pindahkan rencana ke `docs/`

**Langkah:**
1. `git mv Rencana-Implementasi-Perbaikan-Suba-0c3r.md docs/PLAN-2026-11-30.md`
2. Simpan dokumen papan tiket ini sebagai `docs/PLAN-SPRINT-PENUTUP.md`.
3. Di `docs/README.md`, tambahkan dua link ke file di atas.

**Selesai kalau:** `ls *.md` di root hanya menampilkan `README.md` dan `CHANGELOG.md`.

**Commit:** `docs(S2-06): pindahkan rencana ke docs/`

### S2-07 README: nomor cell sesuai generator

**Konteks:** README bagian "Colab" masih menulis `cell 4 (OCR) → 4b (Whisper) → 5 (Translate) → 6 (Blur + Burn)`. Generator sekarang memberi nomor 3c Preflight, 4 Extract, 5 OCR, 5b Whisper, 6 Translate, 7 Render, 8 Merge SRT, 9 Merge Video, 10 GUI.

**File:** `README.md`

**Langkah:** ganti kalimat urutan cell dengan: `jalankan cell 3c (Preflight) → 4 (Extract info) → 5 (OCR) → 5b (Whisper timing + fusi) → 6 (Translate) → 7 (Render) → 8 (Merge SRT). Cell 9 dan 10 opsional.` Sesuaikan juga baris mana pun di README yang menyebut `nb_new_`.

**Selesai kalau:** `grep -nE "cell 4 \(OCR\)|nb_new_" README.md` kosong.

**Commit:** `docs(S2-07): README nomor cell sesuai notebook`

### S2-08 Unit test C5: Gemini dilewati sekali tanpa key

**Konteks:** kode `translate_segments` sudah membuat daftar `aktif` di awal rantai, tapi belum ada test yang membuktikan tanpa `GEMINI_API_KEY` ketiga varian Gemini tidak dipanggil dan peringatan hanya satu baris.

**File:** `tests/unit/test_plan_features.py` (tambah fungsi test, jangan buat file baru)

**Langkah:** cari cara test lain di file itu memuat cell translate (biasanya `exec` dengan namespace tiruan). Tambahkan:
```python
def test_gemini_dilewati_sekali_tanpa_key(monkeypatch):
    ns = _load_translate_cell()          # pakai helper yang sudah ada di file ini
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    ns["_get_secret"] = lambda name, fallback="": "" if name == "GEMINI_API_KEY" else "x"
    log = []
    ns["dlog"] = log.append
    panggil = []
    ns["_translate_via_api"] = lambda url, key, model, lines, *a, **k: panggil.append(model) or [f"id {i}" for i in range(len(lines))]
    segs = [{"text_zh": "你好", "text_id": ""}]
    ns["translate_segments"](segs)
    assert sum("Gemini" in l and "dilewati" in l for l in log) == 1
    assert not any("gemini" in m for m in panggil)
```
Sesuaikan nama helper dan field dengan yang benar-benar ada.

**Selesai kalau:** `python -m pytest tests/unit/test_plan_features.py -q -k gemini_dilewati` lulus.

**Commit:** `test(S2-08): Gemini dilewati sekali saat key tidak ada`

---

## 5. Epic S3: Verifikasi render E6

### S3-01 Skrip `tools/check_render.py`

**File baru:** `tools/check_render.py`

**Langkah:** tulis skrip yang menerima dua folder (source, output) dan mencetak tabel markdown per episode:
```python
"""Bandingkan video source vs hasil render: codec, bitrate, ukuran, durasi.
Pakai: python tools/check_render.py <folder_source> <folder_output>"""
import json, os, subprocess, sys

def probe(p):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,bit_rate:format=duration,size,bit_rate",
        "-of", "json", p])
    j = json.loads(out); s = (j.get("streams") or [{}])[0]; f = j.get("format", {})
    return {"codec": s.get("codec_name"), "res": f'{s.get("width")}x{s.get("height")}',
            "kbps": int(f.get("bit_rate", 0)) // 1000, "mb": int(f.get("size", 0)) / 1e6,
            "dur": float(f.get("duration", 0))}

def main(src_dir, out_dir):
    print("| Episode | Codec src→out | Res | kbps src→out | MB src→out | Rasio |")
    print("|---|---|---|---|---|---|")
    for name in sorted(os.listdir(out_dir)):
        if not name.endswith(".mp4"): continue
        sp = os.path.join(src_dir, name); op = os.path.join(out_dir, name)
        if not os.path.exists(sp):
            # nama output bisa punya akhiran; cari file source dengan awalan sama
            cands = [f for f in os.listdir(src_dir) if name.startswith(os.path.splitext(f)[0])]
            if not cands: continue
            sp = os.path.join(src_dir, cands[0])
        a, b = probe(sp), probe(op)
        rasio = b["mb"] / a["mb"] if a["mb"] else 0
        print(f"| {name} | {a['codec']}→{b['codec']} | {b['res']} | {a['kbps']}→{b['kbps']} | "
              f"{a['mb']:.1f}→{b['mb']:.1f} | {rasio:.2f}x |")
        if abs(a["dur"] - b["dur"]) > 0.5:
            print(f"| | PERINGATAN durasi beda {a['dur']:.1f} vs {b['dur']:.1f} | | | | |")

if __name__ == "__main__":
    main(sys.argv[1](https://raw.githubusercontent.com/dayate/0c3r/perbaikan-log-nyata/notebook/src/cell_01_config.py), sys.argv[2](https://raw.githubusercontent.com/dayate/0c3r/perbaikan-log-nyata/.github/workflows/ci.yml))
```
Sesuaikan pencocokan nama file dengan pola output Suba yang sebenarnya (cek `cell_07_render.py` untuk akhiran nama file).

**Selesai kalau:** dijalankan pada folder `tests/fixtures` (atau dua file mp4 apa pun) menghasilkan tabel tanpa error.

**Commit:** `feat(S3-01): tools/check_render.py bandingkan source vs output`

### S3-02 Render ulang 3 episode CQ 21 (manual, Colab)

1. Hapus hasil render lama untuk episode 02, 03, 07 (episode dengan baris terbanyak) di `episodes_hardsub_id`.
2. Jalankan cell 7 saja di `f622b2c` atau lebih baru.
3. Jalankan `python tools/check_render.py <source> <episodes_hardsub_id>` di Colab, salin tabelnya.

**Selesai kalau:** tabel menunjukkan codec `h264` dan rasio ukuran tercatat. Target rasio < 2,0x; kalau di atas itu, catat apa adanya (CQ 21 memang mengutamakan kualitas; keputusan menurunkan ke CQ 23 diambil setelah S3-03).

### S3-03 Uji putar Android + WhatsApp (M5, manual)

1. Kirim satu file hasil S3-02 ke HP Android lewat Drive, buka dengan pemutar bawaan.
2. Kirim file yang sama lewat WhatsApp ke diri sendiri, buka hasil kompresinya.
3. Bandingkan secara visual dengan source pada 3 adegan: gelap, gerak cepat, teks subtitle.
4. Catat: diputar/tidak, subtitle terbaca/tidak, artefak terlihat/tidak.

**Selesai kalau:** ada catatan 4 baris untuk Android dan 4 baris untuk WhatsApp.

### S3-04 Catat hasil S3 ke `PERFORMANCE.md`

**File:** `docs/PERFORMANCE.md`

**Langkah:** tambahkan bagian `## Verifikasi render CQ 21 (tanggal)` berisi tabel dari S3-02 dan catatan S3-03 apa adanya. Kalau rasio > 2,0x dan visual tidak berbeda dari source, tambahkan satu kalimat rekomendasi: `coba NVENC_CQ = 23 di batch berikut`. Jangan ubah config di tiket ini.

**Selesai kalau:** bagian baru ada, tidak ada kata `estimasi` di dalamnya.

**Commit:** `docs(S3-04): hasil verifikasi render CQ 21`

---

## 6. Epic S4: Performa OCR + Whisper

### S4-01 Pisahkan waktu `rescan` dari wall Whisper

**Konteks:** analisis Anda menemukan `rescan_misses` (78 kali ffmpeg -ss + OCR upscale 4) dihitung di dalam waktu Whisper, sehingga tidak bisa dibedakan mana yang lambat: model Whisper atau re-scan.

**File:** `notebook/src/cell_05_whisper.py`, `notebook/src/cell_01_config.py`

**Langkah:**
1. Di `STAGE_TIMES` (config), tambahkan kunci `"rescan": 0.0` dan `"fusi": 0.0`.
2. Di cell Whisper, bungkus pemanggilan `rescan_misses(...)` dengan `t = time.time()` sebelum dan `STAGE_TIMES["rescan"] += time.time() - t` sesudah. Kurangi angka yang sama dari `STAGE_TIMES["whisper"]` supaya tidak dihitung dua kali. Lakukan hal yang sama untuk fusi.
3. Di log per episode, tambahkan `rescan=N kali {dt:.1f}s`.

**Selesai kalau:** ringkasan akhir (`=== ringkasan tahap ===`) memuat 7 baris: extract, ocr, whisper, rescan, fusi, translate, render. Test `test_plan_features.py` yang memeriksa ringkasan (kalau ada) disesuaikan jumlah barisnya.

**Commit:** `feat(S4-01): waktu rescan dan fusi dipisah dari whisper`

### S4-02 Saring passthrough non-Mandarin pendek

**Konteks:** 18 baris noise seperti `C`, `ami`, `0000`, `GLLI` diteruskan apa adanya ke SRT dan dibakar ke video.

**File:** `notebook/src/cell_06_translate.py`, `notebook/src/cell_01_config.py`

**Langkah:**
1. Config: `PASSTHROUGH_MIN_LEN = 5  # baris non-Mandarin lebih pendek dari ini dibuang sebagai noise OCR`.
2. Di `translate_segments`, pada cabang `elif not has_mandarin(zh):`, tambahkan sebelum menyimpan:
```python
inti = re.sub(r"[^0-9A-Za-z]", "", zh)
if len(inti) < PASSTHROUGH_MIN_LEN:
    s["text_id"] = ""
    n_noise += 1
    continue
```
dan cetak `dlog(f"  [tr] {n_noise} baris noise non-Mandarin pendek dibuang")`.
3. Segmen dengan `text_id` kosong harus dibuang oleh `normalize_segments` (cek bahwa validator memang membuang segmen kosong; kalau tidak, buang di sini dengan menandai `s["drop"] = True` dan saring sebelum return).
4. Baris yang dibuang tetap dicatat ke `_review_nonzh.json` (C11) dengan alasan `noise_pendek`.

**Selesai kalau:** unit test baru di `test_plan_features.py`: input `["C", "0000", "GLLI", "Hello world"]` → tiga pertama kosong, yang terakhir diteruskan. Lulus.

**Commit:** `feat(S4-02): buang passthrough non-Mandarin pendek sebagai noise`

### S4-03 Batch 10 episode `PARALLEL_OCR_WHISPER = False` (manual, Colab)

**Konteks:** dengan paralel aktif, OCR naik dari 671 ke 885 dtk meski 42% frame dilewati. Hipotesis: kontensi 2 vCPU. Ini eksperimen termurah untuk membuktikannya.

1. Gunakan 10 episode yang sama dengan baseline. Hapus `*_ocr.json`, `*_whisper.json` (atau pakai folder output baru) supaya OCR dan Whisper benar-benar dijalankan ulang. Fingerprint S2-05 sudah memaksa OCR ulang.
2. Set `PARALLEL_OCR_WHISPER = False` di cell config. Jangan ubah parameter lain.
3. Run cell 3c sampai 6. Simpan log sebagai `log-colab-seq.txt`.
4. Isi tabel:

```text
| Tahap | Baseline | Paralel (run 30 Nov) | Berurutan (run ini) |
| OCR | 671 | 885 | ? |
| Whisper (tanpa rescan) | ~597 | ? | ? |
| Rescan | - | ? | ? |
| OCR+Whisper wall | 1268 | 1310 | ? |
| Total | 1918 | 1772 | ? |
```

**Selesai kalau:** tabel terisi angka dari log. Serahkan log dan tabel ke tiket S4-04.

### S4-04 Tetapkan default paralel dari hasil S4-03

**File:** `notebook/src/cell_01_config.py`, `profiles.yaml`, `docs/PERFORMANCE.md`

**Langkah:**
1. Kalau wall berurutan lebih kecil dari 1.310 dtk: set `PARALLEL_OCR_WHISPER = False` sebagai default profil colab/kaggle, dan tulis komentar `# Colab 2 vCPU: paralel lebih lambat (lihat PERFORMANCE.md). Lokal multi-core: True.` Profil `pc`/`vm` tetap `True`.
2. Kalau sebaliknya: biarkan `True`, tulis komentar dengan angka yang sama.
3. Tempel tabel S4-03 ke `docs/PERFORMANCE.md` di bagian baru `## Paralel vs berurutan (tanggal)`.
4. Kalau total masih jauh dari 1.000 dtk, tulis satu paragraf jujur yang menyebut tahap mana yang paling besar dan satu kandidat tiket berikutnya (misalnya ganti resize LANCZOS 3x dengan BILINEAR di gate, atau pindah rescan ke setelah semua episode).

**Selesai kalau:** `grep -n "PARALLEL_OCR_WHISPER" notebook/src/cell_01_config.py profiles.yaml` menampilkan nilai dan komentar beralasan, dan PERFORMANCE.md memuat tabel baru.

**Commit:** `perf(S4-04): default PARALLEL_OCR_WHISPER dari ukuran nyata`

---

## 7. Epic S5: Merge dan rilis

### S5-01 PR ke `main` (manual)

1. Pastikan S1-05 hijau, semua tiket S2 DONE, S3-04 dan S4-04 DONE.
2. Buat PR `perbaikan-log-nyata` → `main` dengan judul `Perbaikan berbasis log nyata: fase A-G + sprint penutup`. Isi deskripsi: link ke `docs/PLAN-2026-11-30.md`, `docs/PLAN-SPRINT-PENUTUP.md`, dan `docs/PERFORMANCE.md`.
3. Merge dengan **merge commit** (bukan squash), supaya riwayat per tiket tetap ada untuk `git revert`.

**Selesai kalau:** `main` memuat `notebook/colab-suba-hardsub-v2.ipynb` dan badge Colab di README membuka notebook versi baru.

### S5-02 Rotasi token dan kebersihan repo (M4, manual)

1. Dashboard Cloudflare: buat token Workers AI baru, hapus yang lama. Perbarui Colab Secrets `CF_API_TOKEN`.
2. Account ID lama masih ada di riwayat git. Pilihan: biarkan (account ID bukan secret, token-nya yang penting dan sudah dirotasi), atau tulis ulang riwayat dengan `git filter-repo`. Rekomendasi: biarkan, catat di `SECURITY.md` satu paragraf bahwa token sudah dirotasi tanggal sekian.
3. GitHub → About: deskripsi `Hardsub drama pendek Mandarin → subtitle Indonesia (OCR + Whisper timing + LLM), Colab-first`, topics: `ocr`, `whisper`, `subtitles`, `colab`, `indonesian`, `chinese`, `ffmpeg`.
4. Taruh klip sampel 10 detik bebas hak cipta (buat sendiri: teks Mandarin putih di latar gelap dengan ffmpeg `drawtext`) di `tests/fixtures/sample_zh.mp4`, supaya smoke test render punya input.

**Selesai kalau:** token lama ditolak (`curl` dengan token lama → 401), About terisi, fixture ada.

### S5-03 Tag `v0.1.0` dan CHANGELOG

**File:** `CHANGELOG.md`

**Langkah:**
1. Tambahkan bagian `## v0.1.0 (tanggal)` di atas, berisi ringkasan per fase (A sampai G) maksimal 15 baris, dan angka sebelum/sesudah dari `PERFORMANCE.md` (total detik, baris dibuang, rasio ukuran).
2. Jangan menyalin seluruh CHANGELOG lama; bagian lama biarkan.
3. Commit, lalu `git tag -a v0.1.0 -m "Rilis publik pertama" && git push origin v0.1.0`.

**Selesai kalau:** `git tag` menampilkan `v0.1.0` dan halaman Releases di GitHub menampilkannya.

**Commit:** `release(S5-03): v0.1.0`

---

## 8. Setelah sprint ini

Fitur konteks drama (sinopsis + tokoh untuk terjemahan yang tidak kaku) **sengaja tidak masuk sprint ini.** Fondasinya sudah ada: `GLOSSARY_FILE`, `glossary_hash` di fingerprint, `_build_translate_system()` yang membangun prompt dari glosarium, dan `_cache_key` yang memuat hash glosarium. Begitu `v0.1.0` keluar, fitur itu menjadi epic berikutnya (S6) dengan tiket pertama: perluas skema `glossary/*.yaml` dengan `synopsis`, `characters[].description`, `relationships`, `translation_style`, lalu `_build_translate_system()` membacanya. Semua yang dibutuhkan ada di kajian "Konteks Drama" sebelumnya.

## 9. Kalau ada yang salah

| Gejala | Tindakan |
|---|---|
| CI masih merah setelah S1-04 | Jangan tambah tiket baru. Salin log langkah yang gagal, ulangi S1-01 dengan log itu |
| Agent mengubah file di luar tiket | `git checkout -- .`, ulangi dengan template dan tekankan aturan 3 |
| Agent membuat fungsi yang sudah ada | Tolak. Minta `grep -rn "def nama" .` dulu |
| OCR ulang semua episode setelah S2-05 | Normal, satu kali. Jangan revert |
| Hasil S4-03 lebih lambat dari paralel | Bagus, itu jawaban. S4-04 menetapkan `True` dengan angka |
| Build `--check` gagal padahal tidak ada yang diubah | Cek `git config core.autocrlf`; set `false` di repo ini, `git add --renormalize .` |

## Next steps

1. Berikan S1-01 ke agent sekarang. Tiket ini hanya mendiagnosis, tidak mengubah kode, jadi aman dijalankan tanpa review mendalam.
2. Dari hasil S1-01, kerjakan S1-02 atau S1-03 (atau keduanya) lalu S1-04, dan push. Tunggu hijau.
3. Jalankan S2-01 sampai S2-08 berurutan dalam satu hari; masing-masing kecil dan bisa di-review dari diff dalam dua menit.
4. Satu run Colab bisa melayani S3-02 dan S4-03 sekaligus: set `PARALLEL_OCR_WHISPER = False`, hapus hasil lama 10 episode, run penuh, lalu jalankan `check_render.py`.
5. Merge, rotasi token, tag. Setelah itu baru buka epic S6 konteks drama.