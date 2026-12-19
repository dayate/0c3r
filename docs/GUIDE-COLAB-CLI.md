# Panduan Batch Mode via `colab-cli` (Tanpa Browser — Windows & Ubuntu/Linux)

Panduan lengkap dari nol hingga jalan untuk menjalankan Suba Batch Mode langsung dari terminal lokal menggunakan `google-colab-cli` — otomatis memakai **GPU T4**, sinkronisasi Google Drive tanpa popup izin berulang lewat **Google Drive API v3** pure Python (`shared/gdrive_api.py`), serta injeksi API token aman dari `.env.colab`.

> **Penting:** VM Colab sama sekali **tidak** menjalankan binary `rclone` maupun `rclone mount` (karena runtime Colab Free Tier otomatis memutus VM yang menjalankan FUSE `rclone mount`). `rclone` hanya dipakai 1x di PC/laptop lokal untuk memperoleh token OAuth2 di `rclone.conf`.

## 1. Setup Dari Nol (Sekali Saja)

### Langkah 1 — Clone Repo & Siapkan Python Lokal

- **Windows (PowerShell):**
  ```powershell
  git clone https://github.com/dayate/0c3r.git Suba
  cd Suba
  python -m venv .venv
  .\.venv\Scripts\python.exe -m pip install requests
  ```
- **Ubuntu/Linux:**
  ```bash
  git clone https://github.com/dayate/0c3r.git Suba
  cd Suba
  python3 -m venv .venv
  ./.venv/bin/python -m pip install requests
  ```
  *(Paket `requests` di Python lokal dipakai oleh `list` dan `run --pick` saat membaca Google Drive API v3, misalnya di Ubuntu/Linux yang tidak memiliki Google Drive Desktop.)*

### Langkah 2 — Install & Login `google-colab-cli`

Install via `uv` (atau `pipx`):
```bash
uv tool install google-colab-cli
# atau: pipx install google-colab-cli
```
Verifikasi status login:
```bash
colab whoami
```
Jika belum login:
```bash
colab auth login
# atau: colab --auth=oauth2 sessions
```
*(Catatan Ubuntu VPS headless tanpa browser: `colab-cli` menyimpan token OAuth di keyring OS `google-colab-cli` / `oauth_token`, atau bisa memakai `--auth=adc` dengan `gcloud auth application-default login --no-launch-browser`. Untuk `rclone.conf`, login di PC lokal terlebih dahulu lalu salin ke `~/.config/rclone/rclone.conf` di VPS.)*

### Langkah 3 — Buat OAuth Client ID Pribadi di Google Cloud Console

*(Wajib karena Client ID publik bawaan `rclone` sudah diblokir Google.)*

1. Buka [Google Cloud Console](https://console.cloud.google.com/) → klik dropdown project → **New Project** (mis. `suba-rclone`).
2. Menu **APIs & Services → Library** → cari **Google Drive API** → klik **Enable**.
3. Menu **OAuth consent screen** (atau **Google Auth Platform → Audience**):
   - Pilih **External**, isi App name & email Anda, lalu simpan.
   - Klik **PUBLISH APP** → konfirmasi ke **In production**. *(Tidak perlu submit verifikasi Google untuk pemakaian pribadi; langkah ini mencegah refresh token kedaluwarsa tiap 7 hari.)*
4. Menu **Credentials** (atau **Clients**) → **+ Create Credentials → OAuth client ID** → Application type: **Desktop app** → salin **Client ID** & **Client Secret**.

### Langkah 4 — Setup `rclone` Lokal 1x Seumur Hidup

- **Windows (PowerShell):**
  ```powershell
  winget install Rclone.Rclone
  rclone config create gdrive drive client_id "<CLIENT_ID>" client_secret "<CLIENT_SECRET>" scope drive
  .\.venv\Scripts\python.exe colab_batch.py setup-rclone
  ```
- **Ubuntu/Linux:**
  ```bash
  sudo apt update && sudo apt install -y rclone
  rclone config create gdrive drive client_id "<CLIENT_ID>" client_secret "<CLIENT_SECRET>" scope drive
  ./.venv/bin/python colab_batch.py setup-rclone
  ```
Saat browser menampilkan peringatan *"Google hasn't verified this app"*, klik **Advanced** → **Go to ... (unsafe)** → **Allow / Continue**.
*(Jika `rclone.conf` belum disetel, `colab_batch.py` tetap bisa jalan dengan fallback `colab drivemount`, hanya saja tetap meminta konfirmasi OAuth di browser tiap VM baru dibuat.)*

### Langkah 5 — Isi API Token di `.env.colab`

- **Windows (PowerShell):**
  ```powershell
  Copy-Item .env.colab.example .env.colab
  ```
- **Ubuntu/Linux:**
  ```bash
  cp .env.colab.example .env.colab
  ```
Buka `.env.colab` (mengacu pada [`.env.colab.example`](../.env.colab.example)) lalu isi `GEMINI_API_KEY` / `GEMINI_API_KEYS` (multi-key), `CF_ACCOUNT_ID`, dan `CF_API_TOKEN`. File `.env.colab` sudah masuk `.gitignore`.
*(Di Ubuntu/Linux tanpa Google Drive Desktop, `LOCAL_DUANJU_ROOT` boleh dibiarkan apa adanya — `list` dan `--pick` otomatis fallback ke Google Drive API v3.)*

### Langkah 6 — Verifikasi & Uji Coba Pertama

```bash
# 1. Cek daftar Series dari Drive lokal (Windows) atau Drive API v3 (Linux)
python colab_batch.py list

# 2. Validasi config, mode Drive, dan key terbaca tanpa menyewa GPU
python colab_batch.py run --dry-run

# 3. Uji coba 1 Series di GPU T4
python colab_batch.py run --pick
```
*(Di Windows tanpa aktivasi venv, ganti `python` dengan `.\.venv\Scripts\python.exe`; di Linux ganti dengan `./.venv/bin/python`.)*

## 2. Perintah Harian

- **Cek daftar & progres Series (tanpa menyewa GPU):**
  ```powershell
  python colab_batch.py list
  ```
- **Uji konfigurasi tanpa menyewa GPU (`--dry-run`):**
  ```powershell
  python colab_batch.py run --dry-run
  ```
- **Jalankan seluruh Series aktif (`WAITING` + `ON-PROGRESS`) otomatis di GPU T4:**
  ```powershell
  python colab_batch.py run
  ```
- **Pilih Series secara interaktif di terminal sebelum menyewa GPU T4:**
  ```powershell
  python colab_batch.py run --pick
  ```
- **Jalankan Series atau Stage tertentu:**
  ```powershell
  python colab_batch.py run --series "Angin Laut" "Kolosal" --order series_first
  python colab_batch.py run --stages ocr,translate,render
  ```
- **Jalankan tanpa FunASR ASR (mode OCR murni lebih cepat):**
  ```powershell
  python colab_batch.py run --no-asr
  ```
- **Pertahankan VM tetap hidup setelah selesai (`--keep`) & hentikan manual nanti:**
  ```powershell
  python colab_batch.py run --keep
  python colab_batch.py status
  python colab_batch.py stop
  ```

## 3. Cara Kerja Keamanan, Sync & Siklus Hidup VM

- **Otomatis GPU T4 & Cold-Start Cepat**: `colab_batch.py` memakai sesi `suba-batch` (`--gpu T4`) dengan auto-retry *transient* timeout pada `upload`/`exec`, memakai `uv pip install --system` + instalasi font `apt` paralel di VM (tanpa `modelscope`), serta me-reuse sesi jika masih aktif.
- **Sync Pure-Python Drive API v3 (`gdrive_api.py`)**: `colab_batch.py` mengekstrak `GDRIVE_CLIENT_ID`, `GDRIVE_CLIENT_SECRET`, dan `GDRIVE_REFRESH_TOKEN` dari `rclone.conf` lokal ke file sementara `/content/.suba_secrets.env` (tidak pernah mengirim `rclone.conf` maupun menyalakan `rclone` di VM). Di VM, `colab_cli_runner.py` menarik tiap Series secara selektif sesuai `--stages` (melewati `episodes_hardsub_id`/`merged` bila tidak render/merge), memakai cache MD5 `(size, mtime_ns)` + mengecualikan file sementara (`.tmp`, `.part`, `.wav`, `__pycache__`) saat *checkpoint* upload (tanpa push kosong sesudah `extract`), memindahkan/me-rename folder *server-side* (0 byte), serta mendukung Google Drive *shortcut* (`duanju` shared folder).
- **Auto-Stop Aman**: Saat batch selesai atau dihentikan dengan `Ctrl+C`, `colab stop` otomatis dipanggil (kecuali `--keep`).
- **Auto-Rename & Penamaan Hasil**: Jika folder input masih bernama random/ID, pipeline otomatis me-rename folder `input/` & `output/` sesuai judul drama (`title_id` → `title_zh` dari `series.json`/`drama_context.yaml`) dan menamai hasil render/merge menjadi `001 - <Judul>.mp4` serta `<Judul> - Full ID Hardsub.mp4`.
- **Token Aman**: Seluruh API key & OAuth token diunggah lewat `/content/.suba_secrets.env` lalu langsung dihapus setelah dimuat ke `os.environ` — tidak pernah tercatat di argumen CLI maupun `~/.config/colab-cli/history/*.jsonl`.
