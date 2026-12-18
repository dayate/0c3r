# Panduan Batch Mode via `colab-cli` (Tanpa Browser — Windows & Ubuntu/Linux)

Panduan menjalankan Suba Batch Mode langsung dari terminal lokal menggunakan `google-colab-cli` — otomatis memakai **GPU T4**, sinkronisasi Google Drive tanpa popup izin berulang lewat **Google Drive API v3** pure Python (`shared/gdrive_api.py`), serta injeksi API token aman dari `.env.colab`.

> **Penting:** VM Colab sama sekali **tidak** menjalankan binary `rclone` maupun `rclone mount` (karena runtime Colab Free Tier otomatis memutus VM yang menjalankan FUSE `rclone mount`). `rclone` hanya dipakai 1x di PC/laptop lokal untuk memperoleh token OAuth2 di `rclone.conf`.

## 1. Prasyarat (Sekali Saja)

1. **`google-colab-cli` sudah terpasang & login**:
   ```bash
   colab whoami
   ```
   *(Jika belum login: `colab auth login` atau `colab --auth=oauth2 sessions`.)*
2. **Buat OAuth Client ID pribadi di Google Cloud Console** *(wajib karena Client ID publik bawaan rclone sudah diblokir Google)*:
   - Buka [Google Cloud Console](https://console.cloud.google.com/) → buat project baru (mis. `suba-rclone`).
   - Menu **APIs & Services → Library** → cari **Google Drive API** → **Enable**.
   - Menu **OAuth consent screen** (atau **Google Auth Platform → Audience**): pilih **External**, isi nama app & email, lalu klik **PUBLISH APP** → **In production** *(tidak perlu verifikasi Google untuk pemakaian pribadi; menjaga refresh token tidak kedaluwarsa setiap 7 hari)*.
   - Menu **Credentials** → **+ Create Credentials → OAuth client ID** → Application type: **Desktop app** → salin **Client ID** & **Client Secret**.
3. **Setup `rclone` lokal 1x seumur hidup**:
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
     python3 colab_batch.py setup-rclone
     ```
   - **Ubuntu VPS headless (tanpa browser):** lakukan login di PC lokal terlebih dahulu, lalu salin `~/.config/rclone/rclone.conf` (dan kredensial `colab-cli`) ke VPS.
   - *(Jika `rclone.conf` belum disetel, `colab_batch.py` tetap bisa jalan dengan fallback `colab drivemount`, hanya saja tetap meminta konfirmasi OAuth di browser tiap VM baru dibuat.)*
4. **Isi API token di `.env.colab`**:
   Salin [`.env.colab.example`](../.env.colab.example) menjadi `.env.colab` di root repo, lalu isi `GEMINI_API_KEY` / `GEMINI_API_KEYS` (multi-key), `CF_ACCOUNT_ID`, dan `CF_API_TOKEN`. File `.env.colab` sudah masuk `.gitignore`.

## 2. Perintah Harian

- **Cek daftar & progres Series (otomatis membaca Drive lokal di Windows, atau langsung Drive API v3 di Ubuntu/Linux tanpa Google Drive Desktop):**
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
- **Pertahankan VM tetap hidup setelah selesai (`--keep`) & hentikan manual nanti:**
  ```powershell
  python colab_batch.py run --keep
  python colab_batch.py status
  python colab_batch.py stop
  ```

## 3. Cara Kerja Keamanan, Sync & Siklus Hidup VM

- **Otomatis GPU T4 & Reuse Sesi**: `colab_batch.py` memakai sesi `suba-batch` (`--gpu T4`). Jika sesi masih aktif, VM langsung dipakai ulang tanpa install ulang dependensi; jika belum ada, dibuat otomatis.
- **Sync Pure-Python Drive API v3 (`gdrive_api.py`)**: `colab_batch.py` mengekstrak `GDRIVE_CLIENT_ID`, `GDRIVE_CLIENT_SECRET`, dan `GDRIVE_REFRESH_TOKEN` dari `rclone.conf` lokal ke file sementara `/content/.suba_secrets.env` (tidak pernah mengirim `rclone.conf` maupun menyalakan `rclone` di VM). Di VM, `colab_cli_runner.py` menarik tiap Series ke SSD lokal, melakukan *checkpoint* upload ke Drive setiap pergantian stage (MD5 *skip* + *resumable upload* ber-heartbeat progres untuk video besar), memindahkan/me-rename folder *server-side* (0 byte), serta mendukung Google Drive *shortcut* (`duanju` shared folder).
- **Auto-Stop Aman**: Saat batch selesai atau dihentikan dengan `Ctrl+C`, `colab stop` otomatis dipanggil (kecuali `--keep`).
- **Auto-Rename & Penamaan Hasil**: Jika folder input masih bernama random/ID, pipeline otomatis me-rename folder `input/` & `output/` sesuai judul drama (`title_id` → `title_zh` dari `series.json`/`drama_context.yaml`) dan menamai hasil render/merge menjadi `001 - <Judul>.mp4` serta `<Judul> - Full ID Hardsub.mp4`.
- **Token Aman**: Seluruh API key & OAuth token diunggah lewat `/content/.suba_secrets.env` lalu langsung dihapus setelah dimuat ke `os.environ` — tidak pernah tercatat di argumen CLI maupun `~/.config/colab-cli/history/*.jsonl`.
