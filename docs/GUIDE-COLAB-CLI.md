# Panduan Batch Mode via `colab-cli` (Tanpa Browser)

Panduan menjalankan Suba Batch Mode langsung dari terminal lokal menggunakan `google-colab-cli` — otomatis memakai **GPU T4**, mendukung **akses Google Drive tanpa popup izin berulang (`rclone`)**, serta injeksi API token yang aman dari `.env.colab`.

## 1. Prasyarat (Sekali Saja)

1. **`google-colab-cli` sudah terpasang & login**:
   ```bash
   colab whoami
   ```
   *(Jika belum login: `colab auth login` atau `colab --auth=oauth2 sessions`.)*
2. **Setup `rclone` 1x seumur hidup** (agar tidak pernah diminta izin mount Google Drive tiap VM baru):
   ```powershell
   python colab_batch.py setup-rclone
   ```
   Jika belum terpasang di Windows:
   ```powershell
   winget install Rclone.Rclone
   rclone config create gdrive drive
   ```
   *(Jika `rclone` belum disetel, `colab_batch.py` tetap bisa jalan dengan fallback `colab drivemount`, hanya saja tetap meminta konfirmasi OAuth tiap VM baru dibuat.)*
3. **Isi API token di `.env.colab`**:
   Salin [`.env.colab.example`](../.env.colab.example) menjadi `.env.colab` di root repo, lalu isi `GEMINI_API_KEY` / `GEMINI_API_KEYS` (multi-key), `CF_ACCOUNT_ID`, dan `CF_API_TOKEN`. File `.env.colab` sudah masuk `.gitignore`.

## 2. Perintah Harian

- **Cek daftar & progres Series di Drive lokal (tanpa menyewa GPU)**:
  ```powershell
  python colab_batch.py list
  ```
- **Uji konfigurasi tanpa menyewa GPU (`--dry-run`)**:
  ```powershell
  python colab_batch.py run --dry-run
  ```
- **Jalankan seluruh Series aktif (`WAITING` + `ON-PROGRESS`) otomatis di GPU T4**:
  ```powershell
  python colab_batch.py run
  ```
- **Pilih Series secara interaktif di terminal sebelum menyewa GPU T4**:
  ```powershell
  python colab_batch.py run --pick
  ```
- **Jalankan Series atau Stage tertentu**:
  ```powershell
  python colab_batch.py run --series "Angin Laut" "Kolosal" --order series_first
  python colab_batch.py run --stages ocr,translate,render
  ```
- **Pertahankan VM tetap hidup setelah selesai (`--keep`) & hentikan manual nanti**:
  ```powershell
  python colab_batch.py run --keep
  python colab_batch.py status
  python colab_batch.py stop
  ```

## 3. Cara Kerja Keamanan & Siklus Hidup VM

- **Otomatis GPU T4 & Reuse Sesi**: `colab_batch.py` memakai sesi `suba-batch` (`--gpu T4`). Jika sesi masih aktif, VM langsung dipakai ulang tanpa install ulang dependensi; jika belum ada, dibuat otomatis.
- **Auto-Stop Aman**: Saat batch selesai atau dihentikan dengan `Ctrl+C`, `rclone` di-unmount agar cache tulis ter-flush ke Google Drive lalu `colab stop` otomatis dipanggil (kecuali `--keep`).
- **Auto-Rename & Penamaan Hasil**: Jika folder input masih bernama random/ID, pipeline otomatis me-rename folder `input/` & `output/` sesuai judul drama (`title_id` → `title_zh` dari `series.json`/`drama_context.yaml`) dan menamai hasil render/merge menjadi `001 - <Judul>.mp4` serta `<Judul> - Full ID Hardsub.mp4`.
- **Token Aman**: API key diunggah lewat file sementara `/content/.suba_secrets.env` lalu langsung dihapus setelah dimuat ke `os.environ` — tidak pernah tercatat di argumen CLI maupun `~/.config/colab-cli/history/*.jsonl`.
