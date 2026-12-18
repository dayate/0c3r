# ADR-007: Mode Batch via `colab-cli` (GPU T4 Otomatis, Drive API v3, dan Secret Injection)

- **Tanggal:** 2026-12-18
- **Status:** Aktif (diperbarui setelah uji coba live di Colab Free Tier)
- **Konteks:**
  Menjalankan notebook Colab lewat browser memakan resource tab dan menyulitkan pola kerja putus-nyambung di Colab Free Tier. Pada `google-colab-cli` (v0.8.0) terdapat empat kendala teknis bila langsung menjalankan notebook atau `rclone mount`:
  1. `colab drivemount` memakai endpoint `dfs_ephemeral`, sehingga setiap kali VM baru dibuat perlu izin OAuth di browser.
  2. Uji live membuktikan runtime Colab Free Tier langsung memutus VM (`Connection was lost` / `Session not found`) ketika `rclone mount` (FUSE) atau `apt-get install fuse3` dijalankan di dalam VM.
  3. `google.colab.userdata` tidak memiliki handler di `colab-cli`, sedangkan flag `colab exec --env` mencatat seluruh argumen beserta nilainya ke `~/.config/colab-cli/history/*.jsonl`.
  4. VM T4 yang tidak dimatikan eksplisit tetap berjalan di background server Google dan membakar kuota.
- **Keputusan:**
  1. **Entrypoint CLI terpisah (`colab_batch.py` + `colab_cli_runner.py`):** Menjalankan `run_batch_pipeline` secara *headless* di GPU `--gpu T4` (sesi default `suba-batch`) dengan *smart reuse* jika sesi masih aktif, `--timeout 0`, serta **auto-stop** (`colab stop`) saat selesai maupun saat `Ctrl+C` (dengan opsi `--keep`).
  2. **Drive Backend Pure-Python Google Drive API v3 (`shared/gdrive_api.py`) + fallback `colab drivemount`:**
     - `colab_batch.py` membaca OAuth2 credentials (`client_id`, `client_secret`, `refresh_token`) dari `rclone.conf` lokal lalu mengirimkannya bersama API token melalui `/content/.suba_secrets.env` (tidak ada binary `rclone` maupun `rclone.conf` di VM Colab).
     - `GDriveClient` di VM melakukan sinkronisasi berbasis REST API v3: mendukung folder *shortcut* (`shortcutDetails.targetId`), *pull* per Series ke SSD lokal, *server-side* `move_rename_folder` (0 byte) untuk promosi bucket/auto-rename, *checkpoint* upload setiap perpindahan stage (skip MD5 + *resumable upload* 8 MB chunk dengan heartbeat progres), dan pembersihan staging lokal.
     - Di Ubuntu/Linux tanpa Google Drive Desktop, `colab_batch.py list` dan `--pick` otomatis memakai `GDriveClient` yang sama.
     - Jika belum ada `rclone.conf` lokal, otomatis fallback ke `colab drivemount`.
  3. **Secret Injection via File Sementara:** Token API (`.env.colab` lokal yang di-gitignore + env shell + OAuth2 Drive) dikirim lewat `colab upload` ke `/content/.suba_secrets.env`, dimuat ke `os.environ` bersama `SUBA_DISABLE_COLAB_USERDATA=1`, lalu file sementara itu langsung dihapus. `_get_secret()` di `cell_01_config.py` melewati `google.colab.userdata` saat `SUBA_DISABLE_COLAB_USERDATA=1`.
- **Konsekuensi & Trade-Off:**
  - Pengguna perlu 1x setup OAuth Client ID pribadi + `rclone config create` di PC lokal (`python colab_batch.py setup-rclone`) agar bebas izin Google Drive selamanya di Windows maupun Linux; tanpa itu tetap bisa jalan lewat fallback `drivemount`.
  - Karena staging bekerja di SSD lokal VM dan di-checkpoint per stage, kegagalan atau putus sesi di tengah jalan tetap aman dilanjutkan tanpa mengulang stage yang sudah ter-upload.
