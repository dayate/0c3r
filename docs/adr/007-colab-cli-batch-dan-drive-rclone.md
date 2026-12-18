# ADR-007: Mode Batch via `colab-cli` (GPU T4 Otomatis, `rclone` Mount, dan Secret Injection)

- **Tanggal:** 2026-12-18
- **Status:** Aktif
- **Konteks:**
  Menjalankan notebook Colab lewat browser memakan resource tab dan menyulitkan pola kerja putus-nyambung di Colab Free Tier. Pada `google-colab-cli` (v0.8.0) terdapat tiga kendala teknis bila langsung menjalankan notebook biasa:
  1. `colab drivemount` memakai endpoint `dfs_ephemeral`, sehingga setiap kali VM baru dibuat perlu izin OAuth di browser.
  2. `google.colab.userdata` tidak memiliki handler di `colab-cli`, sedangkan flag `colab exec --env` mencatat seluruh argumen beserta nilainya ke `~/.config/colab-cli/history/*.jsonl`.
  3. VM T4 yang tidak dimatikan eksplisit tetap berjalan di background server Google dan membakar kuota.
- **Keputusan:**
  1. **Entrypoint CLI terpisah (`colab_batch.py` + `colab_cli_runner.py`):** Menjalankan `run_batch_pipeline` secara *headless* di GPU `--gpu T4` (sesi default `suba-batch`) dengan *smart reuse* jika sesi masih aktif, `--timeout 0`, serta **auto-stop** (flush `rclone` lalu `colab stop`) saat selesai maupun saat `Ctrl+C` (dengan opsi `--keep`).
  2. **Drive Backend Hybrid (`rclone` + fallback `colab drivemount`):** Jika `rclone.conf` lokal memiliki remote `[gdrive]` (atau `RCLONE_REMOTE`), CLI mengunggah sementara konfigurasi `rclone` ke `/tmp/.suba_rclone.conf` dan me-mount **hanya** subfolder `gdrive:duanju` ke `/content/drive/MyDrive/duanju` (`--vfs-cache-mode writes`) — nol popup izin Drive berulang meski VM berganti. Jika belum ada `rclone`, otomatis fallback ke `colab drivemount` (hanya dipanggil bila `/content/drive/MyDrive` belum ter-mount).
  3. **Secret Injection via File Sementara:** Token API (`.env.colab` lokal yang di-gitignore + env shell) dikirim lewat `colab upload` ke `/content/.suba_secrets.env`, dimuat ke `os.environ` bersama `SUBA_DISABLE_COLAB_USERDATA=1`, lalu file sementara itu langsung dihapus. `_get_secret()` di `cell_01_config.py` melewati `google.colab.userdata` saat `SUBA_DISABLE_COLAB_USERDATA=1`.
- **Konsekuensi & Trade-Off:**
  - Pengguna perlu setup `rclone` 1 kali di PC lokal (`python colab_batch.py setup-rclone`) agar benar-benar bebas izin Google Drive seterusnya; tanpa itu tetap bisa jalan lewat fallback `drivemount`.
  - Karena API token dikirim via file upload sementara, token tidak pernah muncul di log riwayat `colab-cli` maupun argumen baris perintah.
