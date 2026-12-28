# AGENTS.md

Panduan alur kerja repo **Suba (`0c3r`)** untuk kontributor manusia & AI agent.

## Alur Kerja GitHub (Wajib)
1. **Issue-first**: Buat GitHub Issue sebelum mengubah kode (`enhancement`, `bug`, dll.). Untuk perubahan lintas repo dengan `dayate/HongguoVault`, tautkan kedua issue satu sama lain.
2. **Feature branch**: Kerjakan di branch pendek dari `main`, misal `feat/issue-<N>-<slug>` atau `fix/issue-<N>-<slug>`.
3. **Conventional Commits + Co-author**: Gunakan prefix `feat(...)`, `fix(...)`, `docs(...)`, `test(...)`, `chore(...)` dengan `refs #<N>` dan trailer:
   ```text
   Co-authored-by: Onyx <onyx@users.noreply.github.com>
   ```
4. **Pull Request & Merge**: Buka PR yang menyertakan `Closes #<N>`, ringkasan perubahan, dan hasil verifikasi. Merge ke `main`, lalu sync branch lokal.
5. **Deploy & Komentar Verifikasi**: Setelah deploy Altare selesai, tulis commit hash & hasil smoke test sebagai komentar penutup di Issue.

## Aturan Teknis & Keamanan
- **Rahasia**: Jangan pernah mencetak atau meng-commit API key, bot token, atau isi `.env`. Selalu bungkus error HTTP dengan `mask_secrets()`.
- **Bot Telegram Deploy**: `/root/suba-bot/bot.py` adalah salinan file (bukan symlink). Setelah `git pull` di `/root/suba-0c3r`:
  ```bash
  cp /root/suba-0c3r/scripts/telegram_bot.py /root/suba-bot/bot.py
  chmod 700 /root/suba-bot/bot.py
  suba-bot-ctl restart
  ```
- **Colab Run Safety**: Jangan pernah membunuh proses `colab_batch.py run` yang sedang aktif tanpa memeriksa `ps -ef`, `colab status -s suba-batch`, dan file `run-*.log` terbaru.
- **Keyring**: `colab-cli` di Altare wajib memakai `PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring`.

## Perintah Verifikasi Lokal
```powershell
python -m py_compile scripts\telegram_bot.py
python -m unittest discover -s tests
```
