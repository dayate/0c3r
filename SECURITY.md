# Kebijakan Keamanan & Pengelolaan Secret

## Aturan Secret

- API key (`CF_ACCOUNT_ID`, `CF_API_TOKEN`, `GEMINI_API_KEY`, `GEMINI_API_KEY_2..10`, `GEMINI_API_KEYS`, `TIPROUTER_API_KEY`, `HF_TOKEN`) **tidak boleh** ditulis ke notebook, file konfigurasi repo, maupun log.
- Di Google Colab dan Kaggle, simpan seluruh kredensial lewat panel **Secrets**. Di lingkungan lokal/CI, gunakan environment variable.

## Catatan Rotasi Token Cloudflare (`S5-02`)

- Riwayat commit lama pada cabang awal sempat memuat `CF_ACCOUNT_ID` sebelum dipindahkan ke Colab Secrets (`_get_secret`).
- **Tindakan operator:** buat token Workers AI baru di dashboard Cloudflare, cabut token lama, perbarui Colab Secret `CF_API_TOKEN` serta environment lokal, lalu verifikasi token lama mengembalikan HTTP `401`.
