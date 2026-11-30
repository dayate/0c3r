# OCR GPU (RapidOCR 3.x, 2026-11-27 — tes: 8,4x vs CPU, 0,62 vs 5,25 dtk/frame):
# - rapidocr 3.x (model default PP-OCRv6, API baru: out = eng(arr)).
# - onnxruntime-gpu >=1.27 = build CUDA 13. Colab saat ini CUDA 13.0;
#   versi 1.26 (build CUDA 12) TIDAK BISA load dan session-nya diam-diam
#   jatuh ke CPU — cell OCR men-assert CUDA sebelum jalan.
# - nvidia-cudnn-cu13: cuDNN buat CUDA EP (di-preload di cell OCR).
#   nvidia-cublas-cu13 SENGAJA tidak ada: paketnya placeholder 0.0.1 tanpa
#   wheel, dan sistem sudah punya libcublas.so.13.
# - nvidia-cublas-cu12 TETAP ada: Whisper (faster-whisper/CTranslate2) butuh
#   libcublas.so.12. nvidia-cudnn-cu12 DIGANTI cu13: CTranslate2 tidak
#   link cuDNN (dicek via ldd), jadi tidak ada yang butuh cudnn-cu12.
# - onnxruntime-gpu DIPASANG TERAKHIR dengan --force-reinstall --no-deps
#   (2026-11-28): faster-whisper menarik onnxruntime CPU, dan pip
#   memasangnya belakangan sehingga menimpa file GPU — hasilnya kedua
#   paket 1.32.0 terpasang tapi CUDA EP tidak terdaftar (tes manual
#   operator di T4). Pasang ulang paksa di akhir memastikan file GPU
#   yang menang; assert di bawah gagal cepat kalau masih CPU.
# - gradio==6.32.0: GUI cell 10 (bukan ipywidgets lagi — cell Tuning
#   dihapus 2026-11-29). Dipasang di baris pertama supaya
#   onnxruntime-gpu tetap TERAKHIR (lihat di bawah); Gradio sendiri
#   tidak depend on onnxruntime (dicek di VM: ORT tetap 1.32.0 CPU
#   setelah install gradio).
# - hf-xet: unduh model Hugging Face berkinerja tinggi via Xet (pengganti
#   hf_transfer yang SUDAH deprecated di huggingface_hub 2.x — terverifikasi
#   di venv 2026-11-29: huggingface_hub 2.5.0 hanya memunculkan FutureWarning
#   untuk HF_HUB_ENABLE_HF_TRANSFER, tanpa mempercepat unduhan; hf-xet
#   sudah jadi dependensi huggingface_hub 2.x, dipasang eksplisit di sini
#   sebagai pengaman). Env var di bawah harus dipasang SEBELUM import
#   faster-whisper/huggingface_hub pertama kali — cell Whisper memasangnya
#   lagi di _get_model sebagai pengaman. Kalau repo model belum Xet-backed,
#   unduhan jatuh ke jalur biasa (tidak ada ruginya).
# - tqdm: loading bar per stage (2026-11-30, log bersih). Dipakai lewat
#   tqdm.auto: di Colab memilih widget notebook (tidak menulis ke stdout
#   -> tidak mengotori file log), di terminal memilih tqdm standar
#   (stderr). Sering sudah ter-install di Colab, dipasang eksplisit di
#   sini sebagai pengaman (paket kecil, murni Python).
!pip install -q rapidocr nvidia-cudnn-cu13 faster-whisper gradio==6.32.0 matplotlib nvidia-cublas-cu12 hf-xet tqdm
!pip install -q --force-reinstall --no-deps "onnxruntime-gpu>=1.27"
import os as _os
_os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
try:
    from google.colab import userdata as _ud
    _hf = _ud.get("HF_TOKEN")
    if _hf:
        _os.environ["HF_TOKEN"] = str(_hf).strip()
except Exception:
    pass
import onnxruntime as _ort
assert "CUDAExecutionProvider" in _ort.get_available_providers(), \
    "CUDA EP tidak terdaftar setelah install — cek pip (onnxruntime CPU menimpa GPU?)"
!apt-get -qq update && apt-get -qq install -y fonts-noto-core fonts-dejavu-core
!ffmpeg -version | head -1
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
