# OCR GPU (RapidOCR 3.x, 2026-11-27) — varian Kaggle: tanpa install cublas
# (CUDA libs sudah ada di image Kaggle), tapi build onnxruntime-gpu harus
# cocok dengan CUDA image-nya: CUDA 13 -> >=1.27, CUDA 12 -> <1.27.
# (Colab saat ini CUDA 13.0; Kaggle kemungkinan masih CUDA 12.)
# JALUR KAGGLE INI BELUM PERNAH DITES END-TO-END — kalau cell OCR gagal
# di assert CUDA, kirim log-nya sebelum mengubah apa pun.
# gradio==6.32.0: GUI cell 10 (bukan ipywidgets lagi — cell Tuning dihapus
# 2026-11-29). Gradio tidak depend on onnxruntime (dicek di VM).
# hf-xet: unduh model Hugging Face berkinerja tinggi via Xet (pengganti
# hf_transfer yang SUDAH deprecated di huggingface_hub 2.x — terverifikasi
# di venv 2026-11-29: huggingface_hub 2.5.0 hanya memunculkan FutureWarning
# untuk HF_HUB_ENABLE_HF_TRANSFER, tanpa mempercepat unduhan; hf-xet sudah
# jadi dependensi huggingface_hub 2.x, dipasang eksplisit di sini sebagai
# pengaman). Env var di bawah harus dipasang SEBELUM import
# faster-whisper/huggingface_hub pertama kali — cell Whisper memasangnya
# lagi di _get_model sebagai pengaman. Kalau repo model belum Xet-backed,
# unduhan jatuh ke jalur biasa (tidak ada ruginya).
# tqdm: loading bar per stage (2026-11-30, log bersih) — `tqdm.auto`
# memilih widget notebook di Colab (tidak menulis ke stdout, tidak
# mengotori file log) dan tqdm standar di terminal. Sering sudah
# ter-install di Kaggle, dipasang eksplisit sebagai pengaman.
!pip install -q rapidocr faster-whisper gradio==6.32.0 matplotlib hf-xet tqdm
import os as _os
_os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
import glob
_cuda_dirs = sorted(glob.glob('/usr/local/cuda-*/'))
_cuda13 = any('cuda-13' in d for d in _cuda_dirs)
_ort = 'onnxruntime-gpu>=1.27' if _cuda13 else 'onnxruntime-gpu<1.27'
_cudnn = 'nvidia-cudnn-cu13' if _cuda13 else 'nvidia-cudnn-cu12'
print('CUDA dirs:', _cuda_dirs, '-> ORT:', _ort, '| cuDNN:', _cudnn)
import subprocess
subprocess.run(['pip', 'install', '-q', _cudnn], check=True)
subprocess.run(['pip', 'install', '-q', '--force-reinstall', '--no-deps', _ort], check=True)
import onnxruntime as _ort_mod
assert "CUDAExecutionProvider" in _ort_mod.get_available_providers(), \
    "CUDA EP tidak terdaftar setelah install — cek pip (onnxruntime CPU menimpa GPU?)"
!apt-get -qq update && apt-get -qq install -y fonts-noto-core fonts-dejavu-core || true
!ffmpeg -version | head -1
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
