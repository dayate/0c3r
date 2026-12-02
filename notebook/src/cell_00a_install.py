!pip install -q rapidocr nvidia-cudnn-cu13 faster-whisper matplotlib nvidia-cublas-cu12 hf-xet tqdm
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
