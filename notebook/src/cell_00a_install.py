!pip install -q rapidocr nvidia-cudnn-cu13 nvidia-cublas-cu12 pyyaml Pillow numpy tqdm funasr modelscope soundfile
!pip install -q --force-reinstall --no-deps "onnxruntime-gpu>=1.27"
import onnxruntime as _ort
assert "CUDAExecutionProvider" in _ort.get_available_providers(), \
    "CUDA EP tidak terdaftar setelah install — cek pip (onnxruntime CPU menimpa GPU?)"
!apt-get -qq update && apt-get -qq install -y fonts-noto-core fonts-dejavu-core
!ffmpeg -version | head -1
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
