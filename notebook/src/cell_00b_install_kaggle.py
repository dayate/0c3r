!pip install -q rapidocr faster-whisper matplotlib hf-xet tqdm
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
