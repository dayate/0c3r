import os
import shutil

if "dlog" not in globals():
    def dlog(msg):
        return None


def _secret_present(name):
    fn = globals().get("_get_secret")
    if callable(fn):
        try:
            return bool(fn(name))
        except TypeError:
            return bool(fn(name, ""))
    return bool((os.environ.get(name) or "").strip())


def preflight(min_free_gb=10, need_one_provider=True, total_durasi_video_detik=0.0,
              interactive=False):
    masalah, info = [], []

    for exe in ("ffmpeg", "ffprobe"):
        if not shutil.which(exe):
            masalah.append(f"{exe} tidak ditemukan")

    provider = []
    tr_prov = str(globals().get("TRANSLATE_PROVIDER", "auto") or "auto").lower()
    tip_on = bool(globals().get("TIPROUTER_ENABLED", False))
    cf_url = globals().get("CF_API_URL", "")
    cf_acc = globals().get("CF_ACCOUNT_ID", "")
    if tr_prov in ("gemini", "auto"):
        _gk_fn = globals().get("_get_gemini_api_keys")
        _n_gk = len(_gk_fn()) if callable(_gk_fn) else (1 if _secret_present("GEMINI_API_KEY") or _secret_present("GEMINI_API_KEYS") else 0)
        if _n_gk:
            provider.append("gemini" if _n_gk == 1 else f"gemini({_n_gk}x)")
    if tr_prov in ("cloudflare", "cf", "llama", "auto") and _secret_present("CF_API_TOKEN") and (cf_url or cf_acc or _secret_present("CF_ACCOUNT_ID")):
        provider.append("cloudflare")
    if tip_on and _secret_present("TIPROUTER_API_KEY"):
        provider.append("step")
    if need_one_provider and not provider:
        masalah.append("Tidak ada key terjemahan (Gemini/Cloudflare)")
    info.append(f"provider aktif: {provider}")

    gpu = False
    try:
        import onnxruntime as _ort
        gpu = "CUDAExecutionProvider" in _ort.get_available_providers()
    except Exception:
        pass
    if not gpu:
        try:
            import torch
            gpu = bool(torch.cuda.is_available())
        except Exception:
            pass
    if not gpu and shutil.which("nvidia-smi"):
        try:
            import subprocess as _sp
            _r = _sp.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=5)
            gpu = _r.returncode == 0 and "GPU" in _r.stdout
        except Exception:
            pass
    info.append(f"GPU CUDA: {'ada' if gpu else 'TIDAK ADA (CPU, jauh lebih lambat)'}")

    check_dir = globals().get("LOCAL_DIR") or "."
    if not os.path.exists(check_dir):
        check_dir = "."
    free_gb = shutil.disk_usage(check_dir).free / 1e9
    info.append(f"disk bebas: {free_gb:.1f} GB")
    if free_gb < min_free_gb:
        masalah.append(f"Disk bebas {free_gb:.1f} GB < {min_free_gb} GB")

    for line in info:
        dlog(f"[preflight] {line}")

    prof = str(globals().get("PROFILE", "colab")).lower()
    if not gpu and prof != "cpu":
        est_menit = float(total_durasi_video_detik) * 4.0 / 60.0
        warn = (f"[preflight] PERINGATAN CPU: profil={prof} tanpa GPU CUDA — "
                f"perkiraan {est_menit:.0f} menit untuk "
                f"{float(total_durasi_video_detik) / 60.0:.1f} menit video")
        dlog(warn)
        print(warn, flush=True)
        if interactive:
            ans = input("Lanjut di CPU? [y/N] ").strip().lower()
            if ans not in ("y", "yes"):
                raise RuntimeError("Dibatalkan operator pada mode CPU")

    if masalah:
        for m in masalah:
            dlog(f"[preflight] MASALAH: {m}")
        raise RuntimeError("Preflight gagal: " + "; ".join(masalah))
    dlog("[preflight] OK")
    return True
