"""Cell Preflight — cek dependensi, API key, GPU CUDA, dan ruang disk sebelum extract."""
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
    """Validasi lingkungan sebelum pipeline berjalan (D1/D2).

    Gagal cepat jika ffmpeg/ffprobe hilang, tidak ada satupun API key
    terjemahan, atau ruang disk bebas di bawah min_free_gb.
    """
    masalah, info = [], []

    # 1. ffmpeg & ffprobe
    for exe in ("ffmpeg", "ffprobe"):
        if not shutil.which(exe):
            masalah.append(f"{exe} tidak ditemukan")

    # 2. provider terjemahan
    provider = []
    cf_url = globals().get("CF_API_URL", "")
    cf_acc = globals().get("CF_ACCOUNT_ID", "")
    if _secret_present("CF_API_TOKEN") and (cf_url or cf_acc or _secret_present("CF_ACCOUNT_ID")):
        provider.append("llama")
    if _secret_present("GEMINI_API_KEY"):
        provider.append("gemini")
    if _secret_present("TIPROUTER_API_KEY"):
        provider.append("step")
    if need_one_provider and not provider:
        masalah.append("Tidak ada key terjemahan (Cloudflare/Gemini/TipRouter)")
    info.append(f"provider aktif: {provider}")

    # 3. GPU CUDA
    try:
        import ctranslate2
        gpu = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        gpu = False
    info.append(f"GPU CUDA: {'ada' if gpu else 'TIDAK ADA (CPU, jauh lebih lambat)'}")

    # 4. disk
    check_dir = globals().get("LOCAL_DIR") or "."
    if not os.path.exists(check_dir):
        check_dir = "."
    free_gb = shutil.disk_usage(check_dir).free / 1e9
    info.append(f"disk bebas: {free_gb:.1f} GB")
    if free_gb < min_free_gb:
        masalah.append(f"Disk bebas {free_gb:.1f} GB < {min_free_gb} GB")

    for line in info:
        dlog(f"[preflight] {line}")

    # D2: peringatan keras saat jatuh ke CPU di profil non-cpu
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
