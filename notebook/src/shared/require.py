def require(name, hint):
    if name not in globals():
        raise RuntimeError(f"{name} belum ada. Jalankan cell '{hint}' dulu.")
