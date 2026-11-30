def require(name, hint):
    """Pastikan simbol dari cell prasyarat sudah dijalankan."""
    if name not in globals():
        raise RuntimeError(f"{name} belum ada. Jalankan cell '{hint}' dulu.")

