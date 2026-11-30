"""Laporan kepadatan subtitle per episode untuk mendeteksi subtitle yang terlewat."""
import statistics


def density_report(episodes, log_fn=None):
    """episodes: list of (nama, jumlah_baris, durasi_detik).

    Mencetak median kepadatan (baris/menit) dan PERINGATAN untuk episode
    yang kepadatannya di bawah 70% median.
    """
    _log = log_fn or globals().get("dlog") or print
    rows = [(n, b / (d / 60.0)) for n, b, d in episodes if d > 0]
    if not rows:
        return []
    med = statistics.median(v for _, v in rows)
    _log(f"[qa] median kepadatan {med:.1f} baris/menit")
    warnings = []
    for n, v in rows:
        if med > 0 and v < 0.7 * med:
            msg = (f"[qa] PERINGATAN {n}: {v:.1f} baris/menit "
                   f"({100 * v / med:.0f}% median). Cek ROI/MIN_CONF, "
                   f"mungkin subtitle terlewat.")
            _log(msg)
            warnings.append(n)
    return warnings

