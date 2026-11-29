"""Cell 3c — Debug log: rekam semua output cell berikutnya ke log-colab.txt.

Jalankan cell ini SETELAH cell config/validator (3/3b) dan SEBELUM stage
cells (extract/OCR/Whisper/translate/render) supaya seluruh log pipeline
satu sesi tersimpan ke satu file untuk dianalisa.

Cara kerja: tee Python-level untuk sys.stdout dan sys.stderr — tiap baris
ditulis ke file log SEKALIGUS ke output notebook (tampilan di Colab tetap
muncul normal). Kode ANSI (warna colorlog RapidOCR dsb.) di-strip sebelum
ditulis ke file, jadi log-colab.txt plain text murni — tampilan notebook
tetap menerima teks asli apa adanya. File dibuka mode append + header sesi
jadi run berulang tidak saling menimpa. Flush tiap baris supaya log tetap
utuh kalau runtime mati. Idempotent: cell di-run ulang tidak menumpuk tee
(dideteksi lewat atribut pada stream, bukan global cell yang ter-reset
saat re-exec). Fail-soft: kalau Drive belum di-mount atau path tidak bisa
ditulis, cell hanya mencetak peringatan dan pipeline lanjut tanpa logging.

Lokasi file: BASE_OUT_DIR/log-colab.txt — BASE_OUT_DIR dari cell config
(Colab: /content/drive/MyDrive/duanju/suba_hardsub, Kaggle:
 /kaggle/working/suba_hardsub). Path lengkap dicetak saat cell dijalankan.

BATASAN (jujur): tee Python-level menangkap semua print() dari kode
pipeline (itu isi utama log Suba), tapi TIDAK menangkap output mentah
subprocess di level file-descriptor (mis. stderr ffmpeg bila diwariskan
ke terminal). Itu batasan yang diterima.

Hentikan perekaman bila perlu: panggil stop_debug_log().
"""
import os
import re
import sys
import time

_LOG_PATH = None

# Pola ANSI CSI (warna colorlog RapidOCR, bar rich, dsb.): ESC [ ... huruf.
# Di-strip dari teks SEBELUM ditulis ke file log supaya log-colab.txt plain
# text murni (2026-11-30, log bersih) — teks asli tetap diteruskan ke
# tampilan notebook apa adanya. Pola diterapkan per write() (satu baris
# utuh dari print); sekuens yang terbelah antar write sangat jarang dan
# risikonya cuma sisa fragmen, bukan kehilangan isi.
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def _strip_ansi(s):
    return _ANSI_RE.sub("", s)


def dlog(msg):
    """Tulis satu baris detail ke file log SAJA (tanpa tampil di notebook).

    Dipakai cell stage untuk log per-item (per episode/chunk/rung) supaya
    output notebook hanya berisi bar tqdm + satu ringkasan per stage,
    sementara detail tetap terbaca di file log untuk debug. Menulis
    langsung ke handle file yang sama dengan tee (bukan lewat print dan
    bukan lewat stdout) — jadi tidak masuk tampilan notebook dan tidak
    merusak bar tqdm. Isi baris sama persis seperti print lama (format
    "[stage] ..."), hanya medianya yang berubah. Fail-soft: kalau tee
    tidak aktif (cell ini belum jalan / Drive belum di-mount), tidak
    crash dan tidak spam — barisnya dibuang diam-diam.
    """
    try:
        _logf = getattr(sys.stdout, "_log", None)
        if _logf is None:
            return
        _logf.write(_strip_ansi(str(msg)) + "\n")
        _logf.flush()
    except Exception:
        pass


class _TeeWriter:
    """Tulis ke stream asli + file log (flush tiap baris).

    File log menerima versi tanpa ANSI; stream (tampilan notebook) menerima
    teks asli."""

    def __init__(self, stream, log_file):
        object.__setattr__(self, "_stream", stream)
        object.__setattr__(self, "_log", log_file)
        object.__setattr__(self, "_suba_debug_tee", True)

    def write(self, s):
        self._stream.write(s)
        try:
            self._log.write(_strip_ansi(s))
            self._log.flush()
        except Exception:
            pass
        return len(s)

    def flush(self):
        try:
            self._stream.flush()
        except Exception:
            pass
        try:
            self._log.flush()
        except Exception:
            pass

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_stream"), name)


def _install_debug_log():
    """Pasang tee stdout/stderr -> log-colab.txt. Return path log / None."""
    global _LOG_PATH
    if getattr(sys.stdout, "_suba_debug_tee", False):
        _p = getattr(getattr(sys.stdout, "_log", None), "name", None) or _LOG_PATH
        print(f"[debug-log] sudah aktif, log: {_p}", flush=True)
        return _p
    base = globals().get("BASE_OUT_DIR")
    if not base:
        print("[debug-log] PERINGATAN: BASE_OUT_DIR tidak ada di sesi ini "
              "(jalankan cell config dulu) — logging dimatikan, pipeline "
              "lanjut normal", flush=True)
        return None
    path = os.path.join(base, "log-colab.txt")
    try:
        os.makedirs(base, exist_ok=True)
        logf = open(path, "a", encoding="utf-8")
        logf.write(f"\n===== sesi debug-log "
                   f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')} =====\n")
        logf.flush()
    except Exception as e:
        print(f"[debug-log] PERINGATAN: tidak bisa menulis {path} ({e}) — "
              "logging dimatikan, pipeline lanjut normal", flush=True)
        return None
    _LOG_PATH = path
    sys.stdout = _TeeWriter(sys.stdout, logf)
    sys.stderr = _TeeWriter(sys.stderr, logf)
    print(f"[debug-log] aktif, semua output direkam ke {path}", flush=True)
    return path


def stop_debug_log():
    """Hentikan perekaman: kembalikan stdout/stderr asli, tutup file log."""
    global _LOG_PATH
    logf = None
    for _name in ("stdout", "stderr"):
        _s = getattr(sys, _name)
        if getattr(_s, "_suba_debug_tee", False):
            try:
                if logf is None:
                    logf = _s._log
                setattr(sys, _name, _s._stream)
            except Exception:
                pass
    if logf is not None:
        try:
            logf.write("===== debug-log berhenti =====\n")
            logf.flush()
            logf.close()
        except Exception:
            pass
        _p = getattr(logf, "name", None) or _LOG_PATH
        print(f"[debug-log] berhenti, log tersimpan di {_p}", flush=True)
    else:
        print("[debug-log] tidak aktif", flush=True)
    _LOG_PATH = None


try:
    _install_debug_log()
except Exception as _e:  # fail-soft: cell ini tidak boleh menggagalkan pipeline
    print(f"[debug-log] PERINGATAN: gagal pasang logging ({_e}) — lanjut tanpa log",
          flush=True)
