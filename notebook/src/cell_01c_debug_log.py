import os
import re
import sys
import threading
import time

_LOG_PATH = None
_LOG_LOCK = threading.Lock()

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def _strip_ansi(s):
    return _ANSI_RE.sub("", s)


def dlog(msg):
    try:
        _logf = getattr(sys.stdout, "_log", None)
        if _logf is None:
            return
        with _LOG_LOCK:
            _logf.write(_strip_ansi(str(msg)) + "\n")
            _logf.flush()
    except Exception:
        pass


class _TeeWriter:

    def __init__(self, stream, log_file):
        object.__setattr__(self, "_stream", stream)
        object.__setattr__(self, "_log", log_file)
        object.__setattr__(self, "_suba_debug_tee", True)

    def write(self, s):
        self._stream.write(s)
        try:
            with _LOG_LOCK:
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
    global _LOG_PATH
    base = globals().get("BASE_OUT_DIR")
    if getattr(sys.stdout, "_suba_debug_tee", False):
        _p = getattr(getattr(sys.stdout, "_log", None), "name", None) or _LOG_PATH
        if base and _p:
            _target = os.path.abspath(os.path.join(base, "log-colab.txt"))
            if os.path.abspath(_p) != _target:
                stop_debug_log()
            else:
                print(f"[debug-log] sudah aktif, log: {_p}", flush=True)
                return _p
        else:
            print(f"[debug-log] sudah aktif, log: {_p}", flush=True)
            return _p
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
except Exception as _e:
    print(f"[debug-log] PERINGATAN: gagal pasang logging ({_e}) — lanjut tanpa log",
          flush=True)
