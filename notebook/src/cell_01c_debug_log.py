import atexit
import os
import re
import sys
import threading
import time

_LOG_PATH = None
_LOG_LOCK = threading.Lock()
_ATEXIT_REGISTERED = False

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def _strip_ansi(s):
    return _ANSI_RE.sub("", s)


def dlog(msg):
    try:
        _logf = getattr(sys.stdout, "_log", None)
        if _logf is None:
            return
        clean = _strip_ansi(str(msg)) + "\n"
        with _LOG_LOCK:
            _logf.write(clean)
            _fi = float(getattr(sys.stdout, "_flush_interval", 0.0) or 0.0)
            if _fi <= 0.0:
                _logf.flush()
            else:
                _db = int(getattr(sys.stdout, "_dirty_bytes", 0)) + len(clean)
                _now = time.monotonic()
                _lf = float(getattr(sys.stdout, "_last_flush", 0.0))
                if _db >= 8192 or (_now - _lf) >= _fi:
                    _logf.flush()
                    object.__setattr__(sys.stdout, "_dirty_bytes", 0)
                    object.__setattr__(sys.stdout, "_last_flush", _now)
                else:
                    object.__setattr__(sys.stdout, "_dirty_bytes", _db)
    except Exception:
        pass


class _TeeWriter:

    def __init__(self, stream, log_file, flush_interval=0.0):
        object.__setattr__(self, "_stream", stream)
        object.__setattr__(self, "_log", log_file)
        object.__setattr__(self, "_suba_debug_tee", True)
        object.__setattr__(self, "_flush_interval", float(flush_interval or 0.0))
        object.__setattr__(self, "_last_flush", time.monotonic())
        object.__setattr__(self, "_dirty_bytes", 0)

    def write(self, s):
        self._stream.write(s)
        try:
            clean = _strip_ansi(s)
            with _LOG_LOCK:
                self._log.write(clean)
                fi = object.__getattribute__(self, "_flush_interval")
                if fi <= 0.0:
                    self._log.flush()
                else:
                    db = object.__getattribute__(self, "_dirty_bytes") + len(clean)
                    now = time.monotonic()
                    lf = object.__getattribute__(self, "_last_flush")
                    if db >= 8192 or (now - lf) >= fi:
                        self._log.flush()
                        object.__setattr__(self, "_dirty_bytes", 0)
                        object.__setattr__(self, "_last_flush", now)
                    else:
                        object.__setattr__(self, "_dirty_bytes", db)
        except Exception:
            pass
        return len(s)

    def flush(self):
        try:
            self._stream.flush()
        except Exception:
            pass
        try:
            with _LOG_LOCK:
                self._log.flush()
                object.__setattr__(self, "_dirty_bytes", 0)
                object.__setattr__(self, "_last_flush", time.monotonic())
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
    _fi = 2.0 if os.path.abspath(path).replace("\\", "/").startswith("/content/drive/") else 0.0
    sys.stdout = _TeeWriter(sys.stdout, logf, flush_interval=_fi)
    sys.stderr = _TeeWriter(sys.stderr, logf, flush_interval=_fi)
    global _ATEXIT_REGISTERED
    if not _ATEXIT_REGISTERED:
        atexit.register(stop_debug_log)
        _ATEXIT_REGISTERED = True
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
