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
        clean = _strip_ansi(str(msg)) + "\n"
        if getattr(sys.stdout, "_suba_debug_tee", False):
            wfn = getattr(sys.stdout, "_write_log_only", None)
            if callable(wfn):
                wfn(clean)
                return
        _logf = getattr(sys.stdout, "_log", None)
        if _logf is None:
            return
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

    def __init__(self, stream, log_file=None, flush_interval=0.0, log_path=None, state=None):
        object.__setattr__(self, "_stream", stream)
        if state is None:
            state = {
                "file": log_file,
                "path": log_path or getattr(log_file, "name", None),
                "dirty_bytes": 0,
                "last_flush": time.monotonic(),
            }
        object.__setattr__(self, "_state", state)
        object.__setattr__(self, "_suba_debug_tee", True)
        object.__setattr__(self, "_flush_interval", float(flush_interval or 0.0))

    @property
    def _log(self):
        return object.__getattribute__(self, "_state").get("file")

    @property
    def _log_path(self):
        return object.__getattribute__(self, "_state").get("path")

    @property
    def _dirty_bytes(self):
        return int(object.__getattribute__(self, "_state").get("dirty_bytes", 0))

    @property
    def _last_flush(self):
        return float(object.__getattribute__(self, "_state").get("last_flush", 0.0))

    def _ensure_log_open(self):
        st = object.__getattribute__(self, "_state")
        logf = st.get("file")
        if logf is not None:
            return logf
        path = st.get("path")
        if not path:
            return None
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        logf = open(path, "a", encoding="utf-8")
        logf.write(f"\n===== sesi debug-log {time.strftime('%Y-%m-%d %H:%M:%S %Z')} =====\n")
        logf.flush()
        st["file"] = logf
        st["dirty_bytes"] = 0
        st["last_flush"] = time.monotonic()
        return logf

    def _write_log_only(self, clean):
        st = object.__getattribute__(self, "_state")
        with _LOG_LOCK:
            if st.get("file") is None and not clean.strip():
                return
            logf = self._ensure_log_open()
            if logf is None:
                return
            logf.write(clean)
            fi = object.__getattribute__(self, "_flush_interval")
            if fi <= 0.0:
                logf.flush()
            else:
                db = int(st.get("dirty_bytes", 0)) + len(clean)
                now = time.monotonic()
                lf = float(st.get("last_flush", 0.0))
                if db >= 8192 or (now - lf) >= fi:
                    logf.flush()
                    st["dirty_bytes"] = 0
                    st["last_flush"] = now
                else:
                    st["dirty_bytes"] = db

    def write(self, s):
        self._stream.write(s)
        try:
            self._write_log_only(_strip_ansi(s))
        except Exception:
            pass
        return len(s)

    def flush(self):
        try:
            self._stream.flush()
        except Exception:
            pass
        try:
            st = object.__getattribute__(self, "_state")
            with _LOG_LOCK:
                logf = st.get("file")
                if logf is not None:
                    logf.flush()
                    st["dirty_bytes"] = 0
                    st["last_flush"] = time.monotonic()
        except Exception:
            pass

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_stream"), name)


def _install_debug_log(lazy=False, announce=None):
    if announce is None:
        announce = not (os.environ.get("SUBA_CLI_MODE") == "1" and os.environ.get("SUBA_VERBOSE") != "1")
    global _LOG_PATH
    base = globals().get("BASE_OUT_DIR")
    if getattr(sys.stdout, "_suba_debug_tee", False):
        _p = (
            getattr(sys.stdout, "_log_path", None)
            or getattr(getattr(sys.stdout, "_log", None), "name", None)
            or _LOG_PATH
        )
        if base and _p:
            _target = os.path.abspath(os.path.join(base, "log-colab.txt"))
            if os.path.abspath(_p) != _target:
                stop_debug_log(quiet=not announce)
            else:
                if announce:
                    print(f"[debug-log] sudah aktif, log: {_p}", flush=True)
                return _p
        else:
            if announce:
                print(f"[debug-log] sudah aktif, log: {_p}", flush=True)
            return _p
    if not base:
        if announce:
            print("[debug-log] PERINGATAN: BASE_OUT_DIR tidak ada di sesi ini "
                  "(jalankan cell config dulu) — logging dimatikan, pipeline "
                  "lanjut normal", flush=True)
        return None
    path = os.path.join(base, "log-colab.txt")
    logf = None
    if not lazy:
        try:
            os.makedirs(base, exist_ok=True)
            logf = open(path, "a", encoding="utf-8")
            logf.write(f"\n===== sesi debug-log "
                       f"{time.strftime('%Y-%m-%d %H:%M:%S %Z')} =====\n")
            logf.flush()
        except Exception as e:
            if announce:
                print(f"[debug-log] PERINGATAN: tidak bisa menulis {path} ({e}) — "
                      "logging dimatikan, pipeline lanjut normal", flush=True)
            return None
    _LOG_PATH = path
    _fi = 2.0 if os.path.abspath(path).replace("\\", "/").startswith("/content/drive/") else 0.0
    _state = {"file": logf, "path": path, "dirty_bytes": 0, "last_flush": time.monotonic()}
    sys.stdout = _TeeWriter(sys.stdout, logf, flush_interval=_fi, log_path=path, state=_state)
    sys.stderr = _TeeWriter(sys.stderr, logf, flush_interval=_fi, log_path=path, state=_state)
    global _ATEXIT_REGISTERED
    if not _ATEXIT_REGISTERED:
        atexit.register(stop_debug_log)
        _ATEXIT_REGISTERED = True
    if announce and not lazy:
        print(f"[debug-log] aktif, semua output direkam ke {path}", flush=True)
    return path


def stop_debug_log(quiet=False):
    global _LOG_PATH
    logf = None
    had_tee = False
    for _name in ("stdout", "stderr"):
        _s = getattr(sys, _name)
        if getattr(_s, "_suba_debug_tee", False):
            had_tee = True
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
        if not quiet:
            print(f"[debug-log] berhenti, log tersimpan di {_p}", flush=True)
    elif not had_tee and not quiet:
        print("[debug-log] tidak aktif", flush=True)
    _LOG_PATH = None


try:
    _install_debug_log()
except Exception as _e:
    print(f"[debug-log] PERINGATAN: gagal pasang logging ({_e}) — lanjut tanpa log",
          flush=True)
