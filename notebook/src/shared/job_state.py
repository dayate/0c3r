import glob
import os
import threading

VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".mov", ".avi")


def sanitize_no_proxy():
    """Buang entri IPv6 di NO_PROXY agar httpx/gradio tidak gagal parsing URL."""
    for key in ("NO_PROXY", "no_proxy"):
        val = os.environ.get(key)
        if not val:
            continue
        kept = []
        for part in val.split(","):
            part = part.strip()
            if not part:
                continue
            pieces = part.split(":")
            if len(pieces) > 2:
                continue
            if len(pieces) == 2 and not pieces[1].isdigit():
                continue
            kept.append(part)
        os.environ[key] = ",".join(kept)


def list_video_files(directory):
    """Daftar nama file video terurut di directory."""
    try:
        paths = [p for p in glob.glob(os.path.join(directory, "*"))
                 if p.lower().endswith(VIDEO_EXTS)]
    except Exception:
        return []
    paths.sort(key=lambda p: os.path.basename(p).lower())
    return [os.path.basename(p) for p in paths]


class JobState:
    """State machine thread-safe untuk memantau status job GUI Gradio (F7)."""

    def __init__(self, initial_message="Belum ada job. Pilih episode lalu tekan Run."):
        self._lock = threading.Lock()
        self._data = {
            "running": False,
            "stage": "idle",
            "message": initial_message,
            "log_tail": "",
            "error": None,
            "done": False,
            "episode": None,
            "srt": None,
            "mp4": None,
            "finished": [],
        }

    def try_start(self, **kw):
        """Klaim job secara atomik; return False kalau sudah berjalan (cegah double-click race)."""
        with self._lock:
            if self._data.get("running"):
                return False
            self._data["running"] = True
            self._data.update(kw)
            return True

    def update(self, **kw):
        with self._lock:
            self._data.update(kw)

    def snapshot(self):
        with self._lock:
            snap = dict(self._data)
            snap["finished"] = list(self._data.get("finished") or [])
            return snap

