import os
import threading

VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".mov", ".avi", ".ts", ".m4v", ".flv")


def sanitize_no_proxy():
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
    fn = globals().get("resolve_existing_path")
    if callable(fn):
        directory = fn(directory)
    try:
        entries = os.listdir(directory)
    except Exception:
        return []
    names = [
        name for name in entries
        if not name.startswith(".")
        and name.lower().endswith(VIDEO_EXTS)
        and os.path.isfile(os.path.join(directory, name))
    ]
    if not names:
        for sub in sorted(entries, key=lambda n: n.lower()):
            if sub.startswith("."):
                continue
            sub_dir = os.path.join(directory, sub)
            if not os.path.isdir(sub_dir):
                continue
            try:
                for sub_name in os.listdir(sub_dir):
                    if (not sub_name.startswith(".")
                            and sub_name.lower().endswith(VIDEO_EXTS)
                            and os.path.isfile(os.path.join(sub_dir, sub_name))):
                        names.append(os.path.join(sub, sub_name))
            except Exception:
                continue
    names.sort(key=lambda n: n.lower())
    return names


class JobState:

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
