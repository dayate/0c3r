import json
import os
import re


def natural_key(path):
    name = os.path.basename(path).lower()
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def fmt_srt_time(t):
    t = max(0.0, float(t))
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")


def write_srt(segs, path, key="text_id"):
    with open(path, "w", encoding="utf-8") as f:
        idx = 0
        for seg in segs:
            txt = (seg.get(key) or "").strip()
            if not txt:
                continue
            idx += 1
            f.write(f"{idx}\n{fmt_srt_time(seg['start'])} --> {fmt_srt_time(seg['end'])}\n{txt}\n\n")


def write_json_atomic(path, payload):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)

