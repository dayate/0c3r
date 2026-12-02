import json
import os
import re

VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".mov", ".avi", ".ts", ".m4v", ".flv")


def resolve_existing_path(path):
    if not path:
        return path
    if os.name == "nt" and path.startswith("/") and not path.startswith("//"):
        return path
    tail = []
    cur = path
    while True:
        if os.path.isdir(cur):
            break
        parent, name = os.path.split(cur)
        if not name or parent == cur:
            if not os.path.isabs(path) and tail:
                cur = ""
                break
            return path
        tail.append(name)
        cur = parent
    if not tail:
        anc_parts = []
        p_cur = cur
        while True:
            parent, name = os.path.split(p_cur)
            if not name or parent == p_cur:
                break
            anc_parts.append(name)
            p_cur = parent
        res = p_cur
        for part in reversed(anc_parts):
            try:
                entries = os.listdir(res or ".")
            except OSError:
                res = os.path.join(res, part)
                continue
            if part in entries:
                res = os.path.join(res, part)
            else:
                hit = next((e for e in entries if e.lower() == part.lower()), None)
                res = os.path.join(res, hit if hit else part)
        return res
    res = cur
    matched_any = bool(cur and cur not in ("/", "\\"))
    for part in reversed(tail):
        try:
            entries = os.listdir(res or ".")
        except OSError:
            if not matched_any:
                return path
            res = os.path.join(res, part)
            continue
        if part in entries:
            matched_any = True
            res = os.path.join(res, part)
        else:
            hit = next((e for e in entries if e.lower() == part.lower()), None)
            if hit:
                matched_any = True
                res = os.path.join(res, hit)
            elif not matched_any:
                return path
            else:
                res = os.path.join(res, part)
    return res


def natural_key(path):
    name = os.path.basename(path).lower()
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def list_files_by_suffix(directory, suffixes, recursive_depth=0):
    directory = resolve_existing_path(directory)
    if not directory or not os.path.isdir(directory):
        return []
    try:
        entries = os.listdir(directory)
    except OSError:
        return []
    sfx = tuple(s.lower() for s in suffixes)
    found, subdirs = [], []
    for name in entries:
        if name.startswith("."):
            continue
        full = os.path.join(directory, name)
        if os.path.isfile(full) and name.lower().endswith(sfx):
            found.append(full)
        elif os.path.isdir(full):
            subdirs.append(full)
    if not found and recursive_depth > 0:
        for sub in sorted(subdirs, key=natural_key):
            found.extend(list_files_by_suffix(sub, sfx, recursive_depth - 1))
    found.sort(key=natural_key)
    return found


def list_episode_videos(directory, max_episodes=None):
    if max_episodes == 0:
        return []
    vids = list_files_by_suffix(directory, VIDEO_EXTS, recursive_depth=1)
    return vids[:max_episodes] if max_episodes is not None else vids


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
