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


_WIN_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)


def sanitize_title_name(title, max_len=80):
    """Sanitize a drama title into a safe folder/file name across Windows and Drive."""
    s = str(title or "").strip()
    if not s:
        return ""
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", s)
    s = re.sub(r"\s+", " ", s).strip(" .-")
    if not s:
        return ""
    if max_len and len(s) > int(max_len):
        s = s[:int(max_len)].rstrip(" .-")
    if s.upper() in _WIN_RESERVED_NAMES:
        s = s + "_"
    return s


def resolve_series_title(ctx=None, drama_name=""):
    """Pick clean display title from Drama Context (title_id -> title_zh) or DRAMA_NAME."""
    if isinstance(ctx, dict):
        for key in ("title_id", "title_zh"):
            cand = sanitize_title_name(ctx.get(key))
            if cand:
                return cand
    return sanitize_title_name(drama_name)


def episode_number_prefix(stem, index=None):
    """Extract zero-padded episode number prefix (e.g. '001') from stem or 1-based index."""
    s = str(stem or "").strip()
    m = re.match(r"^0*(\d{1,4})(?:[_\-\s.]|$)", s)
    if not m:
        m = re.search(r"(?:ep|episode|e|第)\s*0*(\d{1,4})", s, re.IGNORECASE)
    if m:
        n = int(m.group(1))
    elif index is not None and int(index) > 0:
        n = int(index)
    else:
        return ""
    return f"{n:03d}" if n < 1000 else str(n)


def rendered_episode_filename(stem, title="", index=None):
    """Build per-episode hardsub output filename using series title when available."""
    clean = sanitize_title_name(title)
    if not clean:
        return f"{stem}_id_hardsub.mp4"
    ep_num = episode_number_prefix(stem, index=index)
    return f"{ep_num} - {clean}.mp4" if ep_num else f"{stem} - {clean}.mp4"


def rendered_softsub_filename(stem, title="", index=None):
    """Build per-episode softsub MKV output filename using series title when available."""
    clean = sanitize_title_name(title)
    if not clean:
        return f"{stem}_id_softsub.mkv"
    ep_num = episode_number_prefix(stem, index=index)
    return f"{ep_num} - {clean}.mkv" if ep_num else f"{stem} - {clean}.mkv"


def find_rendered_episode_path(hardsub_dir, stem, title="", index=None):
    """Locate existing non-empty rendered episode MP4 (new titled or legacy format)."""
    if not hardsub_dir or not os.path.isdir(hardsub_dir):
        return None
    cands = [
        os.path.join(hardsub_dir, rendered_episode_filename(stem, title=title, index=index)),
        os.path.join(hardsub_dir, f"{stem}_id_hardsub.mp4"),
    ]
    for p in cands:
        try:
            if os.path.isfile(p) and os.path.getsize(p) > 0:
                return p
        except OSError:
            pass
    ep_num = episode_number_prefix(stem, index=index)
    if ep_num:
        prefix = f"{ep_num} - "
        try:
            for fn in sorted(os.listdir(hardsub_dir)):
                if fn.startswith(prefix) and fn.lower().endswith(".mp4"):
                    full = os.path.join(hardsub_dir, fn)
                    if os.path.isfile(full) and os.path.getsize(full) > 0:
                        return full
        except OSError:
            pass
    return None


def merged_output_paths(merged_dir, title=""):
    """Build merged output paths (hardsub MP4, softsub MKV, SRT tracks, chapters)."""
    clean = sanitize_title_name(title)
    if not clean:
        return {
            "video": os.path.join(merged_dir, "merged_all_episodes_id_hardsub.mp4"),
            "video_mkv": os.path.join(merged_dir, "merged_all_episodes_id_softsub.mkv"),
            "srt_id": os.path.join(merged_dir, "merged_all_id.srt"),
            "srt_id_ocr": os.path.join(merged_dir, "merged_all_id_ocr.srt"),
            "srt_id_hybrid": os.path.join(merged_dir, "merged_all_id_hybrid.srt"),
            "srt_id_asr": os.path.join(merged_dir, "merged_all_id_asr.srt"),
            "srt_zh": os.path.join(merged_dir, "merged_all_zh.srt"),
            "chapters": os.path.join(merged_dir, "merged_chapter_timestamps.txt"),
        }
    return {
        "video": os.path.join(merged_dir, f"{clean} - Full ID Hardsub.mp4"),
        "video_mkv": os.path.join(merged_dir, f"{clean} - Full ID Softsub.mkv"),
        "srt_id": os.path.join(merged_dir, f"{clean} - Full ID.srt"),
        "srt_id_ocr": os.path.join(merged_dir, f"{clean} - Full ID (OCR).srt"),
        "srt_id_hybrid": os.path.join(merged_dir, f"{clean} - Full ID (OCR+ASR).srt"),
        "srt_id_asr": os.path.join(merged_dir, f"{clean} - Full ID (ASR).srt"),
        "srt_zh": os.path.join(merged_dir, f"{clean} - Full ZH.srt"),
        "chapters": os.path.join(merged_dir, f"{clean} - Chapters.txt"),
    }


def list_rendered_hardsub_videos(hardsub_dir, max_episodes=None):
    """List non-empty rendered episode MP4 files sorted in natural episode order."""
    files = list_files_by_suffix(hardsub_dir, (".mp4",))
    out = []
    for p in files:
        base = os.path.basename(p)
        if base.startswith(".") or ".tmp" in base.lower():
            continue
        out.append(p)
    return out[:max_episodes] if max_episodes is not None else out

