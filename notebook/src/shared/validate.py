import re

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
MAX_CHARS_PER_LINE = 42
MIN_DUR = 0.2
MAX_DUR = 7.0
MAX_DUR_NAMECARD = 10.0
_TRACK_ORDER = {"dialog": 0, "secondary": 1, "namecard": 2}


def has_mandarin(text):
    return bool(text and _CJK_RE.search(text))


def _wrap_text(text, max_len=MAX_CHARS_PER_LINE):
    text = (text or "").strip()
    if not text:
        return []
    words = [w for w in text.replace("\n", " ").split(" ") if w]
    lines, cur = [], ""
    for word in words:
        while len(word) > max_len:
            if cur:
                lines.append(cur)
                cur = ""
            lines.append(word[:max_len])
            word = word[max_len:]
        cand = (cur + " " + word).strip() if cur else word
        if len(cand) <= max_len:
            cur = cand
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    if len(lines) == 2 and len(words) >= 2 and all(len(w) <= max_len for w in words):
        best = None
        for k in range(1, len(words)):
            l1 = " ".join(words[:k])
            l2 = " ".join(words[k:])
            if len(l1) <= max_len and len(l2) <= max_len:
                score = (abs(len(l1) - len(l2)), len(l1) < len(l2), k)
                if best is None or score < best[0]:
                    best = (score, [l1, l2])
        if best is not None:
            return best[1]
    return lines


def _is_credit_line(text):
    return "字幕by" in (text or "").lower().replace(" ", "")


_ZH_BREAK_CHARS = set("，。！？；：、…—）)】》”’ ")


def _join_zh_lines(text):
    raw_lines = [l.strip() for l in (text or "").split("\n") if l.strip()]
    if not raw_lines:
        return ""
    out = raw_lines[0]
    for nxt in raw_lines[1:]:
        if out and nxt and ord(out[-1]) < 128 and ord(nxt[0]) < 128 and not out[-1].isspace() and not nxt[0].isspace():
            out += " " + nxt
        else:
            out += nxt
    return out


def _pick_zh_split(text, start, end):
    """Find a clean CJK punctuation/space split index in [start, end], closest to midpoint."""
    mid = (start + end) // 2
    best = None
    for idx in range(start, end + 1):
        if idx <= 0 or idx >= len(text):
            continue
        if text[idx - 1] in _ZH_BREAK_CHARS:
            dist = abs(idx - mid)
            if best is None or dist < best[0]:
                best = (dist, idx)
    return best[1] if best is not None else mid


def _wrap_text_zh(text, max_len=MAX_CHARS_PER_LINE):
    joined = _join_zh_lines(text)
    if not joined:
        return []
    if len(joined) <= max_len:
        return [joined]
    if len(joined) <= 2 * max_len:
        lo = max(1, len(joined) - max_len)
        hi = min(len(joined) - 1, max_len)
        sp = _pick_zh_split(joined, lo, hi)
        l1 = joined[:sp].strip()
        l2 = joined[sp:].strip()
        if l1 and l2 and len(l1) <= max_len and len(l2) <= max_len:
            return [l1, l2]
    lines = []
    pos = 0
    n = len(joined)
    while pos < n:
        if n - pos <= max_len:
            tail = joined[pos:].strip()
            if tail:
                lines.append(tail)
            break
        lo = pos + max(1, max_len // 2)
        hi = pos + max_len
        sp = _pick_zh_split(joined, lo, hi)
        chunk = joined[pos:sp].strip()
        if not chunk:
            sp = hi
            chunk = joined[pos:sp].strip()
        if chunk:
            lines.append(chunk)
        pos = sp
        while pos < n and joined[pos].isspace():
            pos += 1
    return lines


def _compact_zh_two_lines(text, max_len=MAX_CHARS_PER_LINE):
    lines = _wrap_text_zh(text, max_len)
    if len(lines) <= 2:
        return "\n".join(lines), len(lines) != len((text or "").strip().split("\n"))
    joined = _join_zh_lines(text)
    keep = max(1, 2 * max_len - 1)
    compacted = joined[:keep].rstrip() + "…"
    wrapped = _wrap_text_zh(compacted, max_len)
    if len(wrapped) > 2:
        l1 = compacted[:max_len]
        l2 = compacted[max_len:max_len * 2]
        wrapped = [l1, l2]
    return "\n".join(wrapped), True


def _wrap_field(text, max_len=MAX_CHARS_PER_LINE, is_zh=False):
    txt = (text or "").strip()
    if not txt:
        return txt, False
    lines = txt.split("\n")
    if len(lines) <= 2 and all(len(l) <= max_len for l in lines):
        return txt, False
    wrapped = _wrap_text_zh(txt, max_len) if is_zh else _wrap_text(txt, max_len)
    return "\n".join(wrapped), True


def _distribute_zh_for_parts(zh_text, num_parts, max_len=MAX_CHARS_PER_LINE):
    raw_lines = [l.strip() for l in (zh_text or "").split("\n") if l.strip()]
    if not raw_lines or num_parts <= 0:
        return [""] * max(0, num_parts)
    if num_parts == 1:
        compacted, _ = _compact_zh_two_lines(zh_text, max_len)
        return [compacted]
    if len(raw_lines) >= num_parts:
        out = []
        total = len(raw_lines)
        for i in range(num_parts):
            a = (i * total) // num_parts
            b = ((i + 1) * total) // num_parts
            chunk = "\n".join(raw_lines[a:b])
            compacted, _ = _compact_zh_two_lines(chunk, max_len)
            out.append(compacted)
        return out
    joined = _join_zh_lines(zh_text)
    if len(joined) <= 2 * max_len:
        compacted, _ = _compact_zh_two_lines(joined, max_len)
        return [compacted] + [""] * (num_parts - 1)
    out = []
    n = len(joined)
    for i in range(num_parts):
        a = (i * n) // num_parts
        b = ((i + 1) * n) // num_parts
        chunk = joined[a:b].strip()
        compacted, _ = _compact_zh_two_lines(chunk, max_len)
        out.append(compacted)
    return out


def _split_segment(s):
    lines = [l for l in (s.get("text_id") or "").split("\n") if l.strip()]
    if len(lines) <= 2:
        zh_txt = (s.get("text_zh") or "").strip()
        if zh_txt:
            zh_lines = zh_txt.split("\n")
            if len(zh_lines) > 2 or any(len(l) > MAX_CHARS_PER_LINE for l in zh_lines):
                compacted, _ = _compact_zh_two_lines(zh_txt, MAX_CHARS_PER_LINE)
                return [{**s, "text_zh": compacted}]
        return [s]
    groups = [lines[i:i + 2] for i in range(0, len(lines), 2)]
    zh_parts = _distribute_zh_for_parts(s.get("text_zh") or "", len(groups), MAX_CHARS_PER_LINE)
    start, end = float(s["start"]), float(s["end"])
    left_dur = end - start
    left_w = sum(len("".join(g)) or 1 for g in groups)
    parts, t = [], start
    for i, g in enumerate(groups):
        w = len("".join(g)) or 1
        if i == len(groups) - 1:
            d = left_dur
        else:
            d = left_dur * w / left_w
            d = max(d, MIN_DUR)
            d = min(d, left_dur - MIN_DUR * (len(groups) - i - 1))
        d = max(d, 0.0)
        parts.append({**s, "start": round(t, 3), "end": round(t + d, 3),
                      "text_id": "\n".join(g),
                      "text_zh": zh_parts[i]})
        t += d
        left_dur -= d
        left_w -= w
    return parts


def normalize_segments(segs):
    stats = {"trimmed": 0, "dropped": 0, "wrapped": 0, "split": 0}
    ordered = sorted(segs, key=lambda s: (float(s.get("start", 0.0)),
                                          float(s.get("end", 0.0))))
    out = []
    for s in ordered:
        s = dict(s)
        start = float(s.get("start", 0.0))
        end = float(s.get("end", 0.0))
        if _is_credit_line(s.get("text_zh") or "") or s.get("drop"):
            stats["dropped"] += 1
            continue
        if not end > start:
            stats["dropped"] += 1
            continue
        for key in ("text_zh", "text_id"):
            txt, wrapped = _wrap_field(s.get(key), is_zh=(key == "text_zh"))
            s[key] = txt
            if wrapped:
                stats["wrapped"] += 1
        parts = _split_segment(s)
        if len(parts) == 1 and parts[0].get("text_zh") != s.get("text_zh"):
            stats["wrapped"] += 1
        stats["split"] += len(parts) - 1
        out.extend(parts)
    by_track = {}
    for s in out:
        tr = s.get("track") or "dialog"
        by_track.setdefault(tr, []).append(s)

    fixed = []
    for tr, grp in by_track.items():
        grp.sort(key=lambda x: (float(x["start"]), float(x["end"])))
        max_dur = MAX_DUR_NAMECARD if tr == "namecard" else MAX_DUR
        for i, s in enumerate(grp):
            start = float(s["start"])
            end = float(s["end"])
            if i + 1 < len(grp):
                nxt = float(grp[i + 1]["start"])
                if end > nxt - 0.04 + 1e-6:
                    s = dict(s)
                    s["end"] = round(nxt - 0.04, 3)
                    end = float(s["end"])
                    stats["trimmed"] += 1
            if end - start < MIN_DUR - 1e-6:
                stats["dropped"] += 1
                continue
            if end - start > max_dur + 1e-6:
                s = dict(s)
                s["end"] = round(start + max_dur, 3)
                stats["trimmed"] += 1
            fixed.append(s)
    fixed.sort(key=lambda s: (float(s["start"]), float(s["end"]),
                              _TRACK_ORDER.get(s.get("track") or "dialog", 9)))
    return fixed, stats


def validate_segments(segs, check_id=True):
    errors = []
    prev_end_by_track = {}
    for idx, s in enumerate(segs):
        start = float(s.get("start", 0.0))
        end = float(s.get("end", 0.0))
        if not end > start:
            errors.append(f"segmen {idx}: end ({end}) tidak lebih besar dari start ({start})")
            continue
        track = s.get("track") or "dialog"
        prev_end = prev_end_by_track.get(track)
        if prev_end is not None and start < prev_end - 0.001:
            errors.append(f"segmen {idx} ({track}): overlap / tidak monoton (start {start} < prev end {prev_end})")
        prev_end_by_track[track] = max(prev_end or 0.0, end)
        dur = end - start
        max_dur = MAX_DUR_NAMECARD if track == "namecard" else MAX_DUR
        if dur < MIN_DUR - 1e-6 or dur > max_dur + 1e-6:
            errors.append(f"segmen {idx}: durasi {dur:.2f}s di luar batas wajar")
        for key in ("text_zh", "text_id"):
            txt = (s.get(key) or "").strip()
            if not txt:
                continue
            lines = txt.split("\n")
            if len(lines) > 2:
                errors.append(f"segmen {idx} ({key}): {len(lines)} baris, maks 2")
            for line in lines:
                if len(line) > MAX_CHARS_PER_LINE:
                    errors.append(f"segmen {idx} ({key}): baris {len(line)} karakter, maks {MAX_CHARS_PER_LINE}")
        if check_id:
            txt_id = (s.get("text_id") or "").strip()
            zh = (s.get("text_zh") or "").strip()
            if zh and not txt_id:
                errors.append(f"segmen {idx}: belum diterjemah (text_id kosong)")
            elif txt_id and has_mandarin(txt_id):
                errors.append(f"segmen {idx}: SRT ID masih berisi Mandarin")
    return errors


def collect_non_mandarin(segs):
    out = []
    for s in segs:
        zh = (s.get("text_zh") or "").strip()
        if zh and not has_mandarin(zh):
            out.append({"start": s.get("start"), "end": s.get("end"), "text_zh": zh})
    return out


def assert_valid_segments(segs, where=""):
    errors = validate_segments(segs)
    if errors:
        raise ValueError(f"validator SRT gagal {where}: " + "; ".join(errors[:10]))
    return True
