import re

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
MAX_CHARS_PER_LINE = 42
MIN_DUR = 0.2
MAX_DUR = 7.0


def has_mandarin(text):
    return bool(text and _CJK_RE.search(text))


def _wrap_text(text, max_len=MAX_CHARS_PER_LINE):
    """Bungkus teks di batas kata jadi baris-baris <= max_len karakter."""
    text = (text or "").strip()
    if not text:
        return []
    lines, cur = [], ""
    for word in text.replace("\n", " ").split(" "):
        if not word:
            continue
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
    return lines


def _is_credit_line(text):
    """Kartu kredit (mis. '字幕by索兰娅') bukan dialog — buang."""
    return "字幕by" in (text or "").lower().replace(" ", "")


def _wrap_field(text, max_len=MAX_CHARS_PER_LINE):
    """Bungkus teks kalau ada baris > max_len; teks rapi dibiarkan (idempoten)."""
    txt = (text or "").strip()
    if not txt:
        return txt, False
    lines = txt.split("\n")
    if len(lines) <= 2 and all(len(l) <= max_len for l in lines):
        return txt, False
    return "\n".join(_wrap_text(txt, max_len)), True


def _split_segment(s):
    """Pecah segmen dengan text_id > 2 baris jadi potongan maks 2 baris."""
    lines = [l for l in (s.get("text_id") or "").split("\n") if l.strip()]
    if len(lines) <= 2:
        return [s]
    groups = [lines[i:i + 2] for i in range(0, len(lines), 2)]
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
                      "text_zh": (s.get("text_zh") or "") if i == 0 else ""})
        t += d
        left_dur -= d
        left_w -= w
    return parts


def normalize_segments(segs):
    """Rapikan segmen supaya lolos validator. Return (segs_baru, stats).

    Aturan:
    1. Pemecahan dipandu hanya oleh text_id (yang dirender).
    2. Pecah berulang sampai tiap potongan maksimal 2 baris.
    3. Durasi dibagi sebanding jumlah karakter, tiap potongan minimal MIN_DUR.
    4. text_zh hanya di potongan pertama; potongan lain text_zh = "".
    5. Idempoten: memanggil dua kali memberi hasil yang sama.
    """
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
            txt, wrapped = _wrap_field(s.get(key))
            s[key] = txt
            if wrapped:
                stats["wrapped"] += 1
        parts = _split_segment(s)
        stats["split"] += len(parts) - 1
        out.extend(parts)
    fixed = []
    for i, s in enumerate(out):
        start = float(s["start"])
        end = float(s["end"])
        if i + 1 < len(out):
            nxt = float(out[i + 1]["start"])
            if end > nxt - 0.04:
                s = dict(s)
                s["end"] = round(nxt - 0.04, 3)
                end = float(s["end"])
                stats["trimmed"] += 1
        if end - start < MIN_DUR:
            stats["dropped"] += 1
            continue
        if end - start > MAX_DUR:
            s = dict(s)
            s["end"] = round(start + MAX_DUR, 3)
            stats["trimmed"] += 1
        fixed.append(s)
    return fixed, stats


def validate_segments(segs, check_id=True):
    """Return list error (string). Kosong = lolos."""
    errors = []
    prev_end = None
    for idx, s in enumerate(segs):
        start = float(s.get("start", 0.0))
        end = float(s.get("end", 0.0))
        if not end > start:
            errors.append(f"segmen {idx}: end ({end}) tidak lebih besar dari start ({start})")
            continue
        if prev_end is not None and start < prev_end - 0.001:
            errors.append(f"segmen {idx}: overlap / tidak monoton (start {start} < prev end {prev_end})")
        prev_end = max(prev_end or 0.0, end)
        dur = end - start
        if dur < MIN_DUR - 1e-6 or dur > MAX_DUR:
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
    """Kumpulkan segmen yang text_zh-nya tidak berisi karakter Mandarin (C11)."""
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

