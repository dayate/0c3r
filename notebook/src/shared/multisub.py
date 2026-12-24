import re
from collections import Counter

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_TRACK_ORDER = {"dialog": 0, "secondary": 1, "namecard": 2}
_PHONE_UI_WORDS = {"拒绝", "提醒我", "接听", "取消", "确定", "返回", "发送"}
_DROP_TEXT_RE = re.compile(
    r"^(?:[\(\[]\s*)?(?:drop|teks tidak jelas(?:/rusak)?|tidak terbaca|noise|tidak dapat diterjemahkan(?:\s+karena\s+[^\]\)]+)?)\s*(?:[\)\]])?$",
    re.IGNORECASE,
)
_LLM_META_RE = re.compile(
    r"^\s*(?:[\(\[]\s*)?(?:"
    r"berikut\s+(?:adalah\s+)?terjemahan|"
    r"terjemahan\s+dari\s+baris|"
    r"here\s+is\s+the\s+translation|"
    r"tidak\s+ada\s+terjemahan(?:\s+(?:yang\s+tepat|karena\b))?|"
    r"tidak\s+diterjemahkan\b|"
    r"catatan\s*:"
    r")"
    r"|^\s*[\(\[]\s*tidak\s+jelas\s*,"
    r"|karena\s+(?:terdapat\s+karakter\s+acak|input\s+tidak\s+lengkap|sama\s+dengan\s+baris\s+sebelumnya)",
    re.IGNORECASE,
)
_KEEP_ACRONYMS = frozenset({
    "CEO", "VIP", "DNA", "APP", "ICU", "KTV", "TV", "OK", "NO", "AI",
    "HR", "PR", "VP", "IT", "IP", "DJ", "MC", "PK", "VS",
})
_UNIT_ALLOW = frozenset({
    "USD", "RMB", "CNY", "EUR", "GBP", "JPY", "IDR", "VIP", "CEO",
    "KM", "KG", "ML", "AM", "PM", "GB", "MB", "TB",
})
_LEAD_NOISE_RE = re.compile(r"^([A-Z]{1,2}|[A-Z]{4,})\s+(?=[\u4e00-\u9fff])")
_TRAIL_NOISE_RE = re.compile(
    r"(?<=[\u4e00-\u9fff。！？?!…])\s*(?:"
    r"[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼港澳使领][A-Z][A-Z0-9]{4,6}"
    r"|\s+(?:[0-9]|\d{5,}|[A-Z]{1,2}\d{4,}|[A-Z0-9]*\d[A-Z0-9]{3,}|[A-Za-z]*\d[A-Za-z0-9]{2,}[a-z]|[A-Z]{1,2}|[A-Z]{4,}(?:\s+[A-Z]{2,})*|\d+\.\d+(?:\s+[A-Z0-9]{2,})*)"
    r")$"
)
_PLATE_GLUED_RE = re.compile(
    r"[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼港澳使领][A-Z][A-Z0-9]{4,6}"
)
_VALID_1CHAR_ZH = frozenset(
    "啊嗯哦唉哇哈喂好走滚停别慢等行对是妈爸姐哥弟妹叔姨爷奶谁啥哪懂来去吃喝睡看听想爱恨哭笑疯死救帮请谢"
)


def is_unverified_single_char_noise(text):
    s = str(text or "").strip()
    return len(s) == 1 and bool(_CJK_RE.match(s)) and s not in _VALID_1CHAR_ZH


def is_flash_gibberish(text, dur):
    s = str(text or "").strip()
    return float(dur or 0.0) <= 0.45 and len(_CJK_RE.findall(s)) >= 18


def _join_horiz_group_text(items):
    if not items:
        return ""
    out = items[0]["text"]
    prev_box = items[0]["bbox"]
    for it in items[1:]:
        cur_txt = it["text"]
        cur_box = it["bbox"]
        if not cur_txt:
            continue
        if out and _CJK_RE.search(out[-1]) and _CJK_RE.search(cur_txt[0]):
            if cur_box[0] < prev_box[2] + 0.004:
                if out[-1] == cur_txt[0]:
                    cur_txt = cur_txt[1:]
                out += cur_txt
            else:
                out += " " + cur_txt
        else:
            out += " " + cur_txt
        prev_box = cur_box
    return out.strip()


def _clamp01(v):
    return round(min(1.0, max(0.0, float(v))), 4)


def _norm_quad(quad, up, cw, ch, roi):
    xs = [float(p[0]) / up for p in quad]
    ys = [float(p[1]) / up for p in quad]
    rw = float(roi[2]) - float(roi[0])
    rh = float(roi[3]) - float(roi[1])
    x0 = float(roi[0]) + (min(xs) / cw) * rw
    x1 = float(roi[0]) + (max(xs) / cw) * rw
    y0 = float(roi[1]) + (min(ys) / ch) * rh
    y1 = float(roi[1]) + (max(ys) / ch) * rh
    return [_clamp01(x0), _clamp01(y0), _clamp01(x1), _clamp01(y1)], (max(ys) - min(ys))


def _check_name_card_det(text, quad, up, cw, ch, roi, role_words):
    fn = globals().get("is_name_card")
    if callable(fn):
        return bool(fn(text, quad, mode="detect", cw=cw, ch=ch,
                       upscale=up, roi=roi, role_words=role_words))
    xs = [float(p[0]) for p in quad]
    ys = [float(p[1]) for p in quad]
    w, h = max(xs) - min(xs), max(ys) - min(ys)
    if h <= 0 or w >= 0.6 * h or not ch or not up:
        return False
    h_norm = (h / up / ch) * (float(roi[3]) - float(roi[1]))
    if h_norm < 0.10:
        return False
    if any(k in text for k in (role_words or ())):
        return True
    return len(text.strip()) <= 4


def _merge_norm_boxes(boxes):
    if not boxes:
        return None
    x0 = max(0.0, min(float(b[0]) for b in boxes))
    y0 = max(0.0, min(float(b[1]) for b in boxes))
    x1 = min(1.0, max(float(b[2]) for b in boxes))
    y1 = min(1.0, max(float(b[3]) for b in boxes))
    if x1 <= x0 or y1 <= y0:
        return None
    return [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]


def _ms_ass_time(t):
    t = max(0.0, float(t))
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def cluster_frame_detections(txts, scores, boxes, up, cw, ch, roi,
                             min_conf=0.55, namecard_mode="overlay", role_words=()):
    if txts is None or boxes is None or len(txts) == 0 or len(boxes) == 0:
        return []
    horiz_items, card_items = [], []
    scores_seq = scores if scores is not None else ()
    for t, s, b in zip(txts, scores_seq, boxes):
        txt = str(t or "").strip()
        sc = float(s)
        if not txt or sc < float(min_conf):
            continue
        is_card = _check_name_card_det(txt, b, up, cw, ch, roi, role_words)
        if is_card and namecard_mode == "drop":
            continue
        bbox, _ = _norm_quad(b, up, cw, ch, roi)
        item = {
            "text": txt,
            "bbox": bbox,
            "conf": sc,
            "yc": (bbox[1] + bbox[3]) / 2.0,
            "h": bbox[3] - bbox[1],
        }
        if is_card:
            card_items.append(item)
        else:
            horiz_items.append(item)

    clusters = []
    if horiz_items:
        horiz_items.sort(key=lambda it: (it["yc"], it["bbox"][0]))
        groups = []
        for it in horiz_items:
            if not groups:
                groups.append([it])
                continue
            cur = groups[-1]
            c_y0 = min(x["bbox"][1] for x in cur)
            c_y1 = max(x["bbox"][3] for x in cur)
            c_yc = (c_y0 + c_y1) / 2.0
            c_h = max(x["h"] for x in cur)
            v_gap = max(0.0, it["bbox"][1] - c_y1, c_y0 - it["bbox"][3])
            if abs(it["yc"] - c_yc) <= max(0.032, 0.65 * max(it["h"], c_h)) and v_gap <= 0.025:
                cur.append(it)
            else:
                groups.append([it])
        for g in groups:
            g.sort(key=lambda it: (it["bbox"][0], it["bbox"][1]))
            sub_groups = [[g[0]]]
            for it in g[1:]:
                prev = sub_groups[-1][-1]
                h_gap = float(it["bbox"][0]) - float(prev["bbox"][2])
                prev_cjk = bool(_CJK_RE.search(prev["text"]))
                cur_cjk = bool(_CJK_RE.search(it["text"]))
                max_h_pair = max(prev["h"], it["h"])
                h_lim = 0.03 if (prev_cjk != cur_cjk) else max(0.06, 1.2 * max_h_pair)
                if h_gap > h_lim:
                    sub_groups.append([it])
                else:
                    sub_groups[-1].append(it)
            for sg in sub_groups:
                clusters.append({
                    "text": _join_horiz_group_text(sg),
                    "bbox": _merge_norm_boxes([it["bbox"] for it in sg]),
                    "kind": "horiz",
                    "conf": round(sum(it["conf"] for it in sg) / len(sg), 4),
                })

    if card_items:
        card_items.sort(key=lambda it: (it["bbox"][0], it["bbox"][1]))
        c_groups = []
        for it in card_items:
            placed = False
            for cg in c_groups:
                gx0 = min(x["bbox"][0] for x in cg)
                gy0 = min(x["bbox"][1] for x in cg)
                gx1 = max(x["bbox"][2] for x in cg)
                gy1 = max(x["bbox"][3] for x in cg)
                h_gap = max(0.0, it["bbox"][0] - gx1, gx0 - it["bbox"][2])
                v_gap = max(0.0, it["bbox"][1] - gy1, gy0 - it["bbox"][3])
                if h_gap <= 0.10 and v_gap <= 0.10:
                    cg.append(it)
                    placed = True
                    break
            if not placed:
                c_groups.append([it])
        for cg in c_groups:
            cg.sort(key=lambda it: (it["bbox"][1], it["bbox"][0]))
            clusters.append({
                "text": " ".join(it["text"] for it in cg),
                "bbox": _merge_norm_boxes([it["bbox"] for it in cg]),
                "kind": "namecard",
                "conf": round(sum(it["conf"] for it in cg) / len(cg), 4),
            })

    clusters.sort(key=lambda cl: ((cl["bbox"][1] if cl["bbox"] else 1.0),
                                  (cl["bbox"][0] if cl["bbox"] else 1.0)))
    return clusters


def _fuzzy_zh_sim(a, b):
    if a == b:
        return 1.0
    fn = globals().get("zh_match_score")
    if not callable(fn):
        try:
            from shared.zh_norm import zh_match_score as fn
        except Exception:
            try:
                from zh_norm import zh_match_score as fn
            except Exception:
                import difflib
                return difflib.SequenceMatcher(None, a, b).ratio()
    return min(float(fn(a, b)), float(fn(b, a)))


def track_chunk_clusters_v3(parsed_frames, start, dur, fps, min_dur=0.35, fuzzy_min=0.85):
    active = []
    finished = []
    fmin = float(fuzzy_min)

    def _majority_text(variants):
        return max(variants.items(), key=lambda kv: (kv[1], len(kv[0])))[0]

    def _finalize(slot, end_t):
        best_txt = _majority_text(slot["variants"]) if slot.get("variants") else slot["text"]
        if not best_txt or (end_t - slot["start"]) < float(min_dur):
            return
        seg = {
            "start": round(slot["start"], 3),
            "end": round(end_t, 3),
            "text_zh": best_txt,
            "bbox": _merge_norm_boxes(slot["boxes"]),
            "kind": slot["kind"],
        }
        if slot.get("confs"):
            seg["conf"] = round(sum(slot["confs"]) / len(slot["confs"]), 4)
        finished.append(seg)

    for idx, frame_clusters in enumerate(parsed_frames):
        t = float(start) + idx / float(fps)
        matched_slots = set()
        next_active = []

        for cl in (frame_clusters or ()):
            txt = (cl.get("text") or "").strip()
            box = cl.get("bbox")
            kind = cl.get("kind") or "horiz"
            conf = cl.get("conf")
            if not txt or not box:
                continue
            cl_yc = (float(box[1]) + float(box[3])) / 2.0

            best_si, best_dist = None, 1e9
            for si, slot in enumerate(active):
                if si in matched_slots or slot["kind"] != kind:
                    continue
                dist = abs(cl_yc - slot["yc"])
                if dist <= 0.055 and dist < best_dist:
                    best_dist = dist
                    best_si = si

            if best_si is not None:
                matched_slots.add(best_si)
                slot = active[best_si]
                matched_text = (slot["text"] == txt) or (
                    fmin < 1.0 and _fuzzy_zh_sim(slot["text"], txt) >= fmin
                )
                if matched_text:
                    slot["variants"][txt] += 1
                    slot["text"] = _majority_text(slot["variants"])
                    slot["boxes"].append(box)
                    if conf is not None:
                        slot["confs"].append(float(conf))
                    n = len(slot["boxes"])
                    slot["yc"] = ((slot["yc"] * (n - 1)) + cl_yc) / n
                    next_active.append(slot)
                else:
                    _finalize(slot, t)
                    next_active.append({
                        "text": txt,
                        "variants": Counter({txt: 1}),
                        "confs": [float(conf)] if conf is not None else [],
                        "start": t,
                        "boxes": [box],
                        "kind": kind,
                        "yc": cl_yc,
                    })
            else:
                next_active.append({
                    "text": txt,
                    "variants": Counter({txt: 1}),
                    "confs": [float(conf)] if conf is not None else [],
                    "start": t,
                    "boxes": [box],
                    "kind": kind,
                    "yc": cl_yc,
                })

        for si, slot in enumerate(active):
            if si not in matched_slots:
                _finalize(slot, t)
        active = next_active

    end_bound = float(start) + float(dur)
    for slot in active:
        _finalize(slot, max(end_bound, slot["start"] + 1.0 / float(fps)))

    finished.sort(key=lambda s: (float(s["start"]), float(s["end"])))
    return heal_ocr_spike_sandwiches(finished)


def heal_ocr_spike_sandwiches(segs, max_spike_dur=0.55, max_gap=0.15):
    if not segs or len(segs) < 3:
        return list(segs or [])
    groups = {}
    for s in segs:
        key = (s.get("kind") or "horiz", s.get("track") or "dialog")
        groups.setdefault(key, []).append(dict(s))

    healed = []
    for grp in groups.values():
        grp.sort(key=lambda s: (float(s.get("start", 0.0)), float(s.get("end", 0.0))))
        i = 0
        while i + 2 < len(grp):
            prev, mid, nxt = grp[i], grp[i + 1], grp[i + 2]
            p_start, p_end = float(prev["start"]), float(prev["end"])
            m_start, m_end = float(mid["start"]), float(mid["end"])
            n_start, n_end = float(nxt["start"]), float(nxt["end"])
            if (
                m_start - p_end <= max_gap + 1e-6
                and n_start - m_end <= max_gap + 1e-6
                and (m_end - m_start) <= max_spike_dur + 1e-6
            ):
                prev_t = (prev.get("text_zh") or "").strip()
                mid_t = (mid.get("text_zh") or "").strip()
                nxt_t = (nxt.get("text_zh") or "").strip()
                if prev_t and nxt_t and (prev_t == nxt_t or _fuzzy_zh_sim(prev_t, nxt_t) >= 0.90):
                    is_strict_sup = (
                        (prev_t in mid_t and len(mid_t) > len(prev_t))
                        or (nxt_t in mid_t and len(mid_t) > len(nxt_t))
                    )
                    p_conf = prev.get("conf")
                    m_conf = mid.get("conf")
                    n_conf = nxt.get("conf")
                    is_low_conf_spike = (
                        p_conf is not None
                        and m_conf is not None
                        and n_conf is not None
                        and float(m_conf) < min(float(p_conf), float(n_conf)) - 0.05
                        and _fuzzy_zh_sim(prev_t, mid_t) >= 0.55
                    )
                    if is_strict_sup or is_low_conf_spike:
                        if p_conf is not None and n_conf is not None and abs(float(p_conf) - float(n_conf)) > 1e-6:
                            best_t = prev_t if float(p_conf) >= float(n_conf) else nxt_t
                        elif (n_end - n_start) > (p_end - p_start) + 1e-6:
                            best_t = nxt_t
                        else:
                            best_t = prev_t
                        merged = dict(prev)
                        merged["start"] = prev["start"]
                        merged["end"] = nxt["end"]
                        merged["text_zh"] = best_t
                        mbox = _merge_norm_boxes([b for b in (prev.get("bbox"), nxt.get("bbox")) if b])
                        if mbox:
                            merged["bbox"] = mbox
                        if p_conf is not None and n_conf is not None:
                            merged["conf"] = round((float(p_conf) + float(n_conf)) / 2.0, 4)
                        grp[i:i + 3] = [merged]
                        continue
            i += 1
        healed.extend(grp)

    healed.sort(key=lambda s: (float(s.get("start", 0.0)), float(s.get("end", 0.0)),
                               _TRACK_ORDER.get(s.get("track") or "dialog", 9)))
    return healed


def track_chunk_clusters(parsed_frames, start, dur, fps, min_dur=0.35, fuzzy_min=1.0):
    return track_chunk_clusters_v3(
        parsed_frames, start, dur, fps, min_dur=min_dur, fuzzy_min=fuzzy_min
    )


def detect_dialog_band(segs, dialog_band_override=None):
    if isinstance(dialog_band_override, (tuple, list)) and len(dialog_band_override) >= 2:
        return (float(dialog_band_override[0]), float(dialog_band_override[1]), None)

    cands = []
    bins = Counter()
    for s in segs:
        if s.get("kind") == "namecard" or s.get("track") == "namecard":
            continue
        b = s.get("bbox")
        if not b or not _CJK_RE.search(s.get("text_zh") or ""):
            continue
        h = float(b[3]) - float(b[1])
        if h <= 0 or h >= 0.12:
            continue
        txt = (s.get("text_zh") or "").strip()
        yc = (float(b[1]) + float(b[3])) / 2.0
        w_dur = max(0.5, float(s.get("end", 0.0)) - float(s.get("start", 0.0)))
        if txt.startswith(("(", "（")) or txt.endswith((")", "）")):
            w_dur *= 0.35
        bins[round(yc, 2)] += w_dur
        cands.append((yc, h))

    if not bins:
        return (0.55, 0.93, None)

    peak_bin = bins.most_common(1)[0][0]
    near = [c for c in cands if abs(c[0] - peak_bin) <= 0.03] or cands
    ycs = sorted(c[0] for c in near)
    hs = sorted(c[1] for c in near)
    med_yc = ycs[len(ycs) // 2]
    med_h = hs[len(hs) // 2]
    pad = max(0.04, 0.9 * med_h)
    return (round(max(0.0, med_yc - pad), 4),
            round(min(1.0, med_yc + pad), 4),
            round(med_h, 4))


def _is_phone_ui_noise(txt):
    s = str(txt or "").strip()
    if re.search(r"\b(?:PQRS|PQRD|PQR5|PORS|TUV|TUY|WXYZ|WXY2)\b", s):
        return True
    if "#" in s and re.search(r"\b\d+\s+[A-Za-z0-9]{2,5}\b", s) and not _CJK_RE.search(s):
        return True
    if "符" in s and re.search(r"\b123\b", s) and len(s) <= 16:
        return True
    cleaned = re.sub(r"[\[\]\(\)（）【】\s,，.。]+", " ", s).strip()
    if not cleaned:
        return True
    toks = cleaned.split()
    return all(tok in _PHONE_UI_WORDS for tok in toks)


def clean_dialog_ocr_text(text):
    s = " ".join(str(text or "").strip().split())
    if not s or not _CJK_RE.search(s):
        return s
    s = _PLATE_GLUED_RE.sub("", s).strip()
    while True:
        m = _LEAD_NOISE_RE.match(s)
        if not m or m.group(1) in _KEEP_ACRONYMS:
            break
        s = s[m.end():].strip()
    while True:
        m = _TRAIL_NOISE_RE.search(s)
        if not m:
            break
        tok = m.group(0).strip()
        if " " not in tok and tok in _KEEP_ACRONYMS:
            break
        s = s[:m.start()].strip()
    return s


def classify_episode_tracks(segs, dialog_band_override=None, multi_subtitle=False,
                            namecard_mode="drop", ctx_names=None, role_words=()):
    y_lo, y_hi, med_h = detect_dialog_band(segs, dialog_band_override)
    max_h = max(0.085, 1.85 * (med_h or 0.045))
    if not multi_subtitle:
        out = []
        dropped_bg = 0
        for s in segs:
            item = dict(s)
            kind = item.pop("kind", None)
            if kind == "namecard":
                dropped_bg += 1
                continue
            b = item.get("bbox")
            txt = (item.get("text_zh") or "").strip()
            if b:
                yc = (float(b[1]) + float(b[3])) / 2.0
                h = float(b[3]) - float(b[1])
                xc = (float(b[0]) + float(b[2])) / 2.0
                min_h = 0.55 * (med_h or 0.04)
                conf_v = float(item.get("conf", 1.0) or 1.0)
                too_tall = h > max_h and (h >= 0.115 or conf_v < 0.92)
                if not (y_lo <= yc <= y_hi) or h < min_h or too_tall or not (0.25 <= xc <= 0.75) or _is_phone_ui_noise(txt):
                    dropped_bg += 1
                    continue
            cleaned = clean_dialog_ocr_text(txt)
            dur = max(0.0, float(item.get("end", 0.0)) - float(item.get("start", 0.0)))
            if not cleaned or is_unverified_single_char_noise(cleaned) or is_flash_gibberish(cleaned, dur):
                dropped_bg += 1
                continue
            if not _CJK_RE.search(cleaned):
                inti = re.sub(r"[^0-9A-Za-z]", "", cleaned)
                if len(inti) < 5 or is_latin_ocr_noise(cleaned):
                    dropped_bg += 1
                    continue
            item["text_zh"] = cleaned
            item["track"] = "dialog"
            out.append(item)
        out = heal_ocr_spike_sandwiches(out)
        return out, {
            "dialog_band": [y_lo, y_hi],
            "counts": {"dialog": len(out)},
            "dropped_bg": dropped_bg,
        }

    sec_bins = Counter()
    for s in segs:
        b = s.get("bbox")
        if not b or s.get("kind") == "namecard":
            continue
        yc = (float(b[1]) + float(b[3])) / 2.0
        if not (y_lo <= yc <= y_hi) and _CJK_RE.search(s.get("text_zh") or ""):
            sec_bins[round(yc, 2)] += 1

    names_zh = [str(k).strip() for k in (ctx_names or {}) if _CJK_RE.search(str(k))]
    rwords = tuple(role_words or ())

    kept = []
    counts = Counter()
    dropped_bg = 0

    for s in segs:
        item = dict(s)
        kind = item.pop("kind", None)
        b = item.get("bbox")
        if not b:
            cleaned = clean_dialog_ocr_text(item.get("text_zh") or "")
            if not cleaned:
                dropped_bg += 1
                continue
            item["text_zh"] = cleaned
            item["track"] = item.get("track") or "dialog"
            kept.append(item)
            counts[item["track"]] += 1
            continue

        txt = (item.get("text_zh") or "").strip()
        yc = (float(b[1]) + float(b[3])) / 2.0
        w = float(b[2]) - float(b[0])
        h = float(b[3]) - float(b[1])
        cjk_chars = _CJK_RE.findall(txt)
        has_zh = bool(cjk_chars)
        dur = max(0.0, float(item.get("end", 0.0)) - float(item.get("start", 0.0)))
        in_dialog = (kind != "namecard") and (y_lo <= yc <= y_hi)
        is_paren = txt.startswith(("(", "（")) or txt.endswith((")", "）"))

        if in_dialog:
            cleaned = clean_dialog_ocr_text(txt)
            if not cleaned or is_unverified_single_char_noise(cleaned) or is_flash_gibberish(cleaned, dur):
                dropped_bg += 1
                continue
            item["text_zh"] = cleaned
            item["track"] = "dialog"
            kept.append(item)
            counts["dialog"] += 1
            continue

        is_card_match = (
            kind == "namecard"
            or (has_zh and not is_paren and w <= 0.35 and len(txt) <= 14 and (
                any(rw in txt for rw in rwords) or any(nm in txt for nm in names_zh)
            ))
        )
        if is_card_match:
            if namecard_mode == "drop":
                dropped_bg += 1
            else:
                item["track"] = "namecard"
                kept.append(item)
                counts["namecard"] += 1
            continue

        if not has_zh or _is_phone_ui_noise(txt):
            dropped_bg += 1
            continue

        sec_bin_cnt = sum(cnt for yb, cnt in sec_bins.items() if abs(yb - yc) <= 0.03)
        if len(cjk_chars) <= 2 and sec_bin_cnt < 2 and dur < 0.8:
            dropped_bg += 1
            continue

        min_h = 0.45 * (med_h or 0.04)
        if is_paren or sec_bin_cnt >= 2 or (len(cjk_chars) >= 3 and dur >= 0.8 and h >= min_h):
            item["track"] = "secondary"
            kept.append(item)
            counts["secondary"] += 1
        else:
            dropped_bg += 1

    kept = heal_ocr_spike_sandwiches(kept)
    kept = [it for it in kept if (it.get("text_zh") or "").strip()]
    return kept, {
        "dialog_band": [y_lo, y_hi],
        "counts": dict(counts),
        "dropped_bg": dropped_bg,
    }


_CJK_RUN4_RE = re.compile(r"[\u4e00-\u9fff]{4,}")


def can_drop_source_zh(zh, track="dialog"):
    s = str(zh or "").strip()
    if not s:
        return True
    if track in ("secondary", "namecard"):
        return False
    if s.startswith(("(", "（")) or s.endswith((")", "）")):
        return False
    if _CJK_RUN4_RE.search(s):
        return False
    return True


_LATIN_DEVICE_UI_RE = re.compile(
    r"^(?:MacBook(?:\s+(?:Pro|Air))?|iPhone(?:\s+\d+\w*(?:\s+(?:Pro(?:\s+Max)?|Plus|Mini))?)?|iPad(?:\s+\w+)?|"
    r"ThinkPad|Surface\s+Pro|Galaxy\s+\w+|Wi-?Fi|Bluetooth|Settings|Loading\.{0,3})$",
    re.IGNORECASE,
)


def is_latin_ocr_noise(text):
    s = str(text or "").strip()
    if not s:
        return True
    if _LATIN_DEVICE_UI_RE.fullmatch(s):
        return True
    if re.fullmatch(r"(?:\d+\s+)*\d{5,}(?:\s+\d+)*", s):
        return True
    if re.fullmatch(r"[A-Z]{1,2}[·•.\-][A-Z0-9]*\d{3,}[A-Z0-9]*", s):
        return True
    if re.search(r"[A-Z]{2,}[:\-·•][A-Z0-9]{2,}", s):
        return True
    if re.search(r"[A-Z0-9]{2,}&[A-Z0-9]+", s):
        return True
    if re.fullmatch(r"(?=[A-Z0-9]*[0-9])(?=[A-Z0-9]*[A-Z])[A-Z0-9]{5,}", s):
        return True
    if re.fullmatch(r"[A-Z]{2,}[0-9]{3,}", s):
        return True
    if re.fullmatch(r"[A-Z][0-9]{3,}", s):
        return True
    m_num = re.fullmatch(r"\d+\s+([A-Z]{2,5})", s)
    if m_num:
        return m_num.group(1) not in _UNIT_ALLOW
    if re.fullmatch(r"[A-Z]{4,}", s) and s not in _KEEP_ACRONYMS:
        return True
    if re.fullmatch(r"[A-Z]\s+[A-Z]{4,}", s):
        return True
    if (
        len(s) >= 6
        and re.search(r"[A-Z]", s)
        and not re.search(r"[a-z]", s)
        and not s.endswith((".", "!", "?"))
        and len(s.split()) >= 2
    ):
        return True
    if re.search(r"[a-z]{2,}[A-Z]{2,}|[A-Z][a-z]+[A-Z]{2,}", s):
        return True
    if re.search(r"\b20\d{2}-\d{2}-\d{2}\b", s):
        return True
    if re.search(r"\b(?:[a-z]+\d+[a-z]+\d*|\d+[a-z]+\d+)\b", s):
        return True
    if re.search(r"\b(?:PQRS|PQRD|PQR5|PORS|TUV|TUY|WXYZ|WXY2)\b", s):
        return True
    if re.fullmatch(r"\d+\s+[A-Za-z]{2,4}\s+\d+(?:\s+[A-Za-z0-9]{1,5}\s+\d+)*", s):
        _short_conn = frozenset({"to", "of", "or", "in", "on", "at", "by", "vs", "am", "pm", "and", "per", "for"})
        alpha_toks = [t for t in s.split() if t.isalpha()]
        if alpha_toks and all(t.lower() not in _short_conn for t in alpha_toks) and all(t.upper() not in _UNIT_ALLOW for t in alpha_toks):
            return True
    if re.fullmatch(r"[A-Za-z]{5,}", s) and not re.search(r"[aeiouyAEIOUY]", s):
        if s.upper() not in _KEEP_ACRONYMS and s.upper() not in _UNIT_ALLOW:
            return True
    if re.search(r"([A-Za-z])\1{3,}", s):
        return True
    if len(s.split()) >= 3 and re.search(r"\b(?:DEPART\w*|EXPIRE\w*|ISSUED)\b", s, re.IGNORECASE):
        return True
    single_letters = [t for t in s.split() if len(t) == 1 and t.isalpha()]
    if len(single_letters) >= 3:
        return True
    if any(ord(ch) > 127 for ch in s) and (len(re.findall(r"[A-Z]", s)) >= 6 or re.search(r"[a-z][A-Z]", s)):
        return True
    if len(re.findall(r"[a-z][A-Z][a-z]|[A-Z]{2,}[a-z]+[A-Z]", s)) >= 2:
        return True
    return False


def is_llm_meta_comment(text_id):
    return bool(_LLM_META_RE.match(str(text_id or "").strip()))


def is_drop_translation(text_id):
    s = str(text_id or "").strip()
    if not s:
        return True
    return bool(_DROP_TEXT_RE.match(s))


def _norm_words(text):
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


def _jaccard(a, b):
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def detect_batch_alignment_shift(zh_lines, id_lines, glossary_names=None):
    n = len(zh_lines or ())
    if n < 3 or len(id_lines or ()) != n:
        return None
    gnames = [
        (str(zk).strip(), str(iv).strip().lower())
        for zk, iv in (glossary_names or {}).items()
        if len(str(zk).strip()) >= 2 and len(str(iv).strip()) >= 4
    ]
    _split_tail_chars = ("的", "和", "跟", "与", "给", "把", "被", "在", "让", "对", "向")
    _split_head_chars = ("把", "被", "让", "给", "这")
    _split_preps_before_name = ("对", "向", "跟", "和", "与", "给", "把", "被", "让", "关于", "在", "从", "替", "帮", "比", "连", "除了")
    _split_name_suffixes = ("的", "集团", "公司", "总裁", "总", "家", "先生", "小姐", "夫人", "少爷", "医生")
    _next_cont_heads = (
        "把", "被", "让", "给", "还有", "还是", "但是", "可是", "却", "就", "才", "也", "都",
        "的", "是", "在", "未来", "以后", "之前", "之后", "怎么", "什么", "为什么", "难道",
    )
    _id_dangle_tail = (
        "dengan", "untuk", "dari", "yang", "ke", "di", "oleh", "tentang", "mengenai",
        "pada", "sebagai", "dan", "atau", "bahwa", "jika", "kalau", "karena", "milik",
        "adalah", "akan", "atas", "terhadap", "bagi", "bersama", "selain",
    )
    name_hits = []
    for zk, iv in gnames:
        for i in range(n):
            zh_i = str(zh_lines[i] or "").strip()
            if zk in zh_i and iv not in id_lines[i].lower():
                for d in (-1, -2, 1, 2):
                    j = i + d
                    if 0 <= j < n and zk not in zh_lines[j] and iv in id_lines[j].lower():
                        zh_j = str(zh_lines[j] or "").strip()
                        no_term_between = d in (1, 2) and all(
                            not str(zh_lines[k] or "").strip().endswith(("。", "！", "？", "!", "?"))
                            and not str(id_lines[k] or "").strip().endswith((".", "!", "?"))
                            for k in range(i, j)
                        )
                        zk_pos = zh_i.find(zk)
                        id_j_s = str(id_lines[j] or "").strip()
                        id_i_words = str(id_lines[i] or "").strip().split()
                        id_i_last = re.sub(r"[^a-zA-Z]+", "", id_i_words[-1]).lower() if id_i_words else ""
                        is_benign_split = no_term_between and (
                            zh_i.endswith(_split_tail_chars)
                            or zh_i.startswith(_split_head_chars)
                            or zh_i.endswith(zk)
                            or f"{zk}的" in zh_i
                            or "除了" in zh_i
                            or zh_j.startswith(_next_cont_heads)
                            or (zk_pos > 0 and any(p in zh_i[:zk_pos] for p in _split_preps_before_name))
                            or any(zh_i.endswith(f"{zk}{suf}") for suf in _split_name_suffixes)
                            or id_j_s[:1].islower()
                            or id_i_last in _id_dangle_tail
                        )
                        name_hits.append((zk, i, j, is_benign_split))
                        break
    bad_hits = [h for h in name_hits if not h[3]]
    has_clustered_shift = any(
        a[1] != b[1] and abs(a[1] - b[1]) <= 3 and (a[2] - a[1]) == (b[2] - b[1])
        for idx_a, a in enumerate(name_hits)
        for b in name_hits[idx_a + 1:]
    )
    if bad_hits or has_clustered_shift:
        first_bad = bad_hits[0] if bad_hits else name_hits[0]
        return f"name_shift:{first_bad[0]}@{first_bad[1] + 1}->{first_bad[2] + 1}"
    for i in range(n):
        id_i = str(id_lines[i] or "").strip()
        w_i = _norm_words(id_i)
        if len(w_i) < 3 or len(id_i) < 15:
            continue
        cjk_i = _CJK_RE.findall(str(zh_lines[i] or ""))
        for d in (1, 2):
            j = i + d
            if j >= n:
                continue
            w_j = _norm_words(id_lines[j])
            if len(w_j) < 3:
                continue
            if _jaccard(w_i, w_j) >= 0.72:
                cjk_j = _CJK_RE.findall(str(zh_lines[j] or ""))
                if _jaccard(cjk_i, cjk_j) < 0.25:
                    return f"dup_id_diff_zh:{i + 1}&{j + 1}"
    kinship_anchors = (
        ("妈妈", ("ibu", "mama", "bunda", "mamah"), ("妈", "母")),
        ("爸爸", ("ayah", "papa", "bapak", "papah"), ("爸", "父")),
        ("老公", ("suami", "suamiku"), ("老公", "丈夫")),
        ("老婆", ("istri", "istriku"), ("老婆", "妻子")),
    )
    for anc, id_toks, zh_guard in kinship_anchors:
        for i in range(n):
            zh_i = str(zh_lines[i] or "")
            if anc in zh_i and len(_CJK_RE.findall(zh_i)) <= 4:
                id_i_low = str(id_lines[i] or "").lower()
                if not any(re.search(rf"\b{t}\b", id_i_low) for t in id_toks):
                    for d in (-1, 1):
                        j = i + d
                        if 0 <= j < n:
                            zh_j = str(zh_lines[j] or "")
                            id_j_low = str(id_lines[j] or "").lower()
                            if not any(g in zh_j for g in zh_guard) and any(
                                re.search(rf"\b{t}\b", id_j_low) for t in id_toks
                            ):
                                return f"anchor_shift:{anc}@{i + 1}->{j + 1}"
    short_to_long = set()
    long_to_short = set()
    for i in range(n):
        zh_s = str(zh_lines[i] or "").strip()
        cjk_i = _CJK_RE.findall(zh_s)
        cjk_n = len(cjk_i)
        id_s = str(id_lines[i] or "").strip()
        w_i = _norm_words(id_s)
        if 1 <= cjk_n <= 2 and len(zh_s) <= 3:
            if len(id_s) >= 35 and len(w_i) >= 6:
                return f"short_zh_long_id:{i + 1}"
        if 1 <= cjk_n <= 3 and len(zh_s) <= 4 and len(w_i) >= 4 and len(id_s) >= 22:
            short_to_long.add(i)
        if (cjk_n >= 6 and len(w_i) <= 2 and len(id_s) <= 12) or (cjk_n >= 4 and len(w_i) == 1 and len(id_s) <= 8):
            long_to_short.add(i)
    for i in sorted(short_to_long):
        for j in sorted(long_to_short):
            if abs(i - j) <= 4:
                return f"length_shift:{i + 1}&{j + 1}"
    return None


def _est_ass_height(raw_txt, font_size):
    lines = max(1, len(str(raw_txt or "").replace("\r", "").split("\n")))
    return lines * int(round(font_size * 1.18))


def _median_dialog_band(segs):
    y0_vals, y1_vals = [], []
    for s in segs:
        if (s.get("track") or "dialog") != "dialog":
            continue
        b = s.get("bbox")
        if not b or len(b) < 4:
            continue
        h = float(b[3]) - float(b[1])
        if 0.0 < h < 0.12:
            y0_vals.append(float(b[1]))
            y1_vals.append(float(b[3]))
    if not y0_vals:
        return None
    y0_vals.sort()
    y1_vals.sort()
    return (y0_vals[len(y0_vals) // 2], y1_vals[len(y1_vals) // 2])


def _wrap_card_text(text, max_chars=20):
    words = str(text or "").replace("\n", " ").split()
    if not words:
        return ""
    lines, cur = [], ""
    for w in words:
        cand = f"{cur} {w}".strip() if cur else w
        if len(cand) <= max_chars or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return "\\N".join(lines)


def merge_consecutive_duplicate_id(segs, max_gap=0.35, max_dur_dialog=7.0, max_dur_namecard=10.0):
    by_track = {}
    for s in segs:
        tr = s.get("track") or "dialog"
        by_track.setdefault(tr, []).append(dict(s))

    def _norm(txt):
        return re.sub(r"[\s.,!?;:…\"'“”‘’\-—]+", "", str(txt or "").lower())

    merged_all = []
    for tr, items in by_track.items():
        items.sort(key=lambda x: (float(x.get("start", 0.0)), float(x.get("end", 0.0))))
        max_dur = float(max_dur_namecard if tr == "namecard" else max_dur_dialog)
        out = []
        for s in items:
            tid = (s.get("text_id") or "").strip()
            norm = _norm(tid)
            if out and norm and _norm(out[-1].get("text_id")) == norm:
                prev = out[-1]
                gap = float(s["start"]) - float(prev["end"])
                span = max(float(s["end"]), float(prev["end"])) - float(prev["start"])
                if gap <= max_gap and span <= max_dur:
                    prev["end"] = round(max(float(prev["end"]), float(s["end"])), 3)
                    if len(s.get("text_zh") or "") > len(prev.get("text_zh") or ""):
                        prev["text_zh"] = s.get("text_zh") or ""
                    continue
            out.append(s)
        merged_all.extend(out)

    merged_all.sort(key=lambda s: (
        float(s.get("start", 0.0)),
        float(s.get("end", 0.0)),
        _TRACK_ORDER.get(s.get("track") or "dialog", 9),
    ))
    return merged_all


def build_ass_content(segs, vw, vh, font_name, font_size, margin_v,
                      blur_mode="none", band=None, sub_pos_mode="below_zh", outline=2):
    sec_top_y = max(24, int(round(vh * 0.045)))

    header = (
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {vw}\nPlayResY: {vh}\nWrapStyle: 0\nScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, "
        "BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, "
        "BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{font_name},{font_size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,"
        f"-1,0,0,0,100,100,0,0,1,{outline},1,2,30,30,{margin_v},1\n"
        f"Style: Secondary,{font_name},{font_size},&H008CF0FF,&H008CF0FF,&H00000000,&H64000000,"
        f"-1,0,0,0,100,100,0,0,1,{outline},1,2,30,30,{margin_v},1\n"
        f"Style: NameCard,{font_name},{font_size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,"
        f"-1,0,0,0,100,100,0,0,1,{outline},1,8,30,30,{margin_v},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    use_below = (str(sub_pos_mode or "below_zh").lower() == "below_zh") and (blur_mode == "none")
    med_band = (
        _median_dialog_band(segs)
        or ((float(band[1]), float(band[3])) if band and len(band) >= 4 else None)
    ) if use_below else None
    gap_dialog = max(12, int(round(vh * 0.008)))
    cx = vw // 2

    dialog_events = []
    sec_events = []
    card_events = []
    dialog_zones = []

    for s in segs:
        raw_txt = (s.get("text_id") or "").strip().replace("\r", "")
        if not raw_txt:
            continue
        raw_txt = raw_txt.replace("{", "｛").replace("}", "｝")
        txt = raw_txt.replace("\n", "\\N")
        tr = s.get("track") or "dialog"
        st = float(s.get("start", 0.0))
        en = float(s.get("end", 0.0))
        t0, t1 = _ms_ass_time(st), _ms_ass_time(en)
        b = s.get("bbox")

        if tr == "dialog":
            dh = _est_ass_height(raw_txt, font_size)
            if use_below and med_band is not None:
                med_y0, med_y1 = med_band
                base_y0, base_y1 = med_y0, med_y1
                if b and len(b) >= 4 and float(b[3]) > med_y1 + 0.02:
                    base_y0, base_y1 = float(b[1]), float(b[3])
                py_below = int(round(base_y1 * vh)) + gap_dialog
                if py_below + dh <= int(vh * 0.94):
                    dialog_events.append(
                        f"Dialogue: 0,{t0},{t1},Default,,0,0,0,,{{\\an8\\pos({cx},{py_below})}}{txt}\n"
                    )
                    dialog_zones.append((st, en, int(round(base_y0 * vh)), py_below + dh))
                else:
                    py_above = max(int(vh * 0.06), int(round(base_y0 * vh)) - gap_dialog)
                    dialog_events.append(
                        f"Dialogue: 0,{t0},{t1},Default,,0,0,0,,{{\\an2\\pos({cx},{py_above})}}{txt}\n"
                    )
                    dialog_zones.append((st, en, max(0, py_above - dh), int(round(base_y1 * vh))))
            else:
                dialog_events.append(f"Dialogue: 0,{t0},{t1},Default,,0,0,0,,{txt}\n")
                dialog_zones.append((st, en, max(0, vh - margin_v - dh), vh - margin_v))
        elif tr == "secondary":
            sec_events.append((st, en, t0, t1, raw_txt, txt))
        elif tr == "namecard":
            card_events.append((t0, t1, txt))

    def _collides_dialog(st_s, en_s, y_top, y_bot):
        for d_st, d_en, d_top, d_bot in dialog_zones:
            if min(en_s, d_en) - max(st_s, d_st) > 0.05:
                if not (y_bot < d_top - 6 or y_top > d_bot + 6):
                    return True
        return False

    sec_bottom_y1 = vh - margin_v
    lines = [header]
    lines.extend(dialog_events)

    for st, en, t0, t1, raw_txt, txt in sec_events:
        sh = _est_ass_height(raw_txt, font_size)
        if _collides_dialog(st, en, sec_bottom_y1 - sh - 8, sec_bottom_y1):
            lines.append(f"Dialogue: 1,{t0},{t1},Secondary,,0,0,0,,{{\\an8\\pos({cx},{sec_top_y})}}{txt}\n")
        else:
            lines.append(f"Dialogue: 1,{t0},{t1},Secondary,,0,0,0,,{txt}\n")

    for t0, t1, txt in card_events:
        lines.append(f"Dialogue: 2,{t0},{t1},NameCard,,0,0,0,,{txt}\n")

    return "".join(lines)
