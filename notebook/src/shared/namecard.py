def is_name_card(seg_or_text, bbox=None, mode="final", cw=0, ch=0,
                 aspect_max=0.6, min_h_norm=0.10, max_short_len=4,
                 upscale=None, roi=None, role_words=None):
    if isinstance(seg_or_text, dict):
        text = seg_or_text.get("text_zh") or seg_or_text.get("text") or ""
        box = seg_or_text.get("bbox") if bbox is None else bbox
    else:
        text = seg_or_text or ""
        box = bbox
    if not text or box is None:
        return False

    if mode == "detect":
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        if h <= 0 or w >= aspect_max * h:
            return False
        up = upscale if upscale is not None else globals().get("UPSCALE", 1)
        r = roi if roi is not None else globals().get("ROI", (0.0, 0.0, 1.0, 1.0))
        if not ch or not up:
            return False
        h_norm = (h / up / ch) * (r[3] - r[1])
        if h_norm < min_h_norm:
            return False
    else:
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        if h <= 0 or w >= aspect_max * h or h < min_h_norm:
            return False

    rw = role_words if role_words is not None else globals().get("ROLE_WORDS", ())
    if any(k in text for k in rw):
        return True
    if len(text.strip()) <= max_short_len:
        return True
    return False


def _is_name_card_det(text, quad, cw, ch):
    return is_name_card(text, quad, mode="detect", cw=cw, ch=ch)


def drop_name_cards(segs):
    kept, dropped = [], 0
    for s in segs:
        if is_name_card(s, mode="final"):
            dropped += 1
            continue
        kept.append(s)
    return kept, dropped
