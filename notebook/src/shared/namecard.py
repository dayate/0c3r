def is_name_card(seg_or_text, bbox=None, mode="final", cw=0, ch=0,
                 aspect_max=0.6, min_h_norm=0.10, max_short_len=4,
                 upscale=None, roi=None, role_words=None):
    """True kalau segmen/deteksi ini kartu nama/peran vertikal, bukan dialog.

    Dua mode (disatukan di F2, ambang eksplisit lewat parameter):
    - mode="final": bbox sudah ternormalisasi [x0, y0, x1, y1] terhadap frame.
    - mode="detect": bbox adalah quad mentah piksel dari RapidOCR sebelum
      normalisasi ROI (dipakai per deteksi di ocr_batch karena aspek ROI 0,9x0,38
      membuat box tegak terlihat hampir persegi jika dinormalisasi dulu);
      tinggi minimal tetap dikonversi ke koordinat ternormalisasi lewat
      (qh / upscale / ch) * (roi[3] - roi[1]).
    """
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
    """Wrapper per-deteksi RapidOCR ke is_name_card(mode='detect')."""
    return is_name_card(text, quad, mode="detect", cw=cw, ch=ch)


def drop_name_cards(segs):
    """Buang segmen kartu nama/peran dari daftar. Return (segs_baru, jumlah)."""
    kept, dropped = [], 0
    for s in segs:
        if is_name_card(s, mode="final"):
            dropped += 1
            continue
        kept.append(s)
    return kept, dropped

