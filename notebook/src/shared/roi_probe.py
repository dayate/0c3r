import os
import re
import subprocess

WIDE_ROI = (0.05, 0.50, 0.95, 0.95)
_CJK_PROBE_RE = re.compile(r"[\u4e00-\u9fff]")


def compute_crop_rect(vw, vh, roi):
    vw = max(2, int(vw))
    vh = max(2, int(vh))
    r = roi or WIDE_ROI
    x0 = max(0.0, min(1.0, float(r[0])))
    y0 = max(0.0, min(1.0, float(r[1])))
    x1 = max(x0, min(1.0, float(r[2])))
    y1 = max(y0, min(1.0, float(r[3])))

    cx = max(0, min(vw - 2, int(x0 * vw) // 2 * 2))
    cy = max(0, min(vh - 2, int(y0 * vh) // 2 * 2))
    cw = max(16, int((x1 - x0) * vw) // 2 * 2)
    ch = max(16, int((y1 - y0) * vh) // 2 * 2)
    cw = min(cw, vw - cx) // 2 * 2
    ch = min(ch, vh - cy) // 2 * 2
    cw = max(2, cw)
    ch = max(2, ch)
    eff_roi = (cx / vw, cy / vh, (cx + cw) / vw, (cy + ch) / vh)
    return (cw, ch, cx, cy), eff_roi


def _pct_sorted(vals, q):
    v = sorted(vals)
    if len(v) == 1:
        return v[0]
    i = (len(v) - 1) * q / 100.0
    lo, hi = int(i), min(int(i) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (i - lo)


def _extract_frame_rgb(vid_path, ts, crop_rect=None, vw=0, vh=0):
    import numpy as np

    if crop_rect is not None:
        cw, ch, cx, cy = crop_rect
        vf = f"crop={cw}:{ch}:{cx}:{cy}"
        out_w, out_h = cw, ch
    else:
        vf = None
        out_w, out_h = int(vw), int(vh)

    cmd = ["ffmpeg", "-v", "error", "-ss", f"{max(0.0, float(ts)):.3f}", "-i", vid_path]
    if vf:
        cmd.extend(["-vf", vf])
    cmd.extend(["-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
    res = subprocess.run(cmd, capture_output=True)
    need = out_w * out_h * 3
    if res.returncode != 0 or len(res.stdout) < need:
        return None
    return np.frombuffer(res.stdout[:need], np.uint8).reshape(out_h, out_w, 3).copy()


def _valid_roi_vals(roi):
    if not isinstance(roi, (list, tuple)) or len(roi) != 4:
        return None
    try:
        vals = [round(float(x), 4) for x in roi]
    except (TypeError, ValueError):
        return None
    if 0.0 <= vals[0] < vals[2] <= 1.0 and 0.0 <= vals[1] < vals[3] <= 1.0:
        return tuple(vals)
    return None


def _draw_roi_preview(vid_path, ts, vw, vh, roi, out_jpg):
    from PIL import Image, ImageDraw

    frame = _extract_frame_rgb(vid_path, ts, crop_rect=None, vw=vw, vh=vh)
    if frame is None:
        return None
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    x0 = int(round(roi[0] * vw))
    y0 = int(round(roi[1] * vh))
    x1 = int(round(roi[2] * vw))
    y1 = int(round(roi[3] * vh))
    line_w = max(3, int(round(min(vw, vh) * 0.004)))
    draw.rectangle([x0, y0, x1, y1], outline=(255, 0, 0), width=line_w)
    os.makedirs(os.path.dirname(os.path.abspath(out_jpg)), exist_ok=True)
    img.save(out_jpg, format="JPEG", quality=88)
    return out_jpg


def auto_probe_roi(videos, base_out_dir, engine_fn, n_frames=18,
                   wide_roi=WIDE_ROI, min_conf=0.55, force=False, log_fn=None):
    _log = log_fn or globals().get("dlog") or (lambda _m: None)
    ctx_path = os.path.join(base_out_dir, "drama_context.yaml") if base_out_dir else ""
    preview_path = os.path.join(base_out_dir, "roi_preview.jpg") if base_out_dir else ""

    existing = {}
    if ctx_path and os.path.exists(ctx_path):
        try:
            import yaml
            with open(ctx_path, encoding="utf-8") as f:
                existing = yaml.safe_load(f) or {}
        except Exception:
            existing = {}

    if isinstance(existing, dict):
        saved_roi = _valid_roi_vals(existing.get("roi"))
        if existing.get("roi_locked") is True and saved_roi is not None:
            _log(f"[roi] pakai ROI terkunci (roi_locked=True): {saved_roi}")
            return saved_roi, (preview_path if os.path.exists(preview_path) else "")
        if not force and saved_roi is not None:
            _log(f"[roi] pakai ROI tersimpan dari drama_context.yaml: {saved_roi}")
            return saved_roi, (preview_path if os.path.exists(preview_path) else "")

    if not videos:
        return tuple(wide_roi), ""

    probe_fn = globals().get("probe")
    if not callable(probe_fn):
        from shared.media import probe as probe_fn
    resolve_fn = globals().get("resolve_video_path")
    if not callable(resolve_fn):
        from shared.media import resolve_video_path as resolve_fn
    cluster_fn = globals().get("cluster_frame_detections")
    band_fn = globals().get("detect_dialog_band")
    if not callable(cluster_fn) or not callable(band_fn):
        from shared.multisub import (
            cluster_frame_detections as cluster_fn,
            detect_dialog_band as band_fn,
        )

    sample_vids = []
    v0 = resolve_fn(videos[0])
    dur0, vw0, vh0 = probe_fn(v0)
    if dur0 > 0 and vw0 > 0 and vh0 > 0:
        sample_vids.append((v0, dur0, vw0, vh0))
    if dur0 < 60.0 and len(videos) >= 2:
        v1 = resolve_fn(videos[1])
        dur1, vw1, vh1 = probe_fn(v1)
        if dur1 > 0 and vw1 > 0 and vh1 > 0:
            sample_vids.append((v1, dur1, vw1, vh1))

    if not sample_vids:
        return tuple(wide_roi), ""

    n_total = max(15, min(20, int(n_frames)))
    per_vid = max(1, n_total // len(sample_vids))
    engine = engine_fn() if callable(engine_fn) else engine_fn

    synth_segs = []
    frame_samples = []

    for vid_p, dur, vw, vh in sample_vids:
        (cw, ch, cx, cy), eff_roi = compute_crop_rect(vw, vh, wide_roi)
        if dur <= 1.0:
            timestamps = [dur * 0.5]
        else:
            t_start = dur * 0.05
            t_end = dur * 0.95
            step = (t_end - t_start) / max(1, per_vid - 1) if per_vid > 1 else 0.0
            timestamps = [t_start + idx * step for idx in range(per_vid)]

        for ts in timestamps:
            crop_arr = _extract_frame_rgb(vid_p, ts, crop_rect=(cw, ch, cx, cy), vw=vw, vh=vh)
            if crop_arr is None:
                continue
            out = engine(crop_arr)
            txts = out.txts if out.txts is not None else ()
            scores = out.scores if out.scores is not None else ()
            boxes = out.boxes if out.boxes is not None else ()
            clusters = cluster_fn(
                txts, scores, boxes, 1, cw, ch, eff_roi,
                min_conf=min_conf, namecard_mode="drop",
            )
            cjk_clusters = []
            for cl in clusters:
                txt = (cl.get("text") or "").strip()
                box = cl.get("bbox")
                if not box or not _CJK_PROBE_RE.search(txt):
                    continue
                conf = float(cl.get("conf", 0.8))
                synth_segs.append({
                    "start": ts,
                    "end": ts + 1.0,
                    "text_zh": txt,
                    "bbox": box,
                    "kind": cl.get("kind") or "horiz",
                    "conf": conf,
                })
                cjk_clusters.append((box, txt, conf))
            if cjk_clusters:
                frame_samples.append((vid_p, ts, vw, vh, cjk_clusters))

    calibrated = tuple(wide_roi)
    best_sample = None
    best_score = -1.0
    if synth_segs:
        y_lo, y_hi, med_h = band_fn(synth_segs)
        dialog_boxes = [
            s["bbox"] for s in synth_segs
            if s.get("bbox") and y_lo <= ((s["bbox"][1] + s["bbox"][3]) / 2.0) <= y_hi
        ]
        if dialog_boxes:
            med_h_val = float(med_h) if med_h else _pct_sorted([b[3] - b[1] for b in dialog_boxes], 50)
            if len(dialog_boxes) >= 3:
                yc_all = [(b[1] + b[3]) / 2.0 for b in dialog_boxes]
                win_w = max(0.10, 3.0 * med_h_val)
                best_cluster = None
                best_key = (-1, -1.0)
                for yc_ref in sorted(set(yc_all)):
                    lo = yc_ref
                    hi = yc_ref + win_w
                    grp = [b for b, yc in zip(dialog_boxes, yc_all) if lo <= yc <= hi]
                    if grp:
                        grp_med_yc = _pct_sorted([(b[1] + b[3]) / 2.0 for b in grp], 50)
                        key = (len(grp), grp_med_yc)
                        if key > best_key:
                            best_key = key
                            best_cluster = grp
                if best_cluster and len(best_cluster) >= min(3, max(2, len(dialog_boxes) // 2)):
                    if len(best_cluster) >= max(2, len(dialog_boxes) // 2):
                        dialog_boxes = best_cluster

            if len(dialog_boxes) >= 4:
                y_min = _pct_sorted([b[1] for b in dialog_boxes], 10)
                y_max = _pct_sorted([b[3] for b in dialog_boxes], 90)
            else:
                y_min = min(b[1] for b in dialog_boxes)
                y_max = max(b[3] for b in dialog_boxes)
            pad_top = min(0.055, 1.15 * med_h_val)
            pad_bot = 0.55 * med_h_val
            y_top = round(max(0.0, float(y_min) - pad_top), 4)
            y_bot = round(min(1.0, float(y_max) + pad_bot), 4)
            max_roi_h = max(0.18, min(0.26, 4.5 * med_h_val))
            if (y_bot - y_top) > max_roi_h:
                med_yc = _pct_sorted([(b[1] + b[3]) / 2.0 for b in dialog_boxes], 50)
                y_top = round(max(0.0, med_yc - max_roi_h * 0.55), 4)
                y_bot = round(min(1.0, y_top + max_roi_h), 4)
                if (y_bot - y_top) < max_roi_h:
                    y_top = round(max(0.0, y_bot - max_roi_h), 4)
            if (y_bot - y_top) >= 0.06:
                calibrated = (0.04, y_top, 0.96, y_bot)

        for vid_p, ts, vw, vh, cjk_clusters in frame_samples:
            for box, txt, conf in cjk_clusters:
                yc = (box[1] + box[3]) / 2.0
                if y_lo <= yc <= y_hi:
                    score = conf * min(len(txt), 12)
                    if score > best_score:
                        best_score = score
                        best_sample = (vid_p, ts, vw, vh)

    if best_sample is None:
        v0, d0, w0, h0 = sample_vids[0]
        best_sample = (v0, d0 * 0.5, w0, h0)

    saved_preview = ""
    if preview_path:
        try:
            saved_preview = _draw_roi_preview(*best_sample, calibrated, preview_path) or ""
        except Exception as e:
            _log(f"[roi] gagal simpan roi_preview.jpg: {e}")

    if ctx_path:
        try:
            import yaml
            payload = dict(existing) if isinstance(existing, dict) else {"locked": False}
            payload["roi"] = list(calibrated)
            payload.setdefault("roi_locked", False)
            os.makedirs(os.path.dirname(os.path.abspath(ctx_path)), exist_ok=True)
            tmp = ctx_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False)
            os.replace(tmp, ctx_path)
        except Exception as e:
            _log(f"[roi] gagal simpan ROI ke drama_context.yaml: {e}")

    _log(f"[roi] kalibrasi selesai: {calibrated} (deteksi={len(synth_segs)})")
    return calibrated, saved_preview


def suggest_calibration_timestamps(dur, n=8):
    d = max(0.0, float(dur or 0.0))
    if d <= 1.0:
        return [round(d * 0.5, 2)]
    cnt = max(2, int(n or 8))
    t0 = d * 0.08
    t1 = d * 0.92
    step = (t1 - t0) / max(1, cnt - 1)
    return [round(t0 + i * step, 2) for i in range(cnt)]


def render_roi_preview_bytes(vid_path, ts, vw, vh, roi, max_w=420, cached_rgb=None):
    import io
    from PIL import Image, ImageDraw

    frame = cached_rgb
    if frame is None:
        frame = _extract_frame_rgb(vid_path, ts, crop_rect=None, vw=vw, vh=vh)
    if frame is None:
        return None, None

    h_f, w_f = frame.shape[:2]
    r = _valid_roi_vals(roi) or WIDE_ROI
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    x0 = int(round(r[0] * w_f))
    y0 = int(round(r[1] * h_f))
    x1 = int(round(r[2] * w_f))
    y1 = int(round(r[3] * h_f))
    line_w = max(3, int(round(min(w_f, h_f) * 0.004)))
    draw.line([(0, y0), (w_f, y0)], fill=(255, 80, 80), width=max(1, line_w // 2))
    draw.line([(0, y1), (w_f, y1)], fill=(255, 80, 80), width=max(1, line_w // 2))
    draw.rectangle([x0, y0, x1, y1], outline=(255, 0, 0), width=line_w)

    if max_w and w_f > int(max_w):
        nw = int(max_w)
        nh = max(2, int(round(h_f * (nw / float(w_f)))))
        img = img.resize((nw, nh), Image.BILINEAR)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue(), frame


def save_roi_to_context(base_out_dir, roi, roi_locked=True, preview_jpg_bytes=None, log_fn=None):
    _log = log_fn or globals().get("dlog") or (lambda _m: None)
    valid = _valid_roi_vals(roi)
    if valid is None:
        raise ValueError(f"ROI tidak valid: {roi}")

    if base_out_dir:
        ctx_path = os.path.join(base_out_dir, "drama_context.yaml")
        import yaml
        existing = {}
        if os.path.exists(ctx_path):
            try:
                with open(ctx_path, encoding="utf-8") as f:
                    existing = yaml.safe_load(f) or {}
            except Exception:
                existing = {}
        payload = dict(existing) if isinstance(existing, dict) else {"locked": False}
        payload["roi"] = list(valid)
        payload["roi_locked"] = bool(roi_locked)
        os.makedirs(os.path.dirname(os.path.abspath(ctx_path)), exist_ok=True)
        tmp = ctx_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False)
        os.replace(tmp, ctx_path)

        if preview_jpg_bytes:
            prev_p = os.path.join(base_out_dir, "roi_preview.jpg")
            with open(prev_p, "wb") as pf:
                pf.write(preview_jpg_bytes)

    _log(f"[roi] ROI disimpan: {valid} (roi_locked={bool(roi_locked)})")
    return valid


def unlock_and_reprobe_roi(videos, base_out_dir, engine_fn, n_frames=18,
                           wide_roi=WIDE_ROI, min_conf=0.55, log_fn=None):
    if base_out_dir:
        ctx_path = os.path.join(base_out_dir, "drama_context.yaml")
        if os.path.exists(ctx_path):
            try:
                import yaml
                with open(ctx_path, encoding="utf-8") as f:
                    data = yaml.safe_load(f) or {}
                if isinstance(data, dict) and (data.get("roi_locked") or "roi" in data):
                    data["roi_locked"] = False
                    data.pop("roi", None)
                    tmp = ctx_path + ".tmp"
                    with open(tmp, "w", encoding="utf-8") as f:
                        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
                    os.replace(tmp, ctx_path)
            except Exception:
                pass
    return auto_probe_roi(
        videos,
        base_out_dir,
        engine_fn,
        n_frames=n_frames,
        wide_roi=wide_roi,
        min_conf=min_conf,
        force=True,
        log_fn=log_fn,
    )

