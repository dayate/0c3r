import glob, json, os, re, shutil, subprocess, time

from tqdm.auto import tqdm

if "dlog" not in globals():
    def dlog(msg):
        return None

import numpy as np
from PIL import Image

# @include srt_utils.py
# @include namecard.py
# @include media.py
# @include fingerprints.py
# @include multisub.py


_engine = None


def _preload_cuda_libs():
    import ctypes
    import glob
    import sysconfig
    for p in sorted(glob.glob(sysconfig.get_paths()["purelib"] + "/nvidia/*/lib/lib*.so*")):
        try:
            ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


def _assert_cuda():
    import glob
    import os
    import rapidocr
    from onnxruntime import InferenceSession, SessionOptions
    det = glob.glob(os.path.join(os.path.dirname(rapidocr.__file__),
                                 "models", "PP-OCRv6_det_small.onnx"))
    assert det, "model det RapidOCR tidak ketemu"
    s = InferenceSession(det[0], SessionOptions(),
                         providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert "CUDAExecutionProvider" in s.get_providers(), \
        "CUDA EP terdaftar tapi session jatuh ke CPU — cek install cell (ORT vs CUDA)"


def _silence_rapidocr():
    import logging
    _lg = logging.getLogger("RapidOCR")
    _lg.setLevel(logging.ERROR)
    for _h in _lg.handlers:
        try:
            _h.setLevel(logging.ERROR)
        except Exception:
            pass


def get_engine():
    global _engine
    if _engine is None:
        use_cuda = globals().get("OCR_ENGINE", "rapidocr3-gpu") == "rapidocr3-gpu"
        if use_cuda:
            _preload_cuda_libs()
            _assert_cuda()
        from rapidocr import RapidOCR
        _engine = RapidOCR(params={"EngineConfig.onnxruntime.use_cuda": use_cuda})
        _silence_rapidocr()
        import onnxruntime as ort
        dlog(f"[ocr] ONNX providers tersedia: {ort.get_available_providers()}")
    return _engine


fingerprint = ocr_fingerprint


def _pil_resample():
    flt = str(globals().get("OCR_RESIZE_FILTER", "lanczos")).lower()
    return Image.BILINEAR if flt == "bilinear" else Image.LANCZOS


def upscale_crop(crop_arr, cw, ch, scale=None):
    up = int(UPSCALE if scale is None else scale)
    if up <= 1:
        return crop_arr
    return np.asarray(Image.fromarray(crop_arr).resize((cw * up, ch * up), _pil_resample()))


def load_crop(source, do_upscale=True, upscale=None, roi=None):
    if isinstance(source, (str, os.PathLike)):
        img = Image.open(source).convert("RGB")
    else:
        img = Image.fromarray(source)
    w, h = img.size
    if MAX_WIDTH and w > MAX_WIDTH:
        img = img.resize((MAX_WIDTH, int(h * MAX_WIDTH / w)), Image.LANCZOS)
        w, h = img.size
    r = roi if roi is not None else ROI
    crop = img.crop((int(w * r[0]), int(h * r[1]), int(w * r[2]), int(h * r[3])))
    cw, ch = crop.size

    a = np.asarray(crop, dtype=np.uint8)
    gate = True
    if TEXT_GATE:
        mx = a.max(axis=2)
        mn = a.min(axis=2)
        bright = ((mx > 235) & ((mx - mn) < 40)).mean() * 100
        gate = bool(bright >= TEXT_GATE_MIN_BRIGHT)

    thumb = np.asarray(crop.convert("L").resize((64, 16), Image.BILINEAR), dtype=np.uint8)
    up = int(UPSCALE if upscale is None else upscale)
    if do_upscale and gate and up > 1:
        arr = np.asarray(crop.resize((cw * up, ch * up), _pil_resample()))
    else:
        arr = a
    return arr, w, h, cw, ch, gate, thumb


def roi_sama(a, b, ambang=None):
    if a is None or b is None or a.shape != b.shape:
        return False
    if ambang is None:
        ambang = float(globals().get("FRAME_DEDUPE_THRESHOLD", 2.0))
    return float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16)))) < ambang


def _bbox(quads, up, cw, ch):
    xs = [float(p[0]) / up for q in quads for p in q]
    ys = [float(p[1]) / up for q in quads for p in q]
    x0 = ROI[0] + (min(xs) / cw) * (ROI[2] - ROI[0])
    x1 = ROI[0] + (max(xs) / cw) * (ROI[2] - ROI[0])
    y0 = ROI[1] + (min(ys) / ch) * (ROI[3] - ROI[1])
    y1 = ROI[1] + (max(ys) / ch) * (ROI[3] - ROI[1])
    clamp = lambda v: round(min(1.0, max(0.0, v)), 4)
    return [clamp(x0), clamp(y0), clamp(x1), clamp(y1)]


def ocr_batch(engine, frames, upscale=None):
    up = UPSCALE if upscale is None else upscale
    results = []
    for arr, cw, ch in frames:
        out = engine(arr)
        txts = out.txts if out.txts is not None else ()
        scores = out.scores if out.scores is not None else ()
        boxes = out.boxes if out.boxes is not None else ()
        texts, quads = [], []
        for t, s, b in zip(txts, scores, boxes):
            if t and float(s) >= MIN_CONF:
                if _is_name_card_det(str(t).strip(), b, cw, ch):
                    continue
                texts.append(str(t).strip())
                quads.append(b)
        if texts:
            results.append((" ".join(texts), _bbox(quads, up, cw, ch)))
        else:
            results.append(("", None))
    return results


def ocr_batch_clusters(engine, frames, upscale=None, roi=None):
    up = UPSCALE if upscale is None else upscale
    r = roi if roi is not None else ROI
    nc_mode = globals().get("NAMECARD_MODE", "overlay")
    rwords = globals().get("ROLE_WORDS", ())
    results = []
    for arr, cw, ch in frames:
        out = engine(arr)
        clusters = cluster_frame_detections(
            out.txts if out.txts is not None else (),
            out.scores if out.scores is not None else (),
            out.boxes if out.boxes is not None else (),
            up, cw, ch, r,
            min_conf=MIN_CONF,
            namecard_mode=nc_mode,
            role_words=rwords,
        )
        results.append(clusters)
    return results


def _merge_boxes(boxes):
    if not boxes:
        return None
    x0 = max(0.0, min(b[0] for b in boxes))
    y0 = max(0.0, min(b[1] for b in boxes))
    x1 = min(1.0, max(b[2] for b in boxes))
    y1 = min(1.0, max(b[3] for b in boxes))
    if x1 <= x0 or y1 <= y0:
        return None
    return [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]


def _is_valid_overlay_cluster(cl):
    txt = (cl.get("text") or "").strip()
    if not txt or not re.search(r"[\u4e00-\u9fff]", txt):
        return False
    if cl.get("kind") == "namecard":
        return True
    rwords = globals().get("ROLE_WORDS", ())
    gnames = globals().get("GLOSSARY_NAMES", {})
    if any(rw in txt for rw in rwords) or any(nm in txt for nm in gnames):
        return True
    return len(txt) <= 16


def ocr_chunk(vid_path, start, dur, out_json, bar=None, stem="", scan_overlay=False):
    w, h = _frame_shape(vid_path)
    nbytes = w * h * 3
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
           "-i", vid_path, "-vf", f"fps={FPS}", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "pipe:1"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    engine = get_engine()
    t0 = time.time()
    multi = bool(globals().get("MULTI_SUBTITLE", False))
    nc_mode = globals().get("NAMECARD_MODE", "drop")
    ov_roi = globals().get("OVERLAY_ROI", None)
    use_ov = bool(scan_overlay and multi and nc_mode == "overlay" and ov_roi)

    parsed_main = []
    parsed_ov = []
    buf = []
    ov_buf = []
    frame_berteks = 0
    n_dedupe = 0
    nframes = 0
    prev_thumb, prev_out = None, []
    ov_prev_thumb, ov_prev_out = None, []

    def _flush_channel(ch_buf, ch_roi, ch_parsed, prev_setter):
        if not ch_buf:
            return
        gated = [(idx, b) for idx, b in enumerate(ch_buf) if b[5]]
        outs = [[] for _ in ch_buf]
        if gated:
            got = ocr_batch_clusters(engine, [(b[0], b[1], b[2]) for _, b in gated], roi=ch_roi)
            for (idx, _), res in zip(gated, got):
                outs[idx] = res
        for (_arr, _cw, _ch, _fw, _fh, gate), clusters in zip(ch_buf, outs):
            out = list(clusters) if gate else []
            ch_parsed.append(out)
            prev_setter(out)
        ch_buf.clear()

    def _set_main_prev(val):
        nonlocal prev_out
        prev_out = val

    def _set_ov_prev(val):
        nonlocal ov_prev_out
        ov_prev_out = val

    try:
        while True:
            raw = p.stdout.read(nbytes)
            if len(raw) < nbytes:
                break
            nframes += 1
            frame_rgb = np.frombuffer(raw, np.uint8).reshape(h, w, 3)

            arr, _fw, _fh, cw, ch, gate, thumb = load_crop(frame_rgb, do_upscale=False, roi=ROI)
            if gate:
                frame_berteks += 1
            if prev_thumb is not None and roi_sama(thumb, prev_thumb):
                _flush_channel(buf, ROI, parsed_main, _set_main_prev)
                n_dedupe += 1
                parsed_main.append(list(prev_out) if gate else [])
            else:
                prev_thumb = thumb
                if gate:
                    arr = upscale_crop(arr, cw, ch, UPSCALE)
                buf.append((arr, cw, ch, _fw, _fh, gate))
                if len(buf) >= BATCH_SIZE:
                    _flush_channel(buf, ROI, parsed_main, _set_main_prev)

            if use_ov:
                oarr, _ofw, _ofh, ocw, och, ogate, othumb = load_crop(
                    frame_rgb, do_upscale=False, roi=ov_roi)
                if ov_prev_thumb is not None and roi_sama(othumb, ov_prev_thumb):
                    _flush_channel(ov_buf, ov_roi, parsed_ov, _set_ov_prev)
                    parsed_ov.append(list(ov_prev_out) if ogate else [])
                else:
                    ov_prev_thumb = othumb
                    if ogate:
                        oarr = upscale_crop(oarr, ocw, och, UPSCALE)
                    ov_buf.append((oarr, ocw, och, _ofw, _ofh, ogate))
                    if len(ov_buf) >= BATCH_SIZE:
                        _flush_channel(ov_buf, ov_roi, parsed_ov, _set_ov_prev)
            else:
                parsed_ov.append([])

        _flush_channel(buf, ROI, parsed_main, _set_main_prev)
        if use_ov:
            _flush_channel(ov_buf, ov_roi, parsed_ov, _set_ov_prev)
    finally:
        p.stdout.close()
        rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg decode gagal: {os.path.basename(vid_path)} chunk {start:.0f}s")
    t_ocr = time.time() - t0

    parsed_frames = []
    for m_list, o_list in zip(parsed_main, parsed_ov):
        if use_ov:
            ov_cards = [{**c, "kind": "namecard"} for c in o_list if _is_valid_overlay_cluster(c)]
            parsed_frames.append(list(m_list) + ov_cards)
        else:
            parsed_frames.append(list(m_list))
    segs = track_chunk_clusters(parsed_frames, start, dur, FPS, MIN_DUR)

    n_cards = 0
    if nc_mode == "drop":
        segs, n_cards = drop_name_cards(segs)
        if n_cards:
            dlog(f"  [ocr] chunk {start:.0f}-{start + dur:.0f}s kartu nama dibuang: {n_cards}")
    write_json_atomic(out_json, {"start": start, "end": start + dur, "frames": nframes,
                                 "berteks": frame_berteks, "dedupe": n_dedupe,
                                 "fingerprint": fingerprint(), "segments": segs})
    dlog(f"  [ocr] chunk {start:.0f}-{start + dur:.0f}s frames={nframes} "
         f"berteks={frame_berteks} dedupe={n_dedupe} segmen={len(segs)} ocr={t_ocr:.1f}s")
    if bar is not None:
        bar.set_postfix_str(f"{stem} chunk {start:.0f}s {len(segs)} segmen {t_ocr:.1f}s")
    return segs, t_ocr


def ocr_segments(vid_path, dur, bar=None, ep_index=None):
    src_vid = resolve_video_path(vid_path)
    stem = os.path.splitext(os.path.basename(vid_path))[0]
    cdir = os.path.join(WORK_DIR, "chunks", stem)
    os.makedirs(cdir, exist_ok=True)
    fp = fingerprint()
    segs, totals = [], {"ocr": 0.0}
    max_ov_eps = globals().get("OVERLAY_MAX_EPS", 3)
    scan_overlay = bool(
        globals().get("MULTI_SUBTITLE", False)
        and globals().get("NAMECARD_MODE", "drop") == "overlay"
        and globals().get("OVERLAY_ROI", None)
        and (max_ov_eps is None or (ep_index or 1) <= int(max_ov_eps))
    )

    starts, s = [], 0.0
    while s < max(dur, 0.1):
        starts.append(s)
        s += CHUNK_SECONDS

    for start in starts:
        cend = min(start + CHUNK_SECONDS, dur if dur > 0 else start + CHUNK_SECONDS)
        cpath = os.path.join(cdir, f"chunk_{int(start):06d}.json")
        data = None
        if os.path.exists(cpath):
            try:
                with open(cpath, encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("fingerprint") != fp:
                    dlog(f"  [ocr] chunk {start:.0f} tidak cocok config, ulang")
                    data = None
            except Exception:
                data = None
        if data is None:
            got, to = ocr_chunk(src_vid, start, cend - start, cpath, bar=bar,
                                stem=stem, scan_overlay=scan_overlay)
            segs.extend(got)
            totals["ocr"] += to
        else:
            dlog(f"  [ocr] chunk {start:.0f} sudah ada, dilewati")
            if bar is not None:
                bar.set_postfix_str(f"{stem} chunk {start:.0f}s skip")
            segs.extend(data.get("segments", []))

    segs.sort(key=lambda x: x["start"])
    return segs, totals


def ocr_episode(vid_path, i=None, total=None, bar=None):
    stem = os.path.splitext(os.path.basename(vid_path))[0]
    ep_json = os.path.join(PER_EP_DIR, f"{stem}_ocr.json")
    out_zh_srt = os.path.join(PER_EP_DIR, f"{stem}_zh.srt")
    tag = f"{i}/{total} " if i is not None else ""
    if os.path.exists(ep_json):
        try:
            with open(ep_json, encoding="utf-8") as f:
                _old = json.load(f)
            if _old.get("fingerprint") == fingerprint():
                dlog(f"[ocr] {tag}{stem}: skip (json ada, config sama)")
                if bar is not None:
                    bar.set_postfix_str(f"{stem} skip")
                return _old.get("segments", []), _old.get("duration", 0.0), \
                    _old.get("width", 0), _old.get("height", 0)
            dlog(f"[ocr] {tag}{stem}: config berubah, ulang OCR")
        except Exception:
            dlog(f"[ocr] {tag}{stem}: json rusak, ulang OCR")
    check_dir = globals().get("WORK_DIR") or "."
    if os.path.exists(check_dir) and shutil.disk_usage(check_dir).free / 1e9 < 3.0:
        raise RuntimeError(f"Disk bebas di {check_dir} < 3 GB — hentikan sebelum OCR {stem}")
    dur, vw, vh = probe(vid_path)
    dlog(f"[ocr] {tag}{stem} | {dur:.1f}s {vw}x{vh}")
    if bar is not None:
        bar.set_postfix_str(f"{stem} {dur:.0f}s")
    segs, totals = ocr_segments(vid_path, dur, bar=bar, ep_index=i)
    segs, trk_info = classify_episode_tracks(
        segs,
        dialog_band_override=globals().get("DIALOG_BAND", None),
        multi_subtitle=bool(globals().get("MULTI_SUBTITLE", False)),
        namecard_mode=globals().get("NAMECARD_MODE", "drop"),
        ctx_names=globals().get("GLOSSARY_NAMES", {}),
        role_words=globals().get("ROLE_WORDS", ()),
    )
    if "STAGE_TIMES" in globals():
        STAGE_TIMES["ocr"] = STAGE_TIMES.get("ocr", 0.0) + totals["ocr"]
    write_json_atomic(ep_json, {
        "episode": stem, "video_file": os.path.basename(vid_path),
        "duration": round(dur, 3), "width": vw, "height": vh,
        "dialog_band": trk_info["dialog_band"],
        "track_counts": trk_info["counts"],
        "fingerprint": fingerprint(), "segments": segs})
    write_srt(segs, out_zh_srt, "text_zh")
    _cnt = trk_info["counts"]
    dlog(f"[ocr] {tag}{stem}: {len(segs)} segmen (dialog={_cnt.get('dialog', 0)} "
         f"secondary={_cnt.get('secondary', 0)} namecard={_cnt.get('namecard', 0)} "
         f"bg_drop={trk_info['dropped_bg']}) | ocr={totals['ocr']:.1f}s")
    if bar is not None:
        bar.set_postfix_str(f"{stem} {len(segs)} segmen {totals['ocr']:.1f}s")
    return segs, dur, vw, vh


videos = list_episode_videos(EPISODES_DIR, MAX_EPISODES)

_t_ocr0 = time.time()
_n_ocr_seg = 0
if MAX_EPISODES > 0 and globals().get("PARALLEL_OCR_WHISPER", False):
    dlog(f"[ocr] mode paralel aktif ({len(videos)} episode): dijalankan bersamaan di cell Whisper")
    _ocr_summary = f"[ocr] mode paralel aktif ({len(videos)} episode): lanjut ke cell Whisper (5b)"
else:
    dlog(f"[ocr] {len(videos)} episode (maks {MAX_EPISODES})")
    _ocr_bar = tqdm(videos, desc="[ocr]", total=len(videos))
    for i, vid_path in enumerate(_ocr_bar, 1):
        _ocr_bar.set_postfix_str(os.path.basename(vid_path))
        _segs, _d, _w, _h = ocr_episode(vid_path, i, len(videos), bar=_ocr_bar)
        _n_ocr_seg += len(_segs)
    _dt_ocr = time.time() - _t_ocr0
    if "STAGE_TIMES" in globals():
        STAGE_TIMES["ocr"] = _dt_ocr
    _ocr_summary = f"[ocr] selesai: {len(videos)} episode, {_n_ocr_seg} segmen, {_dt_ocr:.1f} dtk"
print(_ocr_summary, flush=True)
