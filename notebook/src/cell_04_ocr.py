import glob, json, os, queue, re, shutil, subprocess, threading, time

from tqdm import tqdm

if "dlog" not in globals():
    def dlog(msg):
        return None

import numpy as np
from PIL import Image

# @include srt_utils.py
# @include namecard.py
# @include media.py
# @include fingerprints.py
# @include zh_norm.py
# @include multisub.py
# @include roi_probe.py


_engine = None


_CUDA_PRELOAD_ALLOW = (
    "libcudnn", "libcublas", "libcudart", "libcufft",
    "libcurand", "libcusolver", "libcusparse", "libnvrtc", "libnvjitlink",
)


def _preload_cuda_libs():
    import ctypes
    import glob
    import sysconfig
    for p in sorted(glob.glob(sysconfig.get_paths()["purelib"] + "/nvidia/*/lib/lib*.so*")):
        bn = os.path.basename(p)
        if "nvblas" in bn or not bn.startswith(_CUDA_PRELOAD_ALLOW):
            continue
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
    try:
        assert "CUDAExecutionProvider" in s.get_providers(), (
            "CUDA EP terdaftar tapi session jatuh ke CPU — cek install cell (ORT vs CUDA)"
        )
    finally:
        del s


def _silence_rapidocr():
    import logging
    _lg = logging.getLogger("RapidOCR")
    _lg.setLevel(logging.ERROR)
    for _h in _lg.handlers:
        try:
            _h.setLevel(logging.ERROR)
        except Exception:
            pass


def _inspect_rapidocr_providers(engine):
    def _find_providers(obj, depth=0, seen=None):
        if obj is None or depth > 4:
            return None
        if seen is None:
            seen = set()
        oid = id(obj)
        if oid in seen:
            return None
        seen.add(oid)
        gp = getattr(obj, "get_providers", None)
        if callable(gp):
            try:
                return list(gp())
            except Exception:
                pass
        for attr in ("session", "infer", "ort_session", "predictor", "net"):
            sub = getattr(obj, attr, None)
            if sub is not None:
                found = _find_providers(sub, depth + 1, seen)
                if found is not None:
                    return found
        try:
            items = vars(obj).values()
        except Exception:
            items = ()
        for val in items:
            if val is not None and not isinstance(val, (str, bytes, int, float, bool, list, tuple, dict, set)):
                found = _find_providers(val, depth + 1, seen)
                if found is not None:
                    return found
        return None

    def _prov(comp):
        if comp is None:
            return "?"
        found = _find_providers(comp)
        return found if found is not None else type(comp).__name__

    det_comp = next((getattr(engine, a, None) for a in ("text_det", "text_detector", "det") if getattr(engine, a, None) is not None), None)
    rec_comp = next((getattr(engine, a, None) for a in ("text_rec", "text_recognizer", "rec") if getattr(engine, a, None) is not None), None)
    return _prov(det_comp), _prov(rec_comp)


def get_engine():
    global _engine
    if _engine is None:
        import gc
        use_cuda = globals().get("OCR_ENGINE", "rapidocr3-gpu") == "rapidocr3-gpu"
        ver = str(globals().get("OCR_MODEL_VERSION", "") or "").upper()
        want_key = (use_cuda, ver, float(globals().get("MIN_CONF", 0.55)))
        calib_eng = globals().get("_CALIB_ENGINE")
        if calib_eng is not None and globals().get("_CALIB_ENGINE_KEY") == want_key:
            _engine = calib_eng
            _silence_rapidocr()
            det_p, rec_p = _inspect_rapidocr_providers(_engine)
            dlog(f"[ocr] reuse calib engine: det={det_p} rec={rec_p} version={ver or 'default'}")
            return _engine
        if calib_eng is not None:
            globals()["_CALIB_ENGINE"] = None
            globals()["_CALIB_ENGINE_KEY"] = None
            gc.collect()
        if use_cuda:
            _preload_cuda_libs()
            _assert_cuda()
        from rapidocr import RapidOCR
        params = {
            "Global.use_cls": False,
            "Global.text_score": float(globals().get("MIN_CONF", 0.55)),
            "Det.limit_type": "max",
            "Det.limit_side_len": 960,
            "EngineConfig.onnxruntime.use_cuda": use_cuda,
        }
        if ver == "PPOCRV4":
            try:
                from rapidocr import OCRVersion
                params["Det.ocr_version"] = OCRVersion.PPOCRV4
                params["Rec.ocr_version"] = OCRVersion.PPOCRV4
            except Exception:
                pass
        try:
            _engine = RapidOCR(params=params)
        except Exception:
            try:
                _engine = RapidOCR(params={
                    "Global.use_cls": False,
                    "Det.limit_type": "max",
                    "Det.limit_side_len": 960,
                    "EngineConfig.onnxruntime.use_cuda": use_cuda,
                })
            except Exception:
                _engine = RapidOCR(params={"Global.use_cls": False, "EngineConfig.onnxruntime.use_cuda": use_cuda})
        _silence_rapidocr()
        import onnxruntime as ort
        dlog(f"[ocr] ONNX providers tersedia: {ort.get_available_providers()}")
        det_p, rec_p = _inspect_rapidocr_providers(_engine)
        dlog(f"[ocr] engine sessions: det={det_p} rec={rec_p} version={ver or 'default'} det_limit=max:960")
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


def ocr_batch_clusters(engine, frames, upscale=None, roi=None, timing_acc=None):
    up = UPSCALE if upscale is None else upscale
    r = roi if roi is not None else ROI
    nc_mode = globals().get("NAMECARD_MODE", "overlay")
    rwords = globals().get("ROLE_WORDS", ())
    results = []
    for arr, cw, ch in frames:
        out = engine(arr)
        if timing_acc is not None:
            el = getattr(out, "elapse_list", None)
            if isinstance(el, (list, tuple)) and len(el) >= 1:
                try:
                    timing_acc["det"] = timing_acc.get("det", 0.0) + float(el[0] or 0.0)
                    if len(el) >= 2 and el[-1] is not None:
                        timing_acc["rec"] = timing_acc.get("rec", 0.0) + float(el[-1] or 0.0)
                except (TypeError, ValueError):
                    pass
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


def _open_ffmpeg_raw_pipe(vid_path, start, dur, vf, use_hwaccel=False):
    cmd = ["ffmpeg", "-v", "error"]
    if use_hwaccel:
        cmd.extend(["-hwaccel", "cuda"])
    cmd.extend(["-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", vid_path,
                "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)


def ocr_chunk_v3(vid_path, start, dur, out_json, bar=None, stem="", scan_overlay=False, roi_override=None):
    w, h = _frame_shape(vid_path)
    roi_use = roi_override if roi_override is not None else ROI
    engine = get_engine()
    t0 = time.time()
    multi = bool(globals().get("MULTI_SUBTITLE", False))
    nc_mode = globals().get("NAMECARD_MODE", "drop")
    ov_roi = globals().get("OVERLAY_ROI", None)
    use_ov = bool(scan_overlay and multi and nc_mode == "overlay" and ov_roi)
    fuzzy_min = float(globals().get("TRACK_FUZZY_MIN", 0.85))
    dedupe_thresh = float(globals().get("FRAME_DEDUPE_THRESHOLD", 1.8))

    parsed_main = []
    parsed_ov = []
    frame_berteks = 0
    n_dedupe = 0
    n_eval = 0
    nframes = 0
    timing_acc = {"det": 0.0, "rec": 0.0}

    if not use_ov:
        (cw, ch, cx, cy), eff_roi = compute_crop_rect(w, h, roi_use)
        nbytes = cw * ch * 3
        vf = f"fps={FPS},crop={cw}:{ch}:{cx}:{cy}"
        hw_flag = bool(globals().get("OCR_HWACCEL", False) and has_nvenc())

        def _decode_stream(use_hw):
            nonlocal parsed_main, parsed_ov, frame_berteks, n_dedupe, n_eval, nframes, timing_acc
            parsed_main = []
            parsed_ov = []
            frame_berteks = 0
            n_dedupe = 0
            n_eval = 0
            nframes = 0
            timing_acc = {"det": 0.0, "rec": 0.0}
            p = _open_ffmpeg_raw_pipe(vid_path, start, dur, vf, use_hwaccel=use_hw)
            buf = []
            prev_thumb = None
            prev_out = []

            def _flush_main():
                nonlocal prev_out, n_eval
                if not buf:
                    return
                gated = [(idx, b) for idx, b in enumerate(buf) if b[3]]
                outs = [[] for _ in buf]
                if gated:
                    n_eval += len(gated)
                    got = ocr_batch_clusters(
                        engine, [(b[0], b[1], b[2]) for _, b in gated],
                        roi=eff_roi, timing_acc=timing_acc,
                    )
                    for (idx, _), res in zip(gated, got):
                        outs[idx] = res
                for (_arr, _cw, _ch, gate), clusters in zip(buf, outs):
                    out = list(clusters) if gate else []
                    parsed_main.append(out)
                    parsed_ov.append([])
                    prev_out = out
                buf.clear()

            q = queue.Queue(maxsize=16)
            stop_ev = threading.Event()

            def _reader():
                try:
                    while not stop_ev.is_set():
                        raw = p.stdout.read(nbytes)
                        if len(raw) < nbytes:
                            break
                        while not stop_ev.is_set():
                            try:
                                q.put(raw, timeout=0.2)
                                break
                            except queue.Full:
                                continue
                finally:
                    while True:
                        try:
                            q.put(None, timeout=0.2)
                            break
                        except queue.Full:
                            if stop_ev.is_set():
                                break

            reader_t = threading.Thread(target=_reader, daemon=True)
            reader_t.start()
            try:
                while True:
                    raw = q.get()
                    if raw is None:
                        break
                    nframes += 1
                    crop_rgb = np.frombuffer(raw, np.uint8).reshape(ch, cw, 3)
                    gate = True
                    if TEXT_GATE:
                        mx = crop_rgb.max(axis=2)
                        mn = crop_rgb.min(axis=2)
                        bright = ((mx > 235) & ((mx - mn) < 40)).mean() * 100
                        gate = bool(bright >= TEXT_GATE_MIN_BRIGHT)
                    if gate:
                        frame_berteks += 1
                    thumb = np.asarray(
                        Image.fromarray(crop_rgb).convert("L").resize((64, 16), Image.BILINEAR),
                        dtype=np.uint8,
                    )
                    if prev_thumb is not None and roi_sama(thumb, prev_thumb, ambang=dedupe_thresh):
                        _flush_main()
                        n_dedupe += 1
                        parsed_main.append(list(prev_out) if gate else [])
                        parsed_ov.append([])
                    else:
                        prev_thumb = thumb
                        arr = upscale_crop(crop_rgb, cw, ch, UPSCALE) if (gate and int(UPSCALE) > 1) else crop_rgb
                        buf.append((arr, cw, ch, gate))
                        if len(buf) >= BATCH_SIZE:
                            _flush_main()
                _flush_main()
            finally:
                stop_ev.set()
                while not q.empty():
                    try:
                        q.get_nowait()
                    except queue.Empty:
                        break
                p.stdout.close()
                reader_t.join(timeout=2.0)
                rc_inner = p.wait()
            return rc_inner

        rc = _decode_stream(hw_flag)
        if rc != 0 and hw_flag and nframes == 0:
            dlog("  [ocr] hwaccel cuda gagal, fallback software decode")
            rc = _decode_stream(False)
    else:
        eff_roi = roi_use
        nbytes = w * h * 3
        p = _open_ffmpeg_raw_pipe(vid_path, start, dur, f"fps={FPS}", use_hwaccel=False)
        buf = []
        ov_buf = []
        prev_thumb, prev_out = None, []
        ov_prev_thumb, ov_prev_out = None, []

        def _flush_channel(ch_buf, ch_roi, ch_parsed, prev_setter, count_eval=False):
            nonlocal n_eval
            if not ch_buf:
                return
            gated = [(idx, b) for idx, b in enumerate(ch_buf) if b[5]]
            outs = [[] for _ in ch_buf]
            if gated:
                if count_eval:
                    n_eval += len(gated)
                got = ocr_batch_clusters(
                    engine, [(b[0], b[1], b[2]) for _, b in gated],
                    roi=ch_roi, timing_acc=timing_acc if count_eval else None,
                )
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
                arr, _fw, _fh, cw, ch, gate, thumb = load_crop(frame_rgb, do_upscale=False, roi=roi_use)
                if gate:
                    frame_berteks += 1
                if prev_thumb is not None and roi_sama(thumb, prev_thumb, ambang=dedupe_thresh):
                    _flush_channel(buf, eff_roi, parsed_main, _set_main_prev, count_eval=True)
                    n_dedupe += 1
                    parsed_main.append(list(prev_out) if gate else [])
                else:
                    prev_thumb = thumb
                    if gate and int(UPSCALE) > 1:
                        arr = upscale_crop(arr, cw, ch, UPSCALE)
                    buf.append((arr, cw, ch, _fw, _fh, gate))
                    if len(buf) >= BATCH_SIZE:
                        _flush_channel(buf, eff_roi, parsed_main, _set_main_prev, count_eval=True)

                oarr, _ofw, _ofh, ocw, och, ogate, othumb = load_crop(
                    frame_rgb, do_upscale=False, roi=ov_roi)
                if ov_prev_thumb is not None and roi_sama(othumb, ov_prev_thumb, ambang=dedupe_thresh):
                    _flush_channel(ov_buf, ov_roi, parsed_ov, _set_ov_prev)
                    parsed_ov.append(list(ov_prev_out) if ogate else [])
                else:
                    ov_prev_thumb = othumb
                    if ogate and int(UPSCALE) > 1:
                        oarr = upscale_crop(oarr, ocw, och, UPSCALE)
                    ov_buf.append((oarr, ocw, och, _ofw, _ofh, ogate))
                    if len(ov_buf) >= BATCH_SIZE:
                        _flush_channel(ov_buf, ov_roi, parsed_ov, _set_ov_prev)

            _flush_channel(buf, eff_roi, parsed_main, _set_main_prev, count_eval=True)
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
    segs = track_chunk_clusters_v3(parsed_frames, start, dur, FPS, MIN_DUR, fuzzy_min=fuzzy_min)

    n_cards = 0
    if nc_mode == "drop":
        segs, n_cards = drop_name_cards(segs)
        if n_cards:
            dlog(f"  [ocr] chunk {start:.0f}-{start + dur:.0f}s kartu nama dibuang: {n_cards}")
    write_json_atomic(out_json, {"start": start, "end": start + dur, "frames": nframes,
                                 "berteks": frame_berteks, "evals": n_eval, "dedupe": n_dedupe,
                                 "det_s": round(timing_acc["det"], 3), "rec_s": round(timing_acc["rec"], 3),
                                 "fingerprint": fingerprint(), "segments": segs})
    ms_call = (t_ocr * 1000.0 / n_eval) if n_eval else 0.0
    det_ms = (timing_acc["det"] * 1000.0 / n_eval) if n_eval else 0.0
    rec_ms = (timing_acc["rec"] * 1000.0 / n_eval) if n_eval else 0.0
    dlog(f"  [ocr] chunk {start:.0f}-{start + dur:.0f}s frames={nframes} "
         f"evals={n_eval} dedupe={n_dedupe} segmen={len(segs)} ocr={t_ocr:.1f}s "
         f"({ms_call:.0f}ms/call det={det_ms:.0f}ms rec={rec_ms:.0f}ms)")
    if bar is not None:
        bar.set_postfix_str(f"{stem} chunk {start:.0f}s {len(segs)} segmen {t_ocr:.1f}s", refresh=False)
    return segs, t_ocr


ocr_chunk = ocr_chunk_v3


def ocr_segments(vid_path, dur, bar=None, ep_index=None, roi_override=None, ignore_chunk_cache=False):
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
        if not ignore_chunk_cache and os.path.exists(cpath):
            try:
                with open(cpath, encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("fingerprint") != fp:
                    dlog(f"  [ocr] chunk {start:.0f} tidak cocok config, ulang")
                    data = None
            except Exception:
                data = None
        if data is None:
            got, to = ocr_chunk_v3(src_vid, start, cend - start, cpath, bar=bar,
                                   stem=stem, scan_overlay=scan_overlay, roi_override=roi_override)
            segs.extend(got)
            totals["ocr"] += to
        else:
            dlog(f"  [ocr] chunk {start:.0f} sudah ada, dilewati")
            if bar is not None:
                bar.set_postfix_str(f"{stem} chunk {start:.0f}s skip", refresh=False)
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
                    bar.set_postfix_str(f"{stem} skip", refresh=False)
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
        bar.set_postfix_str(f"{stem} {dur:.0f}s", refresh=False)
    segs, totals = ocr_segments(vid_path, dur, bar=bar, ep_index=i)
    segs, trk_info = classify_episode_tracks(
        segs,
        dialog_band_override=globals().get("DIALOG_BAND", None),
        multi_subtitle=bool(globals().get("MULTI_SUBTITLE", False)),
        namecard_mode=globals().get("NAMECARD_MODE", "drop"),
        ctx_names=globals().get("GLOSSARY_NAMES", {}),
        role_words=globals().get("ROLE_WORDS", ()),
    )
    roi_fallback = False
    wide_roi = globals().get("WIDE_ROI", (0.05, 0.50, 0.95, 0.95))
    if dur > 45.0 and trk_info["counts"].get("dialog", 0) < 3 and tuple(ROI) != tuple(wide_roi):
        dlog(f"[ocr] {tag}{stem}: fallback Wide ROI (dur={dur:.1f}s, dialog={trk_info['counts'].get('dialog', 0)})")
        segs_w, totals_w = ocr_segments(
            vid_path, dur, bar=bar, ep_index=i, roi_override=wide_roi, ignore_chunk_cache=True
        )
        segs_w, trk_w = classify_episode_tracks(
            segs_w,
            dialog_band_override=globals().get("DIALOG_BAND", None),
            multi_subtitle=bool(globals().get("MULTI_SUBTITLE", False)),
            namecard_mode=globals().get("NAMECARD_MODE", "drop"),
            ctx_names=globals().get("GLOSSARY_NAMES", {}),
            role_words=globals().get("ROLE_WORDS", ()),
        )
        totals["ocr"] += totals_w["ocr"]
        if trk_w["counts"].get("dialog", 0) > trk_info["counts"].get("dialog", 0):
            segs, trk_info = segs_w, trk_w
            roi_fallback = True
    segs = [s for s in segs if (s.get("text_zh") or "").strip()]
    if "STAGE_TIMES" in globals():
        STAGE_TIMES["ocr"] = STAGE_TIMES.get("ocr", 0.0) + totals["ocr"]
    write_json_atomic(ep_json, {
        "episode": stem, "video_file": os.path.basename(vid_path),
        "duration": round(dur, 3), "width": vw, "height": vh,
        "dialog_band": trk_info["dialog_band"],
        "track_counts": trk_info["counts"],
        "roi_fallback": roi_fallback,
        "fingerprint": fingerprint(),
        "segments_ocr": segs,
        "segments": segs})
    write_srt(segs, out_zh_srt, "text_zh")
    _cnt = trk_info["counts"]
    dlog(f"[ocr] {tag}{stem}: {len(segs)} segmen (dialog={_cnt.get('dialog', 0)} "
         f"secondary={_cnt.get('secondary', 0)} namecard={_cnt.get('namecard', 0)} "
         f"bg_drop={trk_info['dropped_bg']}) | ocr={totals['ocr']:.1f}s")
    if bar is not None:
        bar.set_postfix_str(f"{stem} {len(segs)} segmen {totals['ocr']:.1f}s", refresh=False)
    return segs, dur, vw, vh


def _detect_cuda_gpu_count():
    if not shutil.which("nvidia-smi"):
        return 0
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=5)
        if r.returncode != 0:
            return 0
        return sum(1 for ln in r.stdout.splitlines() if "GPU " in ln)
    except Exception:
        return 0


def _split_round_robin(items, n_workers):
    n = max(1, int(n_workers))
    buckets = [[] for _ in range(n)]
    for idx, item in enumerate(items):
        buckets[idx % n].append(item)
    return [b for b in buckets if b]


def _pending_ocr_videos(videos):
    fp = fingerprint()
    pending = []
    for v in videos:
        stem = os.path.splitext(os.path.basename(v))[0]
        ep_json = os.path.join(PER_EP_DIR, f"{stem}_ocr.json")
        if os.path.exists(ep_json):
            try:
                with open(ep_json, encoding="utf-8") as f:
                    if json.load(f).get("fingerprint") == fp:
                        continue
            except Exception:
                pass
        pending.append(v)
    return pending


def _run_ocr_multi_gpu(pending_videos, n_workers):
    import inspect, sys
    buckets = _split_round_robin(pending_videos, n_workers)
    mp_dir = scratch_dir("mp_ocr")
    cfg_snap = {
        "PROFILE": globals().get("PROFILE", "kaggle"),
        "OCR_ENGINE": globals().get("OCR_ENGINE", "rapidocr3-gpu"),
        "OCR_MODEL_VERSION": str(globals().get("OCR_MODEL_VERSION", "") or ""),
        "FPS": float(FPS),
        "ROI": list(ROI),
        "WIDE_ROI": list(globals().get("WIDE_ROI", (0.05, 0.50, 0.95, 0.95))),
        "MIN_CONF": float(MIN_CONF),
        "UPSCALE": int(UPSCALE),
        "OCR_RESIZE_FILTER": str(globals().get("OCR_RESIZE_FILTER", "lanczos")),
        "MAX_WIDTH": int(MAX_WIDTH),
        "BATCH_SIZE": int(BATCH_SIZE),
        "MIN_DUR": float(MIN_DUR),
        "TEXT_GATE": bool(TEXT_GATE),
        "TEXT_GATE_MIN_BRIGHT": float(TEXT_GATE_MIN_BRIGHT),
        "FRAME_DEDUPE_THRESHOLD": float(globals().get("FRAME_DEDUPE_THRESHOLD", 1.8)),
        "TRACK_FUZZY_MIN": float(globals().get("TRACK_FUZZY_MIN", 0.85)),
        "OCR_COARSE_STRIDE": int(globals().get("OCR_COARSE_STRIDE", 1)),
        "OCR_WINDOW_FRAMES": int(globals().get("OCR_WINDOW_FRAMES", 60)),
        "OCR_HWACCEL": bool(globals().get("OCR_HWACCEL", False)),
        "CHUNK_SECONDS": int(CHUNK_SECONDS),
        "MULTI_SUBTITLE": bool(globals().get("MULTI_SUBTITLE", False)),
        "NAMECARD_MODE": str(globals().get("NAMECARD_MODE", "drop")),
        "DIALOG_BAND": globals().get("DIALOG_BAND", None),
        "OVERLAY_ROI": list(globals().get("OVERLAY_ROI", (0.05, 0.15, 0.95, 0.55))),
        "OVERLAY_MAX_EPS": globals().get("OVERLAY_MAX_EPS", 3),
        "GLOSSARY_NAMES": dict(globals().get("GLOSSARY_NAMES") or {}),
        "ROLE_WORDS": list(globals().get("ROLE_WORDS") or ()),
        "PER_EP_DIR": PER_EP_DIR,
        "WORK_DIR": WORK_DIR,
        "LOCAL_DIR": globals().get("LOCAL_DIR", ""),
        "LOCAL_EPISODES_DIR": local_episodes_dir(),
    }
    cfg_path = os.path.join(mp_dir, "ocr_worker_cfg.json")
    write_json_atomic(cfg_path, cfg_snap)
    src_file = globals().get("__file__") or ""
    helper_objs = [
        write_srt, write_json_atomic, resolve_existing_path,
        is_name_card, drop_name_cards,
        probe, has_nvenc, _frame_shape, resolve_video_path, scratch_dir,
        ocr_fingerprint, to_simplified, clean_zh_for_match, zh_match_score,
        is_unverified_single_char_noise, is_flash_gibberish, _join_horiz_group_text,
        _fuzzy_zh_sim, cluster_frame_detections, track_chunk_clusters_v3, track_chunk_clusters,
        detect_dialog_band, _is_phone_ui_noise, clean_dialog_ocr_text, is_latin_ocr_noise, classify_episode_tracks,
        compute_crop_rect,
        _preload_cuda_libs, _assert_cuda, _silence_rapidocr, _inspect_rapidocr_providers, get_engine,
        _pil_resample, upscale_crop, load_crop, roi_sama, _bbox,
        ocr_batch, ocr_batch_clusters, _merge_boxes, _is_valid_overlay_cluster,
        _open_ffmpeg_raw_pipe,
        ocr_chunk_v3, ocr_segments, ocr_episode,
    ]
    worker_code_lines = [
        "import glob, json, os, queue, re, shutil, subprocess, sys, threading, time",
        "from collections import Counter",
        "import numpy as np",
        "from PIL import Image",
        "def dlog(msg): pass",
        f"cfg = json.load(open({repr(cfg_path)}, encoding='utf-8'))",
        "globals().update(cfg)",
        "ROI = tuple(ROI); WIDE_ROI = tuple(WIDE_ROI); OVERLAY_ROI = tuple(OVERLAY_ROI)",
        "ROLE_WORDS = tuple(ROLE_WORDS)",
        "def local_episode_path(v): return os.path.join(LOCAL_EPISODES_DIR, os.path.basename(v)) if LOCAL_EPISODES_DIR else (os.path.join(LOCAL_DIR, 'episodes', os.path.basename(v)) if LOCAL_DIR else v)",
        "_SHAPE_CACHE = {}",
        "_engine = None",
        "_OPENCC_CONV = None",
        "_OPENCC_CHECKED = False",
        "_CJK_RE = re.compile(r'[\\u4e00-\\u9fff]')",
        "_CJK_PROBE_RE = _CJK_RE",
        "_VALID_1CHAR_ZH = frozenset('啊嗯哦唉哇哈喂好走滚停别慢等行对是妈爸姐哥弟妹叔姨爷奶谁啥哪懂来去吃喝睡看听想爱恨哭笑疯死救帮请谢')",
        "_NON_ALNUM_CJK_RE = re.compile(r'[^\\w\\u4e00-\\u9fff]+')",
        "_TRACK_ORDER = {'dialog': 0, 'secondary': 1, 'namecard': 2}",
        "_PHONE_UI_WORDS = {'拒绝', '提醒我', '接听', '取消', '确定', '返回', '发送'}",
        "_KEEP_ACRONYMS = frozenset({'CEO','VIP','DNA','APP','ICU','KTV','TV','OK','NO','AI','HR','PR','VP','IT','IP','DJ','MC','PK','VS'})",
        "_UNIT_ALLOW = frozenset({'USD','RMB','CNY','EUR','GBP','JPY','IDR','VIP','CEO','KM','KG','ML','AM','PM','GB','MB','TB'})",
        "_LEAD_NOISE_RE = re.compile(r'^([A-Z]{1,2}|[A-Z]{4,})\\s+(?=[\\u4e00-\\u9fff])')",
        "_TRAIL_NOISE_RE = re.compile(r'(?<=[\\u4e00-\\u9fff。！？?!…])\\s*(?:[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼港澳使领][A-Z][A-Z0-9]{4,6}|\\s+(?:[0-9]|\\d{5,}|[A-Z]{1,2}\\d{4,}|[A-Z0-9]*\\d[A-Z0-9]{3,}|[A-Za-z]*\\d[A-Za-z0-9]{2,}[a-z]|[A-Z]{1,2}|[A-Z]{4,}(?:\\s+[A-Z]{2,})*|\\d+\\.\\d+(?:\\s+[A-Z0-9]{2,})*))$')",
        "_PLATE_GLUED_RE = re.compile(r'[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼港澳使领][A-Z][A-Z0-9]{4,6}')",
    ]
    try:
        for fn_obj in helper_objs:
            worker_code_lines.append(inspect.getsource(fn_obj))
        worker_code_lines.append("fingerprint = ocr_fingerprint")
        worker_code_lines.append("ocr_chunk = ocr_chunk_v3")
        worker_code_lines.append("vids = json.loads(sys.argv[1])")
        worker_code_lines.append("for idx, vp in enumerate(vids, 1): ocr_episode(vp, idx, len(vids))")
    except Exception:
        return False

    worker_py = os.path.join(mp_dir, "ocr_worker.py")
    with open(worker_py, "w", encoding="utf-8") as f:
        f.write("\n\n".join(worker_code_lines))

    procs = []
    for wid, bucket in enumerate(buckets):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(wid % max(1, _detect_cuda_gpu_count()))
        p = subprocess.Popen([sys.executable, worker_py, json.dumps(bucket)], env=env)
        procs.append(p)
    rcs = [p.wait() for p in procs]
    return all(rc == 0 for rc in rcs)


if MAX_EPISODES != 0 and callable(globals().get("ensure_series_on_progress")):
    ensure_series_on_progress("ocr")

videos = list_episode_videos(EPISODES_DIR, MAX_EPISODES)

if MAX_EPISODES > 0 and videos and globals().get("AUTO_PROBE_ROI", True):
    _cal_roi, _ = auto_probe_roi(
        videos, BASE_OUT_DIR, get_engine,
        min_conf=float(globals().get("MIN_CONF", 0.55)), log_fn=dlog,
    )
    ROI = tuple(_cal_roi)

_t_ocr0 = time.time()
_n_ocr_seg = 0
if MAX_EPISODES > 0 and globals().get("WHISPER_ENABLED", False) and globals().get("PARALLEL_OCR_WHISPER", False):
    dlog(f"[ocr] mode paralel OCR+Whisper aktif ({len(videos)} episode): dijalankan bersamaan di cell Whisper")
    _ocr_summary = f"[ocr] mode paralel aktif ({len(videos)} episode): lanjut ke cell Whisper (5b)"
else:
    _pending_cnt_before = len(_pending_ocr_videos(videos))
    _workers = int(globals().get("OCR_WORKERS", 1) or 1)
    _gpu_cnt = _detect_cuda_gpu_count() if _workers > 1 else 0
    _pending_vids = _pending_ocr_videos(videos) if (_workers > 1 and _gpu_cnt >= 2) else []
    if _workers > 1 and _gpu_cnt >= 2 and len(_pending_vids) > 1:
        dlog(f"[ocr] mode multi-GPU {_gpu_cnt}x T4: {len(_pending_vids)} episode paralel")
        _ok_mp = _run_ocr_multi_gpu(_pending_vids, min(_workers, _gpu_cnt))
        if not _ok_mp:
            dlog("[ocr] fallback ke single-GPU loop setelah worker error")
    dlog(f"[ocr] {len(videos)} episode (maks {MAX_EPISODES})")
    _ocr_bar = tqdm(videos, desc="[ocr]", total=len(videos), mininterval=1.0)
    for i, vid_path in enumerate(_ocr_bar, 1):
        _ocr_bar.set_postfix_str(os.path.basename(vid_path), refresh=False)
        _segs, _d, _w, _h = ocr_episode(vid_path, i, len(videos), bar=_ocr_bar)
        _n_ocr_seg += len(_segs)
    _dt_ocr = time.time() - _t_ocr0
    if "STAGE_TIMES" in globals() and (_pending_cnt_before > 0 or not STAGE_TIMES.get("ocr", 0.0)):
        STAGE_TIMES["ocr"] = _dt_ocr
    _ocr_summary = f"[ocr] selesai: {len(videos)} episode, {_n_ocr_seg} segmen, {_dt_ocr:.1f} dtk"
print(_ocr_summary, flush=True)
