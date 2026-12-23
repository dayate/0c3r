import concurrent.futures, glob, json, os, shutil, subprocess, time
import re as _re

from tqdm import tqdm

if "dlog" not in globals():
    def dlog(msg):
        return None

# @include require.py
# @include srt_utils.py
# @include namecard.py
# @include media.py
# @include multisub.py
require("normalize_segments", "Validator SRT")
require("assert_valid_segments", "Validator SRT")


def run_ffmpeg(cmd, dur, tag, bar=None, stem=""):
    full = cmd[:-1] + ["-progress", "pipe:1", "-nostats", cmd[-1]]
    t0 = time.time()
    p = subprocess.Popen(full, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, bufsize=1)
    step = max(1, PROGRESS_PCT)
    nxt = step
    for line in p.stdout:
        if not line.startswith("out_time_us="):
            continue
        try:
            sec = int(line.split("=", 1)[1]) / 1e6
        except ValueError:
            continue
        if dur > 0 and sec * 100 / dur >= nxt:
            _pct = min(100, int(sec * 100 / dur))
            _elapsed = time.time() - t0
            dlog(f"  [{tag}] {_pct}% posisi video ({_elapsed:.1f}s berlalu)")
            if bar is not None:
                bar.set_postfix_str(f"{stem} {_pct}% {sec:.1f}s", refresh=False)
            nxt += step
    err = (p.stderr.read() or "").strip()
    p.wait()
    return p.returncode, err, time.time() - t0


def _pct(vals, q):
    v = sorted(vals)
    if len(v) == 1:
        return v[0]
    i = (len(v) - 1) * q / 100.0
    lo, hi = int(i), min(int(i) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (i - lo)


def compute_band(segs, vh):
    dialog_boxes = [s["bbox"] for s in segs
                    if s.get("bbox") and (s.get("track") or "dialog") == "dialog"]
    boxes = dialog_boxes or [s["bbox"] for s in segs if s.get("bbox")]
    if not boxes:
        return None
    mh = _pct([b[3] - b[1] for b in boxes], 50)
    mw = _pct([b[2] - b[0] for b in boxes], 50)
    keep = [b for b in boxes if (b[3] - b[1]) <= 1.6 * mh and (b[2] - b[0]) >= 0.4 * mw]
    if len(keep) < max(3, len(boxes) // 2):
        keep = boxes
    if len(keep) >= 8:
        y0, y1 = _pct([b[1] for b in keep], 10), _pct([b[3] for b in keep], 90)
    else:
        y0, y1 = min(b[1] for b in keep), max(b[3] for b in keep)
    x0 = max(0.0, min(b[0] for b in keep) - BLUR_PAD_X)
    x1 = min(1.0, max(b[2] for b in keep) + BLUR_PAD_X)
    y0 = max(0.0, y0 - BLUR_PAD_Y)
    y1 = min(1.0, y1 + BLUR_PAD_Y)
    if (x1 - x0) <= 0.05 or (y1 - y0) * vh < 24:
        return None
    return (x0, y0, x1, y1)


def _rect(b, vw, vh):
    x = max(0, int(b[0] * vw)) // 2 * 2
    y = max(0, int(b[1] * vh)) // 2 * 2
    w = max(16, int((b[2] - b[0]) * vw) // 2 * 2)
    h = max(16, int((b[3] - b[1]) * vh) // 2 * 2)
    return x, y, min(w, vw - x), min(h, vh - y)


def build_blur(segs, band, vw, vh, mode):
    if mode == "none":
        return None, None

    def blur(h):
        r = max(2, min(BLUR_RADIUS, h // 2 - 1))
        return (f"boxblur=luma_radius={r}:luma_power=3:"
                f"chroma_radius={max(1, r // 2)}:chroma_power=2")

    if mode == "dynamic":
        max_seg = globals().get("BLUR_MAX_SEGMENTS", 120)
        if len(segs) > max_seg:
            dlog(f"  [blur] WARNING {len(segs)} segmen > {max_seg}: "
                 "mode dynamic dialihkan ke static untuk cegah kehabisan memori")
            mode = "static"

    if mode == "dynamic":
        chain, cur = [], "[0:v]"
        fy = fh = None
        if band:
            _, fy, _, fh = _rect(band, vw, vh)
        for i, s in enumerate(segs):
            b = s.get("bbox")
            if b:
                x, y, w, h = _rect(b, vw, vh)
                _px = max(4, int(BLUR_PAD_X * vw))
                x = max(0, x - _px)
                w = min(vw - x, w + 2 * _px)
                if fy is not None:
                    y, h = fy, fh
                    w = max(16, min(x + w, vw) - x)
            elif band:
                x, y, w, h = _rect(band, vw, vh)
            else:
                continue
            t0 = max(0.0, float(s["start"]) - BLUR_TIME_PAD)
            t1 = float(s["end"]) + BLUR_TIME_PAD
            chain.append(
                f"{cur}split=2[bi{i}][vm{i}];[bi{i}]crop={w}:{h}:{x}:{y},{blur(h)}[bb{i}];"
                f"[vm{i}][bb{i}]overlay={x}:{y}:enable='between(t,{t0:.3f},{t1:.3f})'[o{i}]")
            cur = f"[o{i}]"
        return (";".join(chain), cur) if chain else (None, None)

    if not band:
        return None, None
    x, y, w, h = _rect(band, vw, vh)
    if ALWAYS_BLUR:
        return (f"[0:v]split=2[main][cut];[cut]crop={w}:{h}:{x}:{y},{blur(h)}[b];"
                f"[main][b]overlay={x}:{y}[bg]", "[bg]")
    win = "+".join(f"between(t,{s['start']},{s['end']})" for s in segs if s.get("bbox"))
    if not win:
        return None, None
    return (f"[0:v]split=2[main][cut];[cut]crop={w}:{h}:{x}:{y},{blur(h)}[b];"
            f"[main][b]overlay={x}:{y}:enable='{win}'[bg]", "[bg]")


def _sub_path(p):
    return (p.replace("\\", "/")
            .replace(":", "\\:")
            .replace("'", "\\'")
            .replace("[", "\\[")
            .replace("]", "\\]")
            .replace(",", "\\,")
            .replace(";", "\\;"))


def _ass_time(t):
    t = max(0.0, float(t))
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def write_ass(segs, path, vw, vh, font_size, margin_v, blur_mode="none", band=None,
              sub_pos_mode=None, outline=2):
    pos_mode = globals().get("SUB_POS_MODE", "below_zh") if sub_pos_mode is None else sub_pos_mode
    content = build_ass_content(
        segs, vw, vh, FONT_NAME, font_size, margin_v,
        blur_mode=blur_mode, band=band,
        sub_pos_mode=pos_mode,
        outline=outline,
    )
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as rf:
                if rf.read() == content:
                    return False
        except OSError:
            pass
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return True


def output_size(vw, vh):
    if not OUTPUT_720P:
        return None
    m = max(vw, vh)
    if m <= 1280:
        return None
    f = 1280.0 / m
    return (max(2, int(round(vw * f / 2.0)) * 2),
            max(2, int(round(vh * f / 2.0)) * 2))


def subtitle_margin_v(mode, band, vw, vh, font_size):
    if mode == "none" or not band:
        return int(vh * 0.06)
    center_y = (band[1] + band[3]) / 2
    return max(8, int(round((1 - center_y) * vh - font_size * 0.55)))


def source_bitrate(path):
    try:
        out = subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=bit_rate", "-of", "csv=p=0", path],
            text=True)
        return int(out.strip())
    except Exception:
        return 800_000


def render_hardsub(vid_path, out_mp4, segs, vw, vh, mode=None, bar=None, stem="",
                   dur=None, use_nvenc=None):
    mode = mode or BLUR_MODE
    stem = stem or os.path.splitext(os.path.basename(vid_path))[0]
    src_vid = resolve_video_path(vid_path)
    out_size = output_size(vw, vh)
    dlog("  [render] ukuran output "
         + (f"{out_size[0]}x{out_size[1]}" if out_size else "asli"))
    use_nvenc = has_nvenc() if use_nvenc is None else bool(use_nvenc)
    dur = float(dur) if dur is not None else probe(src_vid)[0]
    band = compute_band(segs, vh)
    dlog(f"  [blur] band={tuple(round(v, 3) for v in band) if band else None} mode={mode} "
         f"segmen={sum(1 for s in segs if s.get('bbox'))} radius={BLUR_RADIUS} "
         f"always={ALWAYS_BLUR}")

    font_size = max(20, round(vw * 0.042))
    margin_v = subtitle_margin_v(mode, band, vw, vh, font_size)

    ass_path = os.path.join(scratch_dir("ass"), os.path.splitext(os.path.basename(out_mp4))[0] + ".ass")
    write_ass(segs, ass_path, vw, vh, font_size, margin_v, blur_mode=mode, band=band)
    _pe_dir = globals().get("PER_EP_DIR")
    if _pe_dir and os.path.isdir(_pe_dir):
        shutil.copy2(ass_path, os.path.join(_pe_dir, f"{stem}_id.ass"))
    nsub = sum(1 for s in segs if (s.get("text_id") or "").strip())
    dlog(f"  [sub] {nsub} baris font={font_size} margin_v={margin_v}")
    sub = f"ass=filename='{_sub_path(ass_path)}'"

    if mode == "none":
        dlog("  [blur] mode=none, tanpa blur (V0)")
        blur_prefix, bg_label = None, None
    else:
        blur_prefix, bg_label = build_blur(segs, band, vw, vh, mode) if band else (None, None)
    audio_args = uniform_audio_args(bitrate=str(globals().get("AUDIO_BITRATE", "96k") or "96k"))
    if blur_prefix and bg_label:
        if out_size:
            fc = f"{blur_prefix};{bg_label}{sub}[v];[v]scale={out_size[0]}:{out_size[1]}[vout]"
            vmap = "[vout]"
        else:
            fc = f"{blur_prefix};{bg_label}{sub}[v]"
            vmap = "[v]"
        tail_args = ["-filter_complex", fc, "-map", vmap, "-map", "0:a?"] + audio_args
    else:
        if mode != "none":
            if band:
                dlog("  [blur] build_blur gagal, fallback tanpa blur")
            else:
                dlog("  [blur] tidak ada bbox teks, blur dilewati")
        vf = f"{sub},scale={out_size[0]}:{out_size[1]}" if out_size else sub
        tail_args = ["-vf", vf, "-map", "0:v:0", "-map", "0:a?"] + audio_args

    base_args = ["ffmpeg", "-y", "-v", "error", "-i", src_vid] + tail_args
    hw_args = ["ffmpeg", "-y", "-v", "error", "-hwaccel", "cuda", "-i", src_vid] + tail_args

    codec = str(globals().get("VIDEO_CODEC", "hevc")).lower()
    bfactor = float(globals().get("BITRATE_FACTOR", 0) or 0)
    cq_cfg = globals().get("NVENC_CQ", None)
    cq = int(cq_cfg) if cq_cfg is not None else (31 if codec == "hevc" else 27)
    nv_preset = str(globals().get("NVENC_PRESET", "p5") or "p5")
    nv_hwaccel = bool(use_nvenc and globals().get("NVENC_HWACCEL", True))
    maxrate_factor = float(globals().get("NVENC_MAXRATE_FACTOR", 2.0) or 0)
    min_maxrate = int(globals().get("NVENC_MIN_MAXRATE", 1_200_000) or 1_200_000)

    def _nvenc_aq_flags(enc_name):
        flags = ["-spatial-aq", "1", "-aq-strength", "8", "-rc-lookahead", "20", "-bf", "3", "-b_ref_mode", "middle"]
        if enc_name == "h264_nvenc":
            flags.extend(["-temporal-aq", "1"])
        return flags

    variants = []
    if bfactor > 0:
        src_br = source_bitrate(src_vid)
        target_br = max(400_000, int(src_br * bfactor))
        br_flags = ["-b:v", str(target_br),
                    "-maxrate", str(int(target_br * 1.5)),
                    "-bufsize", str(int(target_br * 3))]
        if use_nvenc:
            nv_enc = "hevc_nvenc" if codec == "hevc" else "h264_nvenc"
            enc_nv = ["-c:v", nv_enc, "-preset", nv_preset, "-rc", "vbr", "-cq", str(cq)] + _nvenc_aq_flags(nv_enc) + br_flags
            if nv_hwaccel:
                variants.append((True, enc_nv))
            variants.append((False, enc_nv))
        variants.append((False, ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(CRF)] + br_flags))
    else:
        if use_nvenc:
            nv_enc = "hevc_nvenc" if codec == "hevc" else "h264_nvenc"
            cap_flags = []
            if maxrate_factor > 0:
                src_br = source_bitrate(src_vid)
                cap_br = max(min_maxrate, int(src_br * maxrate_factor))
                cap_flags = ["-maxrate", str(cap_br), "-bufsize", str(cap_br * 2)]
            enc_nv = ["-c:v", nv_enc, "-preset", nv_preset, "-rc", "vbr", "-cq", str(cq), "-b:v", "0"] + _nvenc_aq_flags(nv_enc) + cap_flags
            if nv_hwaccel:
                variants.append((True, enc_nv))
            variants.append((False, enc_nv))
        variants.append((False, ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(CRF)]))

    render_dir = scratch_dir("render")
    out_dir = os.path.dirname(os.path.abspath(out_mp4))
    os.makedirs(out_dir, exist_ok=True)
    use_local_tmp = out_dir != os.path.abspath(render_dir)
    tmp_mp4 = os.path.join(render_dir, os.path.basename(out_mp4)) if use_local_tmp else out_mp4

    for use_hw, enc in variants:
        full = (hw_args if use_hw else base_args) + enc + ["-movflags", "+faststart", tmp_mp4]
        _hw_tag = "cuda" if use_hw else "cpu"
        _pr_tag = nv_preset if "nvenc" in enc[1] else "veryfast"
        dlog(f"  [render] enc={enc[1]} hwdec={_hw_tag} preset={_pr_tag}")
        if bar is not None:
            bar.set_postfix_str(f"{stem} {enc[1]}", refresh=False)
        rc, err, t_enc = run_ffmpeg(full, dur, "render", bar=bar, stem=stem)
        if rc == 0 and os.path.exists(tmp_mp4) and os.path.getsize(tmp_mp4) > 0:
            if use_local_tmp:
                shutil.move(tmp_mp4, out_mp4)
            src_mb = os.path.getsize(src_vid) / 1e6
            out_mb = os.path.getsize(out_mp4) / 1e6
            ratio = (out_mb / src_mb) if src_mb > 0 else 0.0
            dlog(f"  [render] ukuran output {out_mb:.1f} MB (source {src_mb:.1f} MB, {ratio:.1f}x)")
            dlog(f"  [render] OK {t_enc:.1f}s ({os.path.getsize(out_mp4) / 1048576:.1f} MB)")
            if bar is not None:
                bar.set_postfix_str(f"{stem} OK {os.path.getsize(out_mp4) / 1048576:.1f} MB {t_enc:.1f}s", refresh=False)
            return enc[1], t_enc
        dlog(f"  [render] {enc[1]} gagal: {err[-300:]}")
        if os.path.exists(tmp_mp4):
            os.remove(tmp_mp4)
    raise RuntimeError("semua encoder gagal")


def _select_track_segments(payload, source="ocr"):
    src = str(source or "ocr").lower()
    if src == "hybrid":
        return payload.get("segments_hybrid") or payload.get("segments", [])
    if src == "asr":
        return payload.get("segments_asr") or payload.get("segments", [])
    return payload.get("segments_ocr") or payload.get("segments", [])


def render_softsub_episode(vid_path, i=None, total=None, bar=None):
    stem = os.path.splitext(os.path.basename(vid_path))[0]
    ep_json = os.path.join(PER_EP_DIR, f"{stem}_ocr.json")
    id_srt = os.path.join(PER_EP_DIR, f"{stem}_id.srt")
    tag = f"{i}/{total} " if i is not None else ""
    if not os.path.exists(ep_json):
        dlog(f"[render] {tag}{stem}: skip (belum OCR)")
        if bar is not None:
            bar.set_postfix_str(f"{stem} skip", refresh=False)
        return None
    with open(ep_json, encoding="utf-8") as f:
        payload = json.load(f)
    ocr_segs = payload.get("segments_ocr") if isinstance(payload.get("segments_ocr"), list) else payload.get("segments", [])
    has_missing_id = any((s.get("text_zh") or "").strip() and not s.get("drop") and not (s.get("text_id") or "").strip() for s in ocr_segs)
    if has_missing_id and not os.path.exists(id_srt):
        dlog(f"[render] {tag}{stem}: skip (belum selesai translate)")
        if bar is not None:
            bar.set_postfix_str(f"{stem} skip", refresh=False)
        return None

    sub_codec = str(globals().get("SOFTSUB_CODEC", "srt") or "srt").lower()
    keep_mkv = bool(globals().get("KEEP_PER_EPISODE_MKV", False))
    eff_codec = "srt" if (sub_codec == "srt" and os.path.isfile(id_srt)) else "ass"
    if eff_codec == "srt" and not keep_mkv:
        dlog(f"[render] {tag}{stem}: skip (softsub SRT siap)")
        if bar is not None:
            bar.set_postfix_str(f"{stem} skip", refresh=False)
        return None

    os.makedirs(PER_EP_DIR, exist_ok=True)
    changed = False
    did_work = False
    hyb_raw = payload.get("segments_hybrid") if isinstance(payload.get("segments_hybrid"), list) else None
    asr_raw = payload.get("segments_asr") if isinstance(payload.get("segments_asr"), list) else None

    if eff_codec == "srt":
        mux_tracks = [(id_srt, "Indonesian (OCR)", True)]
        if hyb_raw:
            hyb_srt = os.path.join(PER_EP_DIR, f"{stem}_id_hybrid.srt")
            if os.path.isfile(hyb_srt):
                mux_tracks.append((hyb_srt, "Indonesian (OCR+ASR)", False))
        if asr_raw:
            asr_srt = os.path.join(PER_EP_DIR, f"{stem}_id_asr.srt")
            if os.path.isfile(asr_srt):
                mux_tracks.append((asr_srt, "Indonesian (ASR)", False))
    else:
        _dur, vw, vh = probe(vid_path)
        if vw <= 0 or vh <= 0:
            vw = int(payload.get("width") or 1080)
            vh = int(payload.get("height") or 1920)
        ocr_norm, _ = normalize_segments(ocr_segs)
        band = compute_band(ocr_norm, vh)
        if not band and isinstance(globals().get("ROI"), (list, tuple)) and len(globals().get("ROI")) == 4:
            r = globals().get("ROI")
            band = (float(r[0]), float(r[1]), float(r[2]), float(r[3]))
        # Clean ASS bottom 9% (no \an8\pos) so mobile players (MX/Nova/VLC) render comfortably below Mandarin
        font_size = max(24, round(vw * 0.048))
        margin_v = int(vh * 0.09)
        ass_ocr = os.path.join(PER_EP_DIR, f"{stem}_id.ass")
        changed |= bool(write_ass(ocr_norm, ass_ocr, vw, vh, font_size, margin_v, blur_mode="none", band=band, sub_pos_mode="bottom", outline=3))
        mux_tracks = [(ass_ocr, "Indonesian (OCR)", True)]
        if hyb_raw:
            hyb_norm, _ = normalize_segments(hyb_raw)
            ass_hyb = os.path.join(PER_EP_DIR, f"{stem}_id_hybrid.ass")
            changed |= bool(write_ass(hyb_norm, ass_hyb, vw, vh, font_size, margin_v, blur_mode="none", band=band, sub_pos_mode="bottom", outline=3))
            mux_tracks.append((ass_hyb, "Indonesian (OCR+ASR)", False))
        if asr_raw:
            asr_norm, _ = normalize_segments(asr_raw)
            ass_asr = os.path.join(PER_EP_DIR, f"{stem}_id_asr.ass")
            changed |= bool(write_ass(asr_norm, ass_asr, vw, vh, font_size, margin_v, blur_mode="none", band=band, sub_pos_mode="bottom", outline=3))
            mux_tracks.append((ass_asr, "Indonesian (ASR)", False))

    if keep_mkv:
        _series_title = resolve_series_title(globals().get("DRAMA_CONTEXT"), globals().get("DRAMA_NAME", ""))
        out_mkv = os.path.join(
            HARDSUB_EP_DIR,
            rendered_softsub_filename(stem, title=_series_title, index=i),
        )
        need_mux = True
        if os.path.isfile(out_mkv) and os.path.getsize(out_mkv) > 0:
            try:
                src_mts = [os.path.getmtime(ep_json)] + [os.path.getmtime(t[0]) for t in mux_tracks if os.path.isfile(t[0])]
                need_mux = os.path.getmtime(out_mkv) < max(src_mts)
            except (OSError, ValueError):
                need_mux = True
        if need_mux:
            ok_mux, mux_err = mux_softsub_mkv(
                ["-i", resolve_video_path(vid_path)],
                out_mkv,
                mux_tracks,
                font_paths=find_noto_sans_fonts() if eff_codec == "ass" else None,
                sub_codec=eff_codec,
            )
            if not ok_mux:
                raise RuntimeError(f"mux softsub MKV gagal untuk {stem}: {mux_err[-300:]}")
            did_work = True

    if not changed and not did_work:
        dlog(f"[render] {tag}{stem}: skip (softsub {eff_codec.upper()} sudah terbaru)")
        if bar is not None:
            bar.set_postfix_str(f"{stem} skip", refresh=False)
        return None
    dlog(f"[render] {tag}{stem}: softsub {eff_codec.upper()} OK ({len(mux_tracks)} track)")
    if bar is not None:
        bar.set_postfix_str(f"{stem} {eff_codec.upper()} {len(mux_tracks)}tr", refresh=False)
    return f"softsub-{eff_codec}", 0.0


def render_episode(vid_path, i=None, total=None, bar=None, use_nvenc=None):
    out_fmt = str(globals().get("OUTPUT_FORMAT", "hardsub") or "hardsub").lower()
    if out_fmt == "softsub":
        return render_softsub_episode(vid_path, i=i, total=total, bar=bar)

    stem = os.path.splitext(os.path.basename(vid_path))[0]
    ep_json = os.path.join(PER_EP_DIR, f"{stem}_ocr.json")
    id_srt = os.path.join(PER_EP_DIR, f"{stem}_id.srt")
    _series_title = resolve_series_title(globals().get("DRAMA_CONTEXT"), globals().get("DRAMA_NAME", ""))
    out_hard_mp4 = os.path.join(
        HARDSUB_EP_DIR,
        rendered_episode_filename(stem, title=_series_title, index=i),
    )
    tag = f"{i}/{total} " if i is not None else ""
    if not os.path.exists(ep_json):
        dlog(f"[render] {tag}{stem}: skip (belum OCR)")
        if bar is not None:
            bar.set_postfix_str(f"{stem} skip", refresh=False)
        return None
    existing_mp4 = find_rendered_episode_path(HARDSUB_EP_DIR, stem, title=_series_title, index=i)
    if existing_mp4:
        srt_newer = bool(
            os.path.exists(id_srt) and (os.path.getmtime(id_srt) > os.path.getmtime(existing_mp4) + 1.0)
        )
        if not srt_newer:
            dlog(f"[render] {tag}{stem}: skip (hardsub ada)")
            if bar is not None:
                bar.set_postfix_str(f"{stem} skip", refresh=False)
            return None
        dlog(f"[render] {tag}{stem}: subtitle lebih baru dari hardsub, render ulang")
    with open(ep_json, encoding="utf-8") as f:
        payload = json.load(f)
    hs_src = str(globals().get("HARDSUB_SOURCE", "ocr") or "ocr").lower()
    segs = _select_track_segments(payload, hs_src)
    has_missing_id = any((s.get("text_zh") or "").strip() and not s.get("drop") and not (s.get("text_id") or "").strip() for s in segs)
    if has_missing_id and not os.path.exists(id_srt):
        dlog(f"[render] {tag}{stem}: skip (belum selesai translate)")
        if bar is not None:
            bar.set_postfix_str(f"{stem} skip", refresh=False)
        return None
    if globals().get("NAMECARD_MODE", "overlay") == "drop":
        segs, _n_cards = drop_name_cards(segs)
    segs, _nstats = normalize_segments(segs)
    assert_valid_segments(segs, where=f"render {stem}")
    dur, vw, vh = probe(vid_path)
    dlog(f"[render] {tag}{stem} | {dur:.1f}s {vw}x{vh} {len(segs)} segmen (source={hs_src})")
    if bar is not None:
        bar.set_postfix_str(f"{stem} {dur:.0f}s", refresh=False)
    enc, t_render = render_hardsub(vid_path, out_hard_mp4, segs, vw, vh, bar=bar, stem=stem,
                                 dur=dur, use_nvenc=use_nvenc)
    dlog(f"[render] {tag}{stem}: OK enc={enc} {t_render:.1f}s")
    if bar is not None:
        bar.set_postfix_str(f"{stem} OK {enc} {t_render:.1f}s", refresh=False)
    return enc, t_render


def render_episodes(videos):
    t_all = time.time()
    _n_rn_proc = 0
    _n_rn_skip = 0
    _use_nvenc_all = has_nvenc()
    _n_rn_workers = max(1, int(globals().get("RENDER_WORKERS", 1) or 1))
    if _n_rn_workers <= 1 or len(videos) <= 1:
        _rn_bar = tqdm(videos, desc="[render]", total=len(videos), mininterval=1.0)
        for i, vid_path in enumerate(_rn_bar, 1):
            _rn_bar.set_postfix_str(os.path.basename(vid_path), refresh=False)
            if render_episode(vid_path, i, len(videos), bar=_rn_bar, use_nvenc=_use_nvenc_all) is not None:
                _n_rn_proc += 1
            else:
                _n_rn_skip += 1
    else:
        dlog(f"[render] mode paralel {_n_rn_workers} worker (nvenc={_use_nvenc_all})")
        _rn_bar = tqdm(total=len(videos), desc=f"[render x{_n_rn_workers}]", mininterval=1.0)
        with concurrent.futures.ThreadPoolExecutor(max_workers=_n_rn_workers) as _rn_ex:
            _rn_futs = {
                _rn_ex.submit(render_episode, vp, idx, len(videos), None, _use_nvenc_all): os.path.basename(vp)
                for idx, vp in enumerate(videos, 1)
            }
            for _fut in concurrent.futures.as_completed(_rn_futs):
                _vp_name = _rn_futs[_fut]
                _res = _fut.result()
                _rn_bar.update(1)
                if _res is not None:
                    _n_rn_proc += 1
                    _rn_bar.set_postfix_str(f"{_vp_name} OK {_res[0]} {_res[1]:.1f}s", refresh=False)
                else:
                    _n_rn_skip += 1
                    _rn_bar.set_postfix_str(f"{_vp_name} skip", refresh=False)
        _rn_bar.close()

    _dt_rn = time.time() - t_all
    if "STAGE_TIMES" in globals():
        STAGE_TIMES["render"] = _dt_rn
    print(f"[render] selesai: {_n_rn_proc} dirender, {_n_rn_skip} dilewati, "
          f"{_dt_rn / 60:.1f} menit", flush=True)


if MAX_EPISODES != 0 and callable(globals().get("ensure_series_on_progress")):
    ensure_series_on_progress("render")

videos = list_episode_videos(EPISODES_DIR, MAX_EPISODES)
dlog(f"[render] {len(videos)} episode (maks {MAX_EPISODES})")
if videos:
    render_episodes(videos)
