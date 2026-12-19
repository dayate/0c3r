import logging
import os

if "dlog" not in globals():
    def dlog(msg):
        return None

# @include srt_utils.py
# @include media.py
# @include namecard.py
# @include zh_norm.py
# @include multisub.py
# @include drama_context.py
# @include roi_probe.py

_CALIB_ENGINE = None
_CALIB_ENGINE_KEY = None


def _local_sample_video(vp):
    local_dir = globals().get("LOCAL_DIR")
    if not local_dir or not vp or not os.path.isfile(vp):
        return vp
    try:
        ep_dir = local_episodes_dir(local_dir)
        os.makedirs(ep_dir, exist_ok=True)
        dst = os.path.join(ep_dir, os.path.basename(vp))
        if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(vp):
            return dst
        import shutil
        shutil.copyfile(vp, dst)
        return dst
    except OSError:
        return vp


def _calib_engine():
    global _CALIB_ENGINE, _CALIB_ENGINE_KEY
    eng_fn = globals().get("get_engine")
    if callable(eng_fn):
        return eng_fn()
    if _CALIB_ENGINE is None:
        use_cuda = globals().get("OCR_ENGINE", "rapidocr3-gpu") == "rapidocr3-gpu"
        if use_cuda:
            import ctypes, glob as _g, sysconfig
            _allow = (
                "libcudnn", "libcublas", "libcudart", "libcufft",
                "libcurand", "libcusolver", "libcusparse", "libnvrtc", "libnvjitlink",
            )
            for p in sorted(_g.glob(sysconfig.get_paths()["purelib"] + "/nvidia/*/lib/lib*.so*")):
                bn = os.path.basename(p)
                if "nvblas" in bn or not bn.startswith(_allow):
                    continue
                try:
                    ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
        from rapidocr import RapidOCR
        ver = str(globals().get("OCR_MODEL_VERSION", "") or "").upper()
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
            _CALIB_ENGINE = RapidOCR(params=params)
        except Exception:
            try:
                _CALIB_ENGINE = RapidOCR(params={
                    "Global.use_cls": False,
                    "Det.limit_type": "max",
                    "Det.limit_side_len": 960,
                    "EngineConfig.onnxruntime.use_cuda": use_cuda,
                })
            except Exception:
                _CALIB_ENGINE = RapidOCR(params={"Global.use_cls": False, "EngineConfig.onnxruntime.use_cuda": use_cuda})
        _lg = logging.getLogger("RapidOCR")
        _lg.setLevel(logging.ERROR)
        for _h in _lg.handlers:
            try:
                _h.setLevel(logging.ERROR)
            except Exception:
                pass
        _CALIB_ENGINE_KEY = (use_cuda, ver, float(globals().get("MIN_CONF", 0.55)))
    return _CALIB_ENGINE


if MAX_EPISODES != 0 and callable(globals().get("ensure_series_on_progress")):
    ensure_series_on_progress("kalibrasi")

if globals().get("AUTO_DRAMA_CONTEXT", True) and callable(globals().get("refresh_drama_context")):
    refresh_drama_context(auto_extract=True)
_calib_videos = list_episode_videos(EPISODES_DIR, MAX_EPISODES) if MAX_EPISODES != 0 else []

_preview_jpg = ""
if _calib_videos and globals().get("AUTO_PROBE_ROI", True):
    _probe_vids = [_local_sample_video(v) for v in _calib_videos[:2]] + _calib_videos[2:]
    _cal_roi, _preview_jpg = auto_probe_roi(
        _probe_vids,
        BASE_OUT_DIR,
        _calib_engine,
        min_conf=float(globals().get("MIN_CONF", 0.55)),
        log_fn=dlog,
    )
    ROI = tuple(_cal_roi)
    print(f"[kalibrasi] ROI terkalibrasi: {ROI}", flush=True)
else:
    print(f"[kalibrasi] ROI aktif: {ROI}", flush=True)

_ctx_now = globals().get("DRAMA_CONTEXT") or {}
_ctx_names = _ctx_now.get("names") or {}
_exp_eps = int(_ctx_now.get("expected_episode_count") or 0)
if _exp_eps and _calib_videos:
    _st_msg = "cocok dengan metadata" if len(_calib_videos) == _exp_eps else "BERBEDA — cek folder input!"
    print(f"[kalibrasi] Kelengkapan episode: {len(_calib_videos)}/{_exp_eps} ({_st_msg})", flush=True)
print(f"[kalibrasi] Judul: {_ctx_now.get('title_id') or _ctx_now.get('title_zh') or '-'} | "
      f"Tokoh: {len(_ctx_names)} nama -> {dict(list(_ctx_names.items())[:10])}", flush=True)


def set_manual_roi(x0, y0, x1, y1, lock=True, preview_bytes=None):
    global ROI
    saved = save_roi_to_context(
        BASE_OUT_DIR,
        (x0, y0, x1, y1),
        roi_locked=lock,
        preview_jpg_bytes=preview_bytes,
        log_fn=dlog,
    )
    ROI = tuple(saved)
    ctx_obj = globals().get("DRAMA_CONTEXT")
    if isinstance(ctx_obj, dict):
        ctx_obj["roi"] = list(saved)
        ctx_obj["roi_locked"] = bool(lock)
    return ROI


def _is_calib_interactive():
    try:
        from IPython import get_ipython
        ip = get_ipython()
        return ip is not None and "IPKernelApp" in getattr(ip, "config", {})
    except Exception:
        return False


def build_roi_calibrator_ui(videos, init_roi, base_out_dir):
    if not videos or not _is_calib_interactive():
        return None
    try:
        import ipywidgets as widgets
        from IPython.display import display
    except Exception:
        return None

    import random as _rnd_roi
    probe_fn = globals().get("probe")
    if not callable(probe_fn):
        return None

    meta_cache = {}
    frame_cache = {}
    frame_order = []
    _updating = [False]
    _last_note = [""]

    def _get_meta(vp):
        if vp not in meta_cache:
            src_vp = _local_sample_video(vp)
            d, vw, vh = probe_fn(src_vp)
            meta_cache[vp] = (max(0.1, float(d or 0.0)), max(2, int(vw or 360)), max(2, int(vh or 640)))
        return meta_cache[vp]

    def _get_frame(vp, ts, vw, vh):
        key = (vp, round(float(ts), 2))
        if key in frame_cache:
            return frame_cache[key]
        src_vp = _local_sample_video(vp)
        _, rgb = render_roi_preview_bytes(src_vp, ts, vw, vh, WIDE_ROI, cached_rgb=None)
        if rgb is not None:
            h_f, w_f = rgb.shape[:2]
            if w_f > 420:
                import numpy as _np_cal
                from PIL import Image as _Im_cal
                nh = max(2, int(round(h_f * (420.0 / float(w_f)))))
                rgb = _np_cal.asarray(_Im_cal.fromarray(rgb).resize((420, nh), _Im_cal.BILINEAR))
            frame_cache[key] = rgb
            frame_order.append(key)
            if len(frame_order) > 6:
                old = frame_order.pop(0)
                frame_cache.pop(old, None)
        return rgb

    r0 = _valid_roi_vals(init_roi) or tuple(WIDE_ROI)
    ep_opts = [(f"Ep {idx}: {os.path.basename(vp)}", vp) for idx, vp in enumerate(videos, 1)]
    w_ep = widgets.Dropdown(
        options=ep_opts,
        value=videos[0],
        description="Episode:",
        style={"description_width": "62px"},
        layout=widgets.Layout(width="100%"),
    )

    d0, vw0, vh0 = _get_meta(videos[0])
    ts_init = suggest_calibration_timestamps(d0, n=8)[0]
    w_ts = widgets.FloatSlider(
        value=min(ts_init, d0), min=0.0, max=max(0.5, round(d0, 2)),
        step=0.5, continuous_update=False, description="Detik:",
        readout_format=".1f",
        style={"description_width": "62px"},
        layout=widgets.Layout(width="100%"),
    )
    btn_ts_lay = widgets.Layout(flex="1 1 0%", min_width="80px")
    w_prev = widgets.Button(description="◀ -5s", layout=btn_ts_lay)
    w_next = widgets.Button(description="+5s ▶", layout=btn_ts_lay)
    w_rand = widgets.Button(description="Acak Frame", button_style="info", icon="random", layout=btn_ts_lay)

    num_lay = widgets.Layout(flex="1 1 0%", min_width="130px")
    num_sty = {"description_width": "62px"}
    w_x0 = widgets.BoundedFloatText(value=r0[0], min=0.0, max=1.0, step=0.01, description="Kiri x0:", style=num_sty, layout=num_lay)
    w_x1 = widgets.BoundedFloatText(value=r0[2], min=0.0, max=1.0, step=0.01, description="Kanan x1:", style=num_sty, layout=num_lay)
    w_y0 = widgets.BoundedFloatText(value=r0[1], min=0.0, max=1.0, step=0.01, description="Atas y0:", style=num_sty, layout=num_lay)
    w_y1 = widgets.BoundedFloatText(value=r0[3], min=0.0, max=1.0, step=0.01, description="Bawah y1:", style=num_sty, layout=num_lay)

    rng_lay = widgets.Layout(width="100%")
    rng_sty = {"description_width": "92px"}
    w_xr = widgets.FloatRangeSlider(
        value=[r0[0], r0[2]], min=0.0, max=1.0, step=0.005,
        continuous_update=False, description="X Kiri–Kanan:",
        readout_format=".3f", style=rng_sty, layout=rng_lay,
    )
    w_yr = widgets.FloatRangeSlider(
        value=[r0[1], r0[3]], min=0.0, max=1.0, step=0.005,
        continuous_update=False, description="Y Atas–Bawah:",
        readout_format=".3f", style=rng_sty, layout=rng_lay,
    )

    act_lay = widgets.Layout(flex="1 1 0%", min_width="105px")
    w_lock = widgets.Button(description="Kunci ROI", button_style="success", icon="lock", layout=act_lay)
    w_reprobe = widgets.Button(description="Auto-Probe", button_style="info", icon="crosshairs", layout=act_lay)
    w_wide = widgets.Button(description="Wide ROI", button_style="warning", icon="arrows-alt", layout=act_lay)

    w_img = widgets.Image(
        format="jpeg",
        layout=widgets.Layout(
            width="260px",
            height="auto",
            border="1px solid rgba(128,128,128,0.35)",
            border_radius="6px",
        ),
    )
    w_cap = widgets.HTML()
    w_status = widgets.HTML()

    def _current_roi():
        return _valid_roi_vals((w_x0.value, w_y0.value, w_x1.value, w_y1.value))

    def _refresh_preview(save_lock=False, write_preview=False, note=""):
        vp = w_ep.value
        ts = float(w_ts.value)
        dur, vw, vh = _get_meta(vp)
        roi_val = _current_roi()
        if roi_val is None:
            w_status.value = "<span style='color:#c0392b'><b>ROI tidak valid:</b> pastikan 0 &le; x0 &lt; x1 &le; 1 dan 0 &le; y0 &lt; y1 &le; 1.</span>"
            return None
        rgb = _get_frame(vp, ts, vw, vh)
        jpg, _ = render_roi_preview_bytes(vp, ts, vw, vh, roi_val, max_w=420, cached_rgb=rgb)
        if jpg:
            w_img.value = jpg
        if save_lock:
            set_manual_roi(*roi_val, lock=True, preview_bytes=jpg if write_preview else None)
        if note:
            _last_note[0] = note
        (cw, ch, cx, cy), _ = compute_crop_rect(vw, vh, roi_val)
        ctx_obj = globals().get("DRAMA_CONTEXT") or {}
        locked_flag = bool(ctx_obj.get("roi_locked")) if isinstance(ctx_obj, dict) else False
        badge_bg = "rgba(39,174,96,0.22)" if locked_flag else "rgba(52,152,219,0.22)"
        badge_txt = "TERKUNCI" if locked_flag else "AUTO"
        w_cap.value = (
            "<div style='font-size:11.5px;text-align:center;opacity:0.85;margin-top:4px;word-break:break-all'>"
            f"<code>{os.path.basename(vp)}</code> · <code>{ts:.1f}s / {dur:.1f}s</code>"
            "</div>"
        )
        note_html = f"<div style='margin-top:4px;color:#2ecc71;font-weight:500'>{_last_note[0]}</div>" if _last_note[0] else ""
        w_status.value = (
            "<div style='padding:8px 10px;background:rgba(128,128,128,0.10);"
            "border-radius:6px;font-size:12px;line-height:1.55'>"
            f"<div><b>ROI:</b> <code>{roi_val}</code> "
            f"<span style='padding:1px 6px;border-radius:4px;background:{badge_bg};font-weight:600'>{badge_txt}</span></div>"
            f"<div><b>Crop piksel:</b> <code>{cw}x{ch} @ ({cx},{cy})</code></div>"
            f"{note_html}"
            "</div>"
        )
        return jpg

    def _sync_widgets_to_roi(r):
        _updating[0] = True
        try:
            w_x0.value, w_y0.value, w_x1.value, w_y1.value = r
            w_xr.value = [r[0], r[2]]
            w_yr.value = [r[1], r[3]]
        finally:
            _updating[0] = False

    def _on_num_change(_change):
        if _updating[0]:
            return
        r = _current_roi()
        if r is None:
            _refresh_preview(save_lock=False)
            return
        _updating[0] = True
        try:
            w_xr.value = [r[0], r[2]]
            w_yr.value = [r[1], r[3]]
        finally:
            _updating[0] = False
        globals()["ROI"] = r
        _refresh_preview(save_lock=False, write_preview=False, note="Preview diperbarui — klik 'Kunci ROI' untuk simpan.")

    def _on_range_change(_change):
        if _updating[0]:
            return
        x0, x1 = w_xr.value
        y0, y1 = w_yr.value
        r = _valid_roi_vals((x0, y0, x1, y1))
        if r is None:
            return
        _updating[0] = True
        try:
            w_x0.value, w_y0.value, w_x1.value, w_y1.value = r
        finally:
            _updating[0] = False
        globals()["ROI"] = r
        _refresh_preview(save_lock=False, write_preview=False, note="Preview diperbarui — klik 'Kunci ROI' untuk simpan.")

    def _on_ep_change(_change):
        if _updating[0]:
            return
        dur, _, _ = _get_meta(w_ep.value)
        _updating[0] = True
        try:
            w_ts.max = max(0.5, round(dur, 2))
            w_ts.value = min(suggest_calibration_timestamps(dur, n=8)[0], w_ts.max)
        finally:
            _updating[0] = False
        _refresh_preview(save_lock=False)

    def _on_ts_change(_change):
        if not _updating[0]:
            _refresh_preview(save_lock=False)

    def _shift_ts(delta):
        dur, _, _ = _get_meta(w_ep.value)
        w_ts.value = round(max(0.0, min(dur, float(w_ts.value) + delta)), 2)

    def _on_rand(_btn):
        dur, _, _ = _get_meta(w_ep.value)
        cands = suggest_calibration_timestamps(dur, n=12)
        picks = [c for c in cands if abs(c - float(w_ts.value)) >= 1.0] or cands
        w_ts.value = _rnd_roi.choice(picks)

    def _on_lock(_btn):
        _refresh_preview(save_lock=True, write_preview=True, note="ROI dikunci ke drama_context.yaml + roi_preview.jpg.")

    def _on_reprobe(_btn):
        w_reprobe.disabled = True
        try:
            new_r, _ = unlock_and_reprobe_roi(
                videos, base_out_dir, _calib_engine,
                min_conf=float(globals().get("MIN_CONF", 0.55)), log_fn=dlog,
            )
            globals()["ROI"] = tuple(new_r)
            if isinstance(globals().get("DRAMA_CONTEXT"), dict):
                globals()["DRAMA_CONTEXT"]["roi"] = list(new_r)
                globals()["DRAMA_CONTEXT"]["roi_locked"] = False
            _sync_widgets_to_roi(tuple(new_r))
            _refresh_preview(save_lock=False, note="Auto-Probe ulang selesai.")
        finally:
            w_reprobe.disabled = False

    def _on_wide(_btn):
        _sync_widgets_to_roi(tuple(WIDE_ROI))
        _refresh_preview(save_lock=True, write_preview=True, note="Direset & dikunci ke WIDE_ROI.")

    for w_n in (w_x0, w_y0, w_x1, w_y1):
        w_n.observe(_on_num_change, names="value")
    w_xr.observe(_on_range_change, names="value")
    w_yr.observe(_on_range_change, names="value")
    w_ep.observe(_on_ep_change, names="value")
    w_ts.observe(_on_ts_change, names="value")
    w_prev.on_click(lambda _b: _shift_ts(-5.0))
    w_next.on_click(lambda _b: _shift_ts(5.0))
    w_rand.on_click(_on_rand)
    w_lock.on_click(_on_lock)
    w_reprobe.on_click(_on_reprobe)
    w_wide.on_click(_on_wide)

    _refresh_preview(save_lock=False)
    sec_lay = widgets.Layout(
        width="100%",
        padding="10px",
        border="1px solid rgba(128,128,128,0.28)",
        border_radius="6px",
        grid_gap="6px",
    )
    sec1 = widgets.VBox([
        widgets.HTML("<div style='font-size:12.5px;font-weight:600'>1. Pilih Frame Preview</div>"),
        w_ep,
        w_ts,
        widgets.HBox([w_prev, w_next, w_rand], layout=widgets.Layout(width="100%", grid_gap="6px")),
    ], layout=sec_lay)
    sec2 = widgets.VBox([
        widgets.HTML("<div style='font-size:12.5px;font-weight:600'>2. Atur Posisi ROI (0.00 – 1.00)</div>"),
        w_xr,
        widgets.HBox([w_x0, w_x1], layout=widgets.Layout(width="100%", grid_gap="8px")),
        w_yr,
        widgets.HBox([w_y0, w_y1], layout=widgets.Layout(width="100%", grid_gap="8px")),
    ], layout=sec_lay)
    sec3 = widgets.VBox([
        widgets.HBox([w_lock, w_reprobe, w_wide], layout=widgets.Layout(width="100%", grid_gap="6px")),
        w_status,
    ], layout=sec_lay)

    left_col = widgets.VBox(
        [w_img, w_cap],
        layout=widgets.Layout(width="266px", flex="0 0 266px", align_items="center"),
    )
    right_col = widgets.VBox(
        [sec1, sec2, sec3],
        layout=widgets.Layout(flex="1 1 360px", min_width="320px", max_width="460px", grid_gap="10px"),
    )
    box = widgets.HBox(
        [left_col, right_col],
        layout=widgets.Layout(
            width="100%",
            max_width="760px",
            flex_flow="row wrap",
            align_items="flex-start",
            grid_gap="14px",
        ),
    )
    display(box)
    return box


if not globals().get("_BATCH_NON_INTERACTIVE", False):
    _roi_ui = build_roi_calibrator_ui(_calib_videos, ROI, BASE_OUT_DIR) if _calib_videos else None
    if _roi_ui is None and _preview_jpg and os.path.exists(_preview_jpg):
        print(f"[kalibrasi] Preview ROI: {_preview_jpg}", flush=True)
        try:
            from IPython.display import Image as _IPyImage, display as _ipy_display
            _ipy_display(_IPyImage(filename=_preview_jpg, width=360))
        except Exception:
            pass

