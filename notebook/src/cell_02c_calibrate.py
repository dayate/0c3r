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


def _calib_engine():
    global _CALIB_ENGINE
    eng_fn = globals().get("get_engine")
    if callable(eng_fn):
        return eng_fn()
    if _CALIB_ENGINE is None:
        use_cuda = globals().get("OCR_ENGINE", "rapidocr3-gpu") == "rapidocr3-gpu"
        if use_cuda:
            import ctypes, glob as _g, sysconfig
            for p in sorted(_g.glob(sysconfig.get_paths()["purelib"] + "/nvidia/*/lib/lib*.so*")):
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
    return _CALIB_ENGINE


_calib_videos = list_episode_videos(EPISODES_DIR, MAX_EPISODES) if MAX_EPISODES != 0 else []
if globals().get("AUTO_DRAMA_CONTEXT", True) and callable(globals().get("refresh_drama_context")):
    refresh_drama_context(auto_extract=True)

_preview_jpg = ""
if _calib_videos and globals().get("AUTO_PROBE_ROI", True):
    _cal_roi, _preview_jpg = auto_probe_roi(
        _calib_videos,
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

if _preview_jpg and os.path.exists(_preview_jpg):
    print(f"[kalibrasi] Preview ROI: {_preview_jpg}", flush=True)
    try:
        from IPython.display import Image as _IPyImage, display as _ipy_display
        _ipy_display(_IPyImage(filename=_preview_jpg, width=360))
    except Exception:
        pass

