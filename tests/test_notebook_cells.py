import base64
import contextlib
import importlib.util
import io
import json
import logging
import os
import re
import struct
import subprocess
import sys
import urllib.error
import urllib.request
import wave

import pytest
import yaml

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "notebook", "src")
SHARED = os.path.join(SRC, "shared")
if os.path.join(BASE, "notebook") not in sys.path:
    sys.path.insert(0, os.path.join(BASE, "notebook"))
from build_colab_nb import expand_includes as _expand_includes


def _read_cell(name):
    with open(os.path.join(SRC, name), encoding="utf-8") as _f:
        return _expand_includes(_f.read(), SHARED)


def _make_sample_video(path, size="640x360", dur="3"):
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
         f"testsrc=size={size}:rate=24", "-t", str(dur), "-c:v", "libx264",
         "-pix_fmt", "yuv420p", path],
        check=True,
    )


def _new_env(tmp_path, cells=("cell_01_config.py", "cell_01b_validate.py")):
    eps = os.path.join(str(tmp_path), "episodes")
    out = os.path.join(str(tmp_path), "out")
    os.makedirs(eps, exist_ok=True)
    os.makedirs(out, exist_ok=True)

    cfg = _read_cell("cell_01_config.py")
    cfg = cfg.replace('EPISODES_DIR = "/content/drive/MyDrive/duanju/input"',
                      f'EPISODES_DIR = r"{eps}"')
    cfg = cfg.replace('BASE_OUT_DIR = "/content/drive/MyDrive/duanju/output"',
                      f'BASE_OUT_DIR = r"{out}"')
    with open(os.path.join(BASE, "profiles.yaml"), encoding="utf-8") as f:
        _raw = yaml.safe_load(f)
    _defs = _raw.get("defaults") or {}
    _profiles = {}
    for _n, _p in (_raw.get("profiles") or {}).items():
        _m = dict(_defs)
        _m.update(_p or {})
        _profiles[_n] = _m
    _profiles["pc"]["episodes_dir"] = eps
    _profiles["pc"]["base_out_dir"] = out
    _profiles["pc"]["local_dir"] = os.path.join(str(tmp_path), "local")
    cfg = cfg.replace('PROFILE = "colab"  # __PROFILE_NAME__', 'PROFILE = "pc"')
    cfg = cfg.replace("PROFILES = {}  # __PROFILES_JSON__", "PROFILES = " + repr(_profiles))

    g = {"__name__": "__main__"}
    for cell_name in cells:
        if cell_name == "cell_01_config.py":
            exec(compile(cfg, "config", "exec"), g)
        else:
            if cell_name in ("cell_03_extract.py", "cell_04_ocr.py", "cell_05_whisper.py",
                             "cell_06_translate.py", "cell_07_render.py"):
                g["MAX_EPISODES"] = 0
            exec(compile(_read_cell(cell_name), cell_name, "exec"), g)
    return g, eps, out


def test_extract_cell_and_skip(tmp_path):
    g, eps, out = _new_env(tmp_path)
    stem = "第000001集"
    vid = os.path.join(eps, stem + ".mp4")
    _make_sample_video(vid)

    g["MAX_EPISODES"] = 0
    exec(compile(_read_cell("cell_03_extract.py"), "extract", "exec"), g)
    assert callable(g["extract_episode"]) and callable(g["copy_episode_to_local"])
    assert callable(g["local_episode_path"])
    loc = g["copy_episode_to_local"](vid)
    assert loc == os.path.join(g["LOCAL_DIR"], "episodes", stem + ".mp4"), loc
    assert os.path.getsize(loc) == os.path.getsize(vid)
    assert g["copy_episode_to_local"](vid) == loc
    dur, vw, vh = g["probe"](vid)
    assert dur > 0 and (vw, vh) == (640, 360), (dur, vw, vh)
    lv, d, w, h = g["extract_episode"](vid)
    assert lv == loc and d == dur and (w, h) == (640, 360)

    per_ep = g["PER_EP_DIR"]
    os.makedirs(per_ep, exist_ok=True)
    ocr_fp = g["ocr_fingerprint"]() if "ocr_fingerprint" in g else {
        "profile": g["PROFILE"], "ocr": g["OCR_ENGINE"], "fps": g["FPS"],
        "roi": list(g["ROI"]), "min_conf": g["MIN_CONF"], "upscale": g["UPSCALE"],
        "max_width": g["MAX_WIDTH"], "gate": g["TEXT_GATE"],
        "gate_min": g["TEXT_GATE_MIN_BRIGHT"],
        "dedupe": float(g["FRAME_DEDUPE_THRESHOLD"]),
        "batch": g["BATCH_SIZE"],
        "multi_subtitle": bool(g["MULTI_SUBTITLE"]),
        "namecard_mode": str(g["NAMECARD_MODE"]),
        "dialog_band": g["DIALOG_BAND"],
        "overlay_roi": list(g["OVERLAY_ROI"]),
        "dialog_band_strict": 1,
    }
    skip_json = os.path.join(per_ep, stem + "_ocr.json")
    fp_ext = g["_whisper_fingerprint"]()
    assert fp_ext == {
        "profile": g["PROFILE"], "model": g["WHISPER_MODEL"], "lang": g["WHISPER_LANG"],
        "vad_mode": "per-chunk", "condition_on_previous_text": False,
        "temperature": [0.0, 0.2, 0.4], "beam_size": g["WHISPER_BEAM"],
        "word_timestamps": True, "no_speech_max": 0.5, "drop_repeat_asr": 3,
        "drop_failed_asr": 1, "chunk_seconds": g["CHUNK_SECONDS"],
        "rescan_step": g["RESCAN_STEP"], "rescan_pad": g["RESCAN_PAD"],
        "rescan_upscale": g["RESCAN_UPSCALE"], "rescan_min_dur": g["RESCAN_MIN_DUR"],
        "credit_filter": 1, "prompt_leak_filter": 1, "track_aware": 1,
    }, fp_ext
    assert g["_extract_skip"](stem) is False
    with open(skip_json, "w", encoding="utf-8") as f:
        json.dump({"fingerprint": ocr_fp, "segments": []}, f)
    assert g["_extract_skip"](stem) is True
    g["WHISPER_ENABLED"] = True
    assert g["_extract_skip"](stem) is False
    with open(skip_json, "w", encoding="utf-8") as f:
        json.dump({"fingerprint": ocr_fp, "whisper_applied": True,
                   "whisper_fingerprint": g["_whisper_fingerprint"](), "segments": []}, f)
    assert g["_extract_skip"](stem) is True
    g["WHISPER_ENABLED"] = False
    with open(skip_json, "w", encoding="utf-8") as f:
        bad = dict(ocr_fp)
        bad["fps"] = 0.5
        json.dump({"fingerprint": bad, "whisper_applied": True,
                   "whisper_fingerprint": g["_whisper_fingerprint"](), "segments": []}, f)
    assert g["_extract_skip"](stem) is False
    with open(skip_json, "w", encoding="utf-8") as f:
        f.write("{bukan json")
    assert g["_extract_skip"](stem) is False
    with open(skip_json, "w", encoding="utf-8") as f:
        json.dump({"fingerprint": ocr_fp, "whisper_applied": True,
                   "whisper_fingerprint": g["_whisper_fingerprint"](), "segments": []}, f)
    lv2, d2, w2, h2 = g["extract_episode"](vid)
    assert (lv2, d2, w2, h2) == (vid, dur, 640, 360), (lv2, d2, w2, h2)


def test_ocr_cell_and_fingerprint(tmp_path):
    g, _, _ = _new_env(tmp_path, ("cell_01_config.py", "cell_01b_validate.py", "cell_04_ocr.py"))
    assert callable(g["write_srt"]) and callable(g["probe"]), "fungsi OCR tidak terdefinisi"

    fp = g["fingerprint"]()
    assert json.loads(json.dumps(fp)) == fp, fp
    assert isinstance(fp["roi"], list), fp
    assert fp["ocr"] == "rapidocr1-cpu", fp

    if importlib.util.find_spec("rapidocr") is not None:
        eng3 = g["get_engine"]()
        np_mod = g["np"]
        blank = g["ocr_batch"](eng3, [(np_mod.zeros((200, 300, 3), dtype=np_mod.uint8), 300, 200)])
        assert blank == [("", None)], blank
        assert logging.getLogger("RapidOCR").level == logging.ERROR
        assert not logging.getLogger("RapidOCR").isEnabledFor(logging.WARNING)


def test_whisper_fuse_rescan_fingerprint_and_wav(tmp_path):
    g, eps, _ = _new_env(
        tmp_path,
        ("cell_01_config.py", "cell_01b_validate.py", "cell_03_extract.py", "cell_04_ocr.py", "cell_05_whisper.py"),
    )
    vid = os.path.join(eps, "第000001集.mp4")
    _make_sample_video(vid)

    assert callable(g["fuse_segments"]), "fungsi fusi Whisper tidak terdefinisi"
    ocr = [{"start": 0.0, "end": 2.0, "text_zh": "你好", "bbox": [0.2, 0.66, 0.8, 0.72]}]
    wh = [
        {"start": 0.2, "end": 1.8, "text": "你好",
         "words": [{"start": 0.2, "end": 1.0, "word": "你"}, {"start": 1.0, "end": 1.8, "word": "好"}]},
        {"start": 3.0, "end": 3.8, "text": "再见", "words": []},
    ]
    fused, stats = g["fuse_segments"](ocr, wh)
    assert fused[0]["start"] == 0.2 and fused[0]["end"] == 1.8, fused
    assert stats["whisper_only"] == 1 and len(fused) == 2, (stats, fused)

    ocr_c = [{"start": 0.0, "end": 2.0, "text_zh": "你好", "bbox": [0.2, 0.66, 0.8, 0.72]}]
    wh_c = [{"start": 0.5, "end": 1.5, "text": "今天天气很好",
             "words": [{"start": 0.5, "end": 1.0, "word": "今天"},
                       {"start": 1.0, "end": 1.5, "word": "天气很好"}]}]
    fused_c, stats_c = g["fuse_segments"](ocr_c, wh_c)
    assert fused_c[0]["start"] == 0.0 and fused_c[0]["end"] == 2.0, fused_c
    assert fused_c[0]["conflict"] is True, fused_c
    assert stats_c["conflict"] == 1 and stats_c["timing_fixed"] == 0, stats_c

    assert callable(g["rescan_misses"]), "fungsi re-scan tidak terdefinisi"
    orig_engine, orig_crop = g.get("get_engine"), g.get("load_crop")
    orig_batch, orig_merge = g.get("ocr_batch"), g.get("_merge_boxes")
    old_up = g["UPSCALE"]
    g["get_engine"] = lambda: object()
    g["load_crop"] = lambda p: (None, 640, 360, 600, 300, True)
    calls = {"n": 0}

    def _fake_batch(engine, frames):
        calls["n"] += 1
        return [("我要睡了", [0.4, 0.66, 0.6, 0.72])] if calls["n"] == 2 else [("", None)]

    g["ocr_batch"] = _fake_batch
    g["_merge_boxes"] = lambda boxes: boxes[0]
    try:
        fused2 = [
            {"start": 0.0, "end": 0.5, "text_zh": "你好", "bbox": [0.2, 0.66, 0.8, 0.72],
             "source": "ocr", "conflict": False, "timing_unverified": False},
            {"start": 1.0, "end": 1.6, "text_zh": "睡了", "bbox": None,
             "source": "asr", "conflict": False, "timing_unverified": False},
            {"start": 2.0, "end": 2.6, "text_zh": "干杯", "bbox": None,
             "source": "asr", "conflict": False, "timing_unverified": False},
            {"start": 2.8, "end": 2.9, "text_zh": "啊", "bbox": None,
             "source": "asr", "conflict": False, "timing_unverified": False},
        ]
        out_rs, rstats, dropped = g["rescan_misses"](vid, fused2)
    finally:
        g["get_engine"], g["load_crop"], g["ocr_batch"], g["_merge_boxes"] = (
            orig_engine, orig_crop, orig_batch, orig_merge
        )
    assert rstats == {"rescanned": 2, "recovered": 1, "still_missing": 2, "dropped": 2}, rstats
    rec = [s for s in out_rs if s["start"] == 1.0][0]
    assert rec["text_zh"] == "我要睡了" and rec["source"] == "ocr-rescan", rec
    assert rec["bbox"] == [0.4, 0.66, 0.6, 0.72], rec
    assert not [s for s in out_rs if s.get("text_zh") in ("干杯", "啊")], out_rs
    assert {d["text_zh"] for d in dropped} == {"干杯", "啊"}, dropped
    assert all(d["reason"] == "asr_rescan_failed" for d in dropped), dropped
    assert g["UPSCALE"] == old_up, g["UPSCALE"]

    fp = g["_whisper_fingerprint"]()
    assert fp["vad_mode"] == "per-chunk", fp
    assert fp["temperature"] == [0.0, 0.2, 0.4], fp
    assert fp["no_speech_max"] == g["NO_SPEECH_MAX"] == 0.5, fp
    assert fp["drop_repeat_asr"] == g["DROP_REPEAT_ASR"] == 3, fp
    assert fp["drop_failed_asr"] == 1, fp
    assert fp["model"] == "small" and fp["beam_size"] == 1, fp
    assert g["FPS"] == 2.5, g["FPS"]

    rep = [{"start": float(i), "end": float(i) + 0.9, "text": t} for i, t in enumerate(
        ["我只想要把你弄得很快", "我只想要把你弄得很快", "我只想要把你弄得很快",
         "我只想要把你弄得很快", "换一句", "换一句", "别的"])]
    kept, n_rep = g["drop_repeat_asr"](rep)
    assert n_rep == 3, (n_rep, kept)
    assert [s["text"] for s in kept] == ["我只想要把你弄得很快", "换一句", "换一句", "别的"], kept

    wav = os.path.join(str(tmp_path), "t.wav")
    with wave.open(wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<16000h", *([1000] * 16000)))
    arr = g["_load_wav_array"](wav)
    assert arr.dtype.name == "float32" and arr.shape == (16000,), arr.shape
    assert abs(float(arr[0]) - 1000 / 32768.0) < 1e-6


def test_cell_whisper_vad_and_fallback(tmp_path):
    fw_vad = pytest.importorskip("faster_whisper.vad")
    g, _, _ = _new_env(tmp_path, ("cell_01_config.py", "cell_01b_validate.py", "cell_04_ocr.py", "cell_05_whisper.py"))
    orig_gst = fw_vad.get_speech_timestamps
    orig_get_model = g.get("_get_model")
    try:
        fw_vad.get_speech_timestamps = lambda audio, vad_options=None, sampling_rate=16000: [
            {"start": 0, "end": len(audio)}
        ]
        fwav = str(tmp_path / "fallback.wav")
        with wave.open(fwav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(struct.pack("<16000h", *([1000] * 16000)))

        class _GpuModel:
            def transcribe(self, audio, **kw):
                raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")

        class _CpuModel:
            def transcribe(self, audio, **kw):
                class _W:
                    def __init__(self):
                        self.start, self.end, self.word = 0.0, 1.0, "你"

                class _S:
                    def __init__(self):
                        self.start, self.end, self.text = 0.0, 1.0, "你好"
                        self.words = [_W()]
                        self.avg_logprob = -0.1

                return [_S()], {}

        g["_get_model"] = lambda force_cpu=False: _CpuModel()
        got = g["_transcribe_chunk"](_GpuModel(), fwav, 0.0, 1.0)
        assert len(got) == 1 and got[0]["text"] == "你好", got
        assert g["_cpu_model"] is not None

        class _NsModel:
            def transcribe(self, audio, **kw):
                assert kw.get("vad_filter") is False, kw
                assert kw.get("temperature") == [0.0, 0.2, 0.4], kw

                class _S:
                    def __init__(self, s, e, txt, nsp):
                        self.start, self.end, self.text = s, e, txt
                        self.words = []
                        self.avg_logprob = -0.1
                        self.no_speech_prob = nsp

                return [_S(0.0, 1.0, "你好", 0.9), _S(1.0, 2.0, "再见", 0.4)], {}

        g["_cpu_model"] = None
        ns_res = g["_transcribe_chunk"](_NsModel(), fwav, 0.0, 1.0)
        assert len(ns_res) == 1 and ns_res[0]["text"] == "再见", ns_res
        assert ns_res[0]["no_speech_prob"] == 0.4, ns_res

        fw_vad.get_speech_timestamps = lambda audio, vad_options=None, sampling_rate=16000: [
            {"start": 0, "end": 8000}, {"start": 8000, "end": 16000}
        ]

        class _ChunkModel:
            def __init__(self):
                self.calls = []

            def transcribe(self, audio, **kw):
                assert kw.get("vad_filter") is False, kw
                self.calls.append(len(audio))

                class _S:
                    def __init__(self, s, e, txt):
                        self.start, self.end, self.text = s, e, txt
                        self.words = []
                        self.avg_logprob = -0.1
                        self.no_speech_prob = 0.0

                return [_S(0.0, len(audio) / 16000.0, "halo")], {}

        cm = _ChunkModel()
        g["_cpu_model"] = None
        pc = g["_transcribe_chunk"](cm, fwav, 0.0, 1.0)
        assert cm.calls == [8000, 8000], cm.calls
        assert len(pc) == 2, pc
        assert pc[0]["start"] == 0.0 and pc[0]["end"] == 0.5, pc
        assert pc[1]["start"] == 0.5 and pc[1]["end"] == 1.0, pc
    finally:
        fw_vad.get_speech_timestamps = orig_gst
        g["_cpu_model"] = None
        if orig_get_model is not None:
            g["_get_model"] = orig_get_model


def test_translate_require_and_normalize(tmp_path):
    g, _, _ = _new_env(tmp_path)
    g2 = dict(g)
    g2.pop("validate_segments", None)
    g2.pop("assert_valid_segments", None)
    g2.pop("normalize_segments", None)
    with pytest.raises(RuntimeError, match="Validator SRT"):
        exec(compile(_read_cell("cell_06_translate.py"), "translate2", "exec"), g2)

    g3 = dict(g)
    g3.pop("normalize_segments", None)
    with pytest.raises(RuntimeError, match="Validator SRT"):
        exec(compile(_read_cell("cell_06_translate.py"), "translate3", "exec"), g3)

    assert g["validate_segments"]([{"start": 0.5, "end": 1.5, "text_zh": "你好", "text_id": "你好"}])
    bad = [
        {"start": 2.0, "end": 4.42, "text_zh": "你好吗", "text_id": "Apa kabar kamu hari ini"},
        {"start": 3.64, "end": 5.1, "text_zh": "很好", "text_id": "Aku baik-baik saja, terima kasih"},
        {"start": 10.0, "end": 12.0, "text_zh": "我想去看看那个地方",
         "text_id": "Aku ingin pergi melihat tempat itu besok pagi"},
    ]
    assert g["validate_segments"](bad)
    fixed, _ = g["normalize_segments"](bad)
    assert g["validate_segments"](fixed) == []
    assert all(len(l) <= 42 for s in fixed for l in (s["text_id"] or "").split("\n"))

    assert g["_is_credit_line"]("字幕by索兰娅")
    assert g["_is_credit_line"]("字幕 by 索兰娅")
    assert not g["_is_credit_line"]("你好吗")
    cred = [
        {"start": 156.0, "end": 158.0, "text_zh": "字幕by索兰娅", "text_id": "Subtitel oleh Solanya"},
        {"start": 1.0, "end": 2.0, "text_zh": "你好", "text_id": "Halo"},
    ]
    fixed_c, ns_c = g["normalize_segments"](cred)
    assert len(fixed_c) == 1 and fixed_c[0]["text_zh"] == "你好" and ns_c["dropped"] == 1


def test_translate_cell_chain_and_overrides(tmp_path, monkeypatch):
    g, eps, out = _new_env(tmp_path)
    stem = "第000001集"
    vid = os.path.join(eps, stem + ".mp4")
    _make_sample_video(vid)

    ep_json = os.path.join(out, "per_episode", stem + "_ocr.json")
    segs = [
        {"start": 0.5, "end": 1.5, "text_zh": "ä½\xa0å¥½", "bbox": [0.2, 0.66, 0.8, 0.72]},
        {"start": 2.0, "end": 2.8, "text_zh": "å†\x8dè§\x81", "bbox": [0.25, 0.67, 0.75, 0.73]},
    ]
    with open(ep_json, "w", encoding="utf-8") as f:
        json.dump({"episode": stem, "video_file": os.path.basename(vid), "duration": 3.0,
                   "width": 640, "height": 360, "segments": segs}, f, ensure_ascii=False)

    g["TRANSLATE_MODE"] = "line_cache"
    g["_cache"] = {"ä½\xa0å¥½": "Halo", "å†\x8dè§\x81": "Sampai jumpa"}
    exec(compile(_read_cell("cell_06_translate.py"), "tr", "exec"), g)
    data = json.load(open(ep_json, encoding="utf-8"))
    assert [s.get("text_id") for s in data["segments"]] == ["Halo", "Sampai jumpa"], data["segments"]
    assert os.path.exists(os.path.join(out, "per_episode", stem + "_id.srt"))

    stem2 = "第000002集"
    vid2 = os.path.join(eps, stem2 + ".mp4")
    open(vid2, "wb").write(open(vid, "rb").read())
    ep_json2 = os.path.join(out, "per_episode", stem2 + "_ocr.json")
    segs2 = [
        {"start": 61.92, "end": 62.44, "text_zh": "ALSURR 120.", "bbox": [0.2, 0.66, 0.8, 0.72]},
        {"start": 2.0, "end": 2.8, "text_zh": "你好", "bbox": [0.25, 0.67, 0.75, 0.73]},
    ]
    with open(ep_json2, "w", encoding="utf-8") as f:
        json.dump({"episode": stem2, "video_file": os.path.basename(vid2), "duration": 3.0,
                   "width": 640, "height": 360, "segments": segs2}, f, ensure_ascii=False)
    g5 = dict(g)
    g5["_cache"] = {"你好": "Halo"}
    g5["_cache_prov"] = {}
    exec(compile(_read_cell("cell_06_translate.py"), "translate5", "exec"), g5)
    data2 = json.load(open(ep_json2, encoding="utf-8"))
    assert [s.get("text_id") for s in data2["segments"]] == ["Halo", "ALSURR 120."], data2["segments"]
    assert g5["_cache_prov"].get(g5["_cache_key"]("ALSURR 120.")) == "passthrough"

    g["_cache"].update({"你好": "Halo", "ALSURR 120.": "ALSURR 120."})
    g["_cache_prov"].update({g["_cache_key"]("ALSURR 120."): "passthrough"})

    exec(compile(_read_cell("cell_06_translate.py"), "translate4", "exec"), g)
    assert g["validate_segments"](json.load(open(ep_json, encoding="utf-8"))["segments"]) == []

    real_cf = g["cf_translate"]
    real_llama = g["llama_translate"]
    real_gemini = g["gemini_translate"]
    real_tiprouter = g["tiprouter_translate"]
    calls_chain = {"llama": [], "gemini": [], "step": []}

    def _fake_llama_ok(lines, model=None):
        calls_chain["llama"].append((model, list(lines)))
        return ["Halo" if x == "你好" else "Sampai jumpa" for x in lines]

    def _fake_gemini_ok(lines, model):
        calls_chain["gemini"].append((model, list(lines)))
        return ["Halo" if x == "你好" else "Sampai jumpa" for x in lines]

    def _fake_step_ok(lines, model):
        calls_chain["step"].append(list(lines))
        return ["Halo" if x == "你好" else "Sampai jumpa" for x in lines]

    def _fake_none_lines(lines, model=None):
        calls_chain["llama"].append((model, list(lines)))
        return None

    def _fake_none_gemini(lines, model):
        calls_chain["gemini"].append((model, list(lines)))
        return None

    monkeypatch.setenv("CF_API_TOKEN", "test-cf")
    monkeypatch.setenv("CF_ACCOUNT_ID", "test-acc")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem")
    monkeypatch.setenv("TIPROUTER_API_KEY", "test-tip")
    g["CF_API_URL"] = "https://api.cloudflare.com/client/v4/accounts/test-acc/ai/v1/chat/completions"

    g["TRANSLATE_PROVIDER"] = "gemini"
    g["TIPROUTER_ENABLED"] = False
    g["_cache"] = {}
    g["_cache_prov"] = {}
    g["cf_translate"] = _fake_llama_ok
    g["llama_translate"] = _fake_llama_ok
    g["gemini_translate"] = _fake_gemini_ok
    g["tiprouter_translate"] = _fake_step_ok
    buf_tr = io.StringIO()
    with contextlib.redirect_stdout(buf_tr):
        segs_c, failed_c = g["translate_segments"]([
            {"start": 0.5, "end": 1.5, "text_zh": "你好"},
            {"start": 2.0, "end": 2.8, "text_zh": "再见"},
        ])
    assert failed_c == [] and "[tr]" not in buf_tr.getvalue()
    assert [s["text_id"] for s in segs_c] == ["Halo", "Sampai jumpa"]
    assert g["_cache_prov"].get(g["_cache_key"]("你好")) == g["GEMINI_MODELS"][0]
    assert calls_chain["llama"] == [] and calls_chain["step"] == []

    g["TRANSLATE_PROVIDER"] = "auto"
    g["TIPROUTER_ENABLED"] = True
    g["_cache"] = {}
    g["_cache_prov"] = {}
    calls_chain = {"llama": [], "gemini": [], "step": []}
    g["gemini_translate"] = lambda lines, model: (
        calls_chain["gemini"].append((model, list(lines))),
        ["Halo" if x == "你好" else "Sampai jumpa" for x in lines] if model == "gemini-flash-lite-latest" else None,
    )[1]
    segs_c2, failed_c2 = g["translate_segments"]([{"start": 0.5, "end": 1.5, "text_zh": "你好"}])
    assert failed_c2 == [] and segs_c2[0]["text_id"] == "Halo"
    assert g["_cache_prov"].get(g["_cache_key"]("你好")) == "gemini-flash-lite-latest"

    g["_cache"] = {}
    g["_cache_prov"] = {}
    calls_chain = {"llama": [], "gemini": [], "step": []}
    g["gemini_translate"] = _fake_none_gemini
    g["cf_translate"] = _fake_none_lines
    segs_c3, failed_c3 = g["translate_segments"]([{"start": 0.5, "end": 1.5, "text_zh": "你好"}])
    assert failed_c3 == [] and segs_c3[0]["text_id"] == "Halo"
    assert g["_cache_prov"].get(g["_cache_key"]("你好")) == "step"
    assert [m for m, _ in calls_chain["gemini"]] == list(g["GEMINI_MODELS"])
    assert calls_chain["llama"] == [(m, ["你好"]) for m in g["CF_MODELS"]]

    g["_cache"] = {}
    g["_cache_prov"] = {}
    g["cf_translate"] = lambda lines, m=None: None
    g["gemini_translate"] = lambda lines, model: None
    g["tiprouter_translate"] = lambda lines, model: None
    segs_c4, failed_c4 = g["translate_segments"]([{"start": 0.5, "end": 1.5, "text_zh": "你好"}])
    assert len(failed_c4) == 1 and segs_c4[0]["text_id"] == ""

    g["TRANSLATE_PROVIDER"] = "cloudflare"
    g["_cache"] = {}
    g["_cache_prov"] = {}
    calls_chain = {"llama": [], "gemini": [], "step": []}
    g["cf_translate"] = lambda lines, m=None: (calls_chain["llama"].append((m, list(lines))), ["Halo"])[1]
    g["gemini_translate"] = _fake_gemini_ok
    g["tiprouter_translate"] = _fake_step_ok
    segs_c5, failed_c5 = g["translate_segments"]([
        {"start": 0.5, "end": 1.5, "text_zh": "你好"},
        {"start": 2.0, "end": 2.8, "text_zh": "再见"},
    ])
    assert failed_c5 == [] and [s["text_id"] for s in segs_c5] == ["Halo", "Sampai jumpa"]

    g["_cache"] = {}
    g["_cache_prov"] = {}
    calls_chain = {"llama": [], "gemini": [], "step": []}
    g["cf_translate"] = lambda lines, m=None: (calls_chain["llama"].append((m, list(lines))), ["OK"] * len(lines))[1]
    segs_big, failed_big = g["translate_segments"]([
        {"start": float(i), "end": float(i) + 0.5, "text_zh": f"你好{i}"} for i in range(305)
    ])
    assert failed_big == [] and [len(c) for _, c in calls_chain["llama"]] == [300, 5]

    g["_cache"] = {}
    g["_cache_prov"] = {}
    calls_chain = {"llama": [], "gemini": [], "step": []}
    g["cf_translate"] = lambda lines, m=None: (
        calls_chain["llama"].append((m, list(lines))),
        ["OK"] * len(lines) if m == g["CF_MODELS"][1] else None,
    )[1]
    segs_big_l, failed_big_l = g["translate_segments"]([
        {"start": float(i), "end": float(i) + 0.5, "text_zh": f"你好{i}"} for i in range(305)
    ])
    assert failed_big_l == [] and [len(c) for m, c in calls_chain["llama"] if m == g["CF_MODELS"][1]] == [25] * 12 + [5]
    assert len(segs_big) == 305 and all(s["text_id"] == "OK" for s in segs_big)

    seen_req = {}

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": "1. Halo Han Muchen"}}]}).encode("utf-8")

    tmp_glos = tmp_path / "test_glos.yaml"
    tmp_glos.write_text(
        "names:\n  韩沐宸: Han Muchen\n  温薏: Wen Yi\noverrides:\n  韩沐宸: Han Muchen\n  瘟疫: Wen Yi\n  温薏: Wen Yi\n  闺蜜: sahabat\n",
        encoding="utf-8",
    )
    g["GLOSSARY_NAMES"], g["NAME_OVERRIDES"], _ = g["load_glossary"](str(tmp_glos))
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: (seen_req.update({"data": req.data.decode("utf-8")}), _FakeResp())[1])
    out_ovr = real_tiprouter(["韩沐宸你好"], "step-3.7-flash")
    assert out_ovr == ["Halo Han Muchen"]
    assert "Han Muchen" in seen_req["data"] and "韩沐宸" not in seen_req["data"]
    assert g["apply_name_overrides"]("温薏和闺蜜") == "Wen Yi和sahabat"
    assert g["apply_name_overrides"]("瘟疫") == "Wen Yi"

    g["cf_translate"] = real_cf
    seen_cf = {}
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: (seen_cf.update({"data": req.data.decode("utf-8")}), _FakeResp())[1])
    out_cf = real_llama(["瘟疫"])
    assert out_cf == ["Halo Han Muchen"]
    assert "Wen Yi" in seen_cf["data"] and "瘟疫" not in seen_cf["data"]
    payload_cf = json.loads(seen_cf["data"])
    assert payload_cf["model"] == g["LLAMA_MODEL"] and payload_cf["max_tokens"] == 4096

    calls_429 = {"n": 0}

    def _fake_429(req, timeout=None):
        calls_429["n"] += 1
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_429)
    assert real_llama(["你好"]) is None
    assert real_llama(["你好"]) is None
    assert calls_429["n"] == 1
    g["_DOWN_UNTIL"].clear()
    g["_COUNT_429"].clear()

    calls_503 = {"n": 0}

    def _fake_503(req, timeout=None):
        calls_503["n"] += 1
        if calls_503["n"] == 1:
            raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", {}, None)
        return _FakeResp()

    g["TRANSLATE_RETRY_DELAY"] = 0
    monkeypatch.setattr(urllib.request, "urlopen", _fake_503)
    assert real_llama(["你好"]) == ["Halo Han Muchen"]
    assert calls_503["n"] == 2

    assert g["_clean_id"]("Halo\u202fDunia") == "Halo Dunia"
    assert g["_clean_id"]("a\u00a0b") == "a b"


def test_render_cell_and_blur(tmp_path):
    g, eps, out = _new_env(tmp_path)
    stem = "第000001集"
    vid = os.path.join(eps, stem + ".mp4")
    _make_sample_video(vid)
    ep_json = os.path.join(out, "per_episode", stem + "_ocr.json")
    segs = [
        {"start": 0.5, "end": 1.5, "text_zh": "你好", "text_id": "Halo", "bbox": [0.2, 0.66, 0.8, 0.72]},
        {"start": 2.0, "end": 2.8, "text_zh": "再见", "text_id": "Sampai jumpa", "bbox": [0.25, 0.67, 0.75, 0.73]},
    ]
    with open(ep_json, "w", encoding="utf-8") as f:
        json.dump({"episode": stem, "video_file": os.path.basename(vid), "duration": 3.0,
                   "width": 640, "height": 360, "segments": segs}, f, ensure_ascii=False)

    g["MAX_EPISODES"] = 200
    g["OUTPUT_FORMAT"] = "hardsub"
    exec(compile(_read_cell("cell_07_render.py"), "rd", "exec"), g)
    hard = os.path.join(out, "episodes_hardsub_id", stem + "_id_hardsub.mp4")
    assert os.path.getsize(hard) > 0, "hardsub tidak dibuat"

    g["OUTPUT_720P"] = True
    big = os.path.join(eps, "big.mp4")
    _make_sample_video(big, size="1920x1080", dur="2")
    assert g["output_size"](1920, 1080) == (1280, 720)
    assert g["output_size"](1080, 1920) == (720, 1280)
    assert g["output_size"](640, 360) is None
    segs_big = [
        {"start": 0.5, "end": 1.5, "text_zh": "你好", "text_id": "Halo", "bbox": [0.2, 0.66, 0.8, 0.72]},
        {"start": 2.0, "end": 3.0, "text_zh": "再见", "text_id": "Sampai jumpa", "bbox": [0.25, 0.67, 0.75, 0.73]},
    ]
    hard_big = os.path.join(out, "episodes_hardsub_id", "big_id_hardsub.mp4")
    g["render_hardsub"](big, hard_big, segs_big, 1920, 1080, mode="static")
    assert g["probe"](hard_big)[1:] == (1280, 720), g["probe"](hard_big)

    g["OUTPUT_720P"] = False
    assert g["output_size"](1920, 1080) is None
    assert g["output_size"](1080, 1920) is None

    band1 = (0.169, 0.63, 0.831, 0.718)
    mv_static = g["subtitle_margin_v"]("static", band1, 1080, 1920, 45)
    assert 595 <= mv_static <= 605, mv_static
    assert g["subtitle_margin_v"]("dynamic", band1, 1080, 1920, 45) == mv_static
    assert g["subtitle_margin_v"]("none", band1, 1080, 1920, 45) == 115
    assert g["subtitle_margin_v"]("none", None, 1080, 1920, 45) == 115
    hard_none = os.path.join(out, "episodes_hardsub_id", "big_none_id_hardsub.mp4")
    g["render_hardsub"](big, hard_none, segs_big, 1920, 1080, mode="none")
    assert g["probe"](hard_none)[1:] == (1920, 1080)
    ass_none = open(os.path.join(g["scratch_dir"]("ass"), "big_none_id_hardsub.ass"), encoding="utf-8").read()
    assert ",30,30,64,1" in ass_none, ass_none

    card = {"start": 119.0, "end": 121.0, "text_zh": "丰宸集团总裁", "bbox": [0.05, 0.50, 0.12, 0.65]}
    assert g["is_name_card"](card["text_zh"], card["bbox"])
    kept, n_drop = g["drop_name_cards"]([card, {"start": 0.5, "end": 1.5, "text_zh": "你好", "bbox": [0.2, 0.66, 0.8, 0.72]}])
    assert n_drop == 1 and len(kept) == 1

    bsegs = [{"start": 0.5, "end": 1.5, "text_zh": "你好", "bbox": [0.2, 0.66, 0.8, 0.72]}]
    band = g["compute_band"](bsegs, 360)
    fc, _ = g["build_blur"](bsegs, band, 640, 360, "dynamic")
    assert "luma_radius=14" in fc and "luma_power=3" in fc, fc
    assert "between(t,0.100,1.900)" in fc, fc
    assert g["build_blur"](bsegs, band, 640, 360, "none") == (None, None)

    gnone, _, _ = _new_env(tmp_path / "none_check", ("cell_01_config.py",))
    assert gnone["BLUR_MODE"] == "none"
    assert g["BLUR_MODE"] == "none"

    old_blur = g["PROFILES"]["pc"]["blur_mode"]
    g["PROFILES"]["pc"]["blur_mode"] = "static"
    g["apply_notebook_profile"]("pc")
    assert g["BLUR_MODE"] == "static" and g["EPISODES_DIR"] == eps
    g["PROFILES"]["pc"]["blur_mode"] = old_blur
    g["apply_notebook_profile"]("pc")
    assert g["BLUR_MODE"] == "none"


def test_notebook_profiles_and_build(tmp_path, monkeypatch):
    from build_colab_nb import combine_cells
    src_nb_dir = os.path.join(BASE, "notebook", "src")
    if src_nb_dir not in sys.path:
        sys.path.insert(0, src_nb_dir)
    import nb_runtime

    for prof, out_name in (("colab", "colab-suba-hardsub-v3.ipynb"),
                           ("kaggle", "kaggle-suba-hardsub-v3.ipynb")):
        r = subprocess.run(
            [sys.executable, "notebook/build_colab_nb.py", "--profile", prof, "--check"],
            capture_output=True, text=True, cwd=BASE,
        )
        assert r.returncode == 0, r.stderr + r.stdout
        nb_path = os.path.join(BASE, "notebook", out_name)
        assert os.path.getsize(nb_path) < 35_000, os.path.getsize(nb_path)
        nb = json.load(open(nb_path, encoding="utf-8"))
        assert len(nb["cells"]) == 21, len(nb["cells"])
        headers = [c for c in nb["cells"] if "".join(c.get("source", [])).startswith("## ")]
        assert headers and all(c["cell_type"] == "markdown" for c in headers)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert all(len(c.get("source", [])) < 80 for c in code_cells)

        srcs = ["".join(c.get("source", [])) for c in nb["cells"]]
        cfg_src = next(s for s in srcs if "run_config(" in s)
        assert cfg_src.lstrip().startswith('DRAMA_NAME = ""')
        assert cfg_src.index('DRAMA_NAME = ""') < cfg_src.index("run_config(")

        monkeypatch.setenv("SUBA_REPO_DIR", BASE)
        g2 = {"__name__": "__main__"}
        orig_makedirs = os.makedirs
        try:
            os.makedirs = lambda *a, **kw: None
            exec(compile(cfg_src, "config-" + prof, "exec"), g2)
        finally:
            os.makedirs = orig_makedirs

        assert set(g2["PROFILES"]) == {"colab", "kaggle", "pc", "vm", "instabox"}
        assert "termux" not in g2["PROFILES"]
        assert g2["PROFILE"] == prof
        assert any("drive.mount" in s for s in srcs) == (prof == "colab")
        if prof == "kaggle":
            assert g2["EPISODES_DIR"].startswith("/kaggle/input/")
            assert g2["BASE_OUT_DIR"].startswith("/kaggle/working/")
            assert g2["FPS"] == 2.5 and g2["UPSCALE"] == 1 and g2["TEXT_GATE"] is False
            assert g2["WHISPER_ENABLED"] is False and g2["OCR_WORKERS"] == 2
        else:
            assert g2["EPISODES_DIR"].startswith("/content/drive/")
            assert g2["FPS"] == 2.5 and g2["UPSCALE"] == 1 and g2["TEXT_GATE"] is False
            assert g2["WHISPER_ENABLED"] is False and g2["OCR_WORKERS"] == 1
        assert g2["OCR_ENGINE"] == "rapidocr3-gpu"
        assert g2["STEP_MODEL"] == "step-3.7-flash"
        assert "NVENC_PRESET" in g2 and "RENDER_WORKERS" in g2 and "BITRATE_FACTOR" in g2

        install_src = next(s for s in srcs if "pip install" in s)
        assert '"git", "clone"' in install_src and "https://github.com/dayate/0c3r.git" in install_src
        assert "rapidocr" in install_src and "rapidocr-onnxruntime" not in install_src
        assert "onnxruntime-gpu" in install_src
        assert "transformers" not in install_src and "sentencepiece" not in install_src
        assert "gradio" not in install_src
        assert not any("build_gradio_app" in s for s in srcs)
        assert "tqdm" in install_src

        for stg in ("calibrate", "ocr", "translate", "render", "retry", "merge_srt", "merge_vid"):
            assert any(f'run_stage(globals(), "{stg}")' in s for s in srcs), stg
        assert any("run_batch(globals())" in s and 'BATCH_ORDER = "series_first"' in s for s in srcs)

        if prof == "colab":
            assert "nvidia-cudnn-cu13" in install_src and "nvidia-cublas-cu12" in install_src
            pip_colab = [l for l in install_src.split("\n") if l.startswith("!pip install")]
            assert pip_colab and "nvidia-cudnn-cu12" not in pip_colab[0]
            ort_lines = [l for l in pip_colab if "onnxruntime-gpu" in l]
            assert ort_lines and ort_lines[0] == pip_colab[-1]
            assert "--force-reinstall" in ort_lines[0] and "--no-deps" in ort_lines[0]
            assert "CUDAExecutionProvider" in install_src

    assert list(nb_runtime.STAGE_CELLS) == [
        "calibrate", "ocr", "translate", "render", "retry", "merge_srt", "merge_vid"
    ]
    ocr_src = combine_cells(
        nb_runtime.STAGE_CELLS["ocr"],
        SHARED,
        after_cell=nb_runtime.STAGE_AFTER["ocr"],
    )
    for kw in ("log-colab.txt", "def preflight(", "preflight(min_free_gb=5)",
               "def extract_episode", "def ocr_episode", "def whisper_episode",
               "def _extract_skip", "_silence_rapidocr", "_strip_ansi"):
        assert kw in ocr_src
    assert "def translate_episode" not in ocr_src
    assert (ocr_src.index("def validate_segments")
            < ocr_src.index("log-colab.txt")
            < ocr_src.index("preflight(min_free_gb=5)")
            < ocr_src.index("def extract_episode")
            < ocr_src.index("def ocr_episode")
            < ocr_src.index("def whisper_episode"))
    assert ocr_src.count("from tqdm import tqdm") == 3
    assert "dlog(" in ocr_src and "set_postfix_str" in ocr_src and "tqdm.write" not in ocr_src

    tr_src = combine_cells(nb_runtime.STAGE_CELLS["translate"], SHARED)
    assert (tr_src.index("def validate_segments")
            < tr_src.index("log-colab.txt")
            < tr_src.index("def translate_episode"))
    assert tr_src.count("from tqdm import tqdm") == 1
    assert "dlog(" in tr_src and "set_postfix_str" in tr_src and "tqdm.write" not in tr_src

    render_src = combine_cells(nb_runtime.STAGE_CELLS["render"], SHARED)
    assert "def validate_segments" in render_src
    assert "from tqdm import tqdm" in render_src
    assert len(re.findall(r"(?<![A-Za-z0-9_])print\(", render_src)) == 1
    assert "RENDER_WORKERS" in render_src and '"-hwaccel", "cuda"' in render_src
    assert '"-preset", nv_preset' in render_src and '"p6"' not in render_src
    assert '"hevc_nvenc"' in render_src and '"h264_nvenc"' in render_src
    assert "selesai" in render_src and "dlog(" in render_src
    assert "set_postfix_str" in render_src and "tqdm.write" not in render_src

    merge_srt_src = combine_cells(nb_runtime.STAGE_CELLS["merge_srt"], SHARED)
    assert "def validate_segments" in merge_srt_src and "def fmt_hms" in merge_srt_src


def test_nb_runtime_preserves_overrides_and_loads_shared_once(tmp_path, monkeypatch):
    src_nb_dir = os.path.join(BASE, "notebook", "src")
    if src_nb_dir not in sys.path:
        sys.path.insert(0, src_nb_dir)
    import nb_runtime

    custom_eps_dir = tmp_path / "custom_eps"
    custom_eps_dir.mkdir()
    custom_eps = str(custom_eps_dir)
    custom_out = str(tmp_path / "custom_out")
    ns = {
        "__name__": "__main__",
        "DRAMA_NAME": "OverrideDrama",
        "BLUR_MODE": "static",
        "EPISODES_DIR": custom_eps,
        "BASE_OUT_DIR": custom_out,
        "MAX_EPISODES": 0,
    }
    nb_runtime.run_config(ns, profile="colab", repo_dir=BASE)
    assert ns["DRAMA_NAME"] == "OverrideDrama"
    assert ns["BLUR_MODE"] == "static"
    assert ns["EPISODES_DIR"] == custom_eps
    assert "srt_utils.py" in ns["_SUBA_LOADED_SHARED"]

    exec_counts = {}
    orig_exec_shared = nb_runtime._exec_shared_once

    def _counting_exec(target_ns, inc_name, shared_dir=nb_runtime.SHARED_DIR):
        already = inc_name in target_ns.get("_SUBA_LOADED_SHARED", set())
        exec_counts[inc_name] = exec_counts.get(inc_name, 0) + (0 if already else 1)
        return orig_exec_shared(target_ns, inc_name, shared_dir=shared_dir)

    monkeypatch.setattr(nb_runtime, "_exec_shared_once", _counting_exec)
    nb_runtime.run_stage(ns, "render")
    nb_runtime.run_stage(ns, "merge_srt")
    assert exec_counts.get("srt_utils.py", 0) == 0
    assert exec_counts.get("validate.py", 0) == 1
    assert exec_counts.get("qa_density.py", 0) == 1


def test_gradio_cell(tmp_path):
    eps = str(tmp_path / "eps")
    out = str(tmp_path / "out")
    os.makedirs(eps)
    os.makedirs(out)
    stem = "第000001集"
    open(os.path.join(eps, stem + ".mp4"), "wb").write(b"0")

    gg = {
        "__name__": "__main__",
        "GRADIO_AUTOLAUNCH": False,
        "EPISODES_DIR": eps,
        "PER_EP_DIR": os.path.join(out, "per_episode"),
        "HARDSUB_EP_DIR": os.path.join(out, "episodes_hardsub_id"),
        "BASE_OUT_DIR": out,
        "PROFILE": "colab",
        "PROFILES": {"colab": {"note": "tes"}, "kaggle": {"note": "tes"}},
        "BLUR_MODE": "none",
    }
    calls_gradio = []
    gg["apply_notebook_profile"] = lambda name, **_kw: calls_gradio.append(("profile", name))
    for fn in ("extract_episode", "ocr_episode", "whisper_episode",
               "translate_episode", "render_episode"):
        def _mk(fn_name):
            def _stub(vid_path, i=None, total=None):
                calls_gradio.append((fn_name, os.path.basename(vid_path)))
            return _stub
        gg[fn] = _mk(fn)

    exec(compile(_read_cell("cell_10_gradio.py"), "gradio", "exec"), gg)
    assert callable(gg["build_gradio_app"])
    demo = gg["build_gradio_app"]()
    assert type(demo).__name__ == "Blocks"

    gg["_run_job"]("colab", "static", [stem + ".mp4"], None)
    assert calls_gradio[0] == ("profile", "colab")
    assert [c[0] for c in calls_gradio[1:]] == [
        "extract_episode", "ocr_episode", "whisper_episode", "translate_episode", "render_episode"
    ]
    assert gg["BLUR_MODE"] == "static" and gg["_job_snapshot"]()["done"] is True

    gg["_run_job"]("colab", "none", [], None)
    assert gg["_job_snapshot"]()["error"] is not None


def test_debug_log_and_dlog(tmp_path):
    dbg_src = _read_cell("cell_01c_debug_log.py")
    dbg_dir = str(tmp_path / "debug_log")
    os.makedirs(dbg_dir, exist_ok=True)
    dbg_ns = {"__name__": "__main__", "BASE_OUT_DIR": dbg_dir}
    orig_out, orig_err = sys.stdout, sys.stderr
    try:
        exec(compile(dbg_src, "debug_log", "exec"), dbg_ns)
        log_path = os.path.join(dbg_dir, "log-colab.txt")
        assert os.path.exists(log_path)
        assert sys.stdout is not orig_out
        print("baris tes debug log", flush=True)
        print("\x1b[32m[INFO] hijau\x1b[0m dan \x1b[33mkuning\x1b[0m", flush=True)
        log_txt = open(log_path, encoding="utf-8").read()
        assert "sesi debug-log" in log_txt
        assert "baris tes debug log" in log_txt
        assert "[INFO] hijau dan kuning" in log_txt and "\x1b[" not in log_txt
        assert dbg_ns["_strip_ansi"]("\x1b[31mX\x1b[0m") == "X"

        exec(compile(dbg_src, "debug_log", "exec"), dbg_ns)
        log_txt2 = open(log_path, encoding="utf-8").read()
        assert log_txt2.count("[debug-log] aktif") == 1 and "sudah aktif" in log_txt2

        dbg_ns["stop_debug_log"]()
        assert sys.stdout is orig_out and sys.stderr is orig_err
        assert "debug-log berhenti" in open(log_path, encoding="utf-8").read()
    finally:
        sys.stdout, sys.stderr = orig_out, orig_err

    dbg_ns2 = {"__name__": "__main__"}
    exec(compile(dbg_src, "debug_log", "exec"), dbg_ns2)
    assert sys.stdout is orig_out and dbg_ns2.get("_LOG_PATH") is None

    dbg_dir3 = str(tmp_path / "debug_log3")
    os.makedirs(dbg_dir3, exist_ok=True)
    dbg_ns3 = {"__name__": "__main__", "BASE_OUT_DIR": dbg_dir3}
    orig_out3, orig_err3 = sys.stdout, sys.stderr
    try:
        exec(compile(dbg_src, "debug_log", "exec"), dbg_ns3)
        log3 = os.path.join(dbg_dir3, "log-colab.txt")
        tee3 = sys.stdout
        buf3 = io.StringIO()
        tee3._stream = buf3
        try:
            dbg_ns3["dlog"]("[extract] chunk 0-600s frames=10 1.2s")
            dbg_ns3["dlog"]("\x1b[32m[ocr] hijau\x1b[0m")
        finally:
            tee3._stream = orig_out3
        log3_txt = open(log3, encoding="utf-8").read()
        assert "[extract] chunk 0-600s frames=10 1.2s" in log3_txt
        assert "[ocr] hijau" in log3_txt and "\x1b[" not in log3_txt
        assert buf3.getvalue() == ""
        dbg_ns3["stop_debug_log"]()
        assert sys.stdout is orig_out3
    finally:
        sys.stdout, sys.stderr = orig_out3, orig_err3

    dbg_ns2["dlog"]("[extract] tanpa tee aktif")
    assert sys.stdout is orig_out
