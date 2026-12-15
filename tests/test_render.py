import contextlib
import importlib.util
import io
import json
import logging
import os
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import wave

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import local_pipeline as lp


def _make_vid(path, size="640x360", dur="4"):
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
         f"testsrc=size={size}:rate=24", "-t", str(dur), "-c:v", "libx264",
         "-pix_fmt", "yuv420p", path],
        check=True,
    )


def test_local_logging_terminal():
    lp.setup_logging()
    sh_term = [h for h in lp.log.handlers if type(h) is logging.StreamHandler]
    assert len(sh_term) == 1 and sh_term[0].level == logging.WARNING
    fh_log = [h for h in lp.log.handlers if isinstance(h, logging.FileHandler)]
    assert len(fh_log) == 1 and fh_log[0].level == logging.NOTSET


def test_local_render_blur_and_720p(tmp_path):
    src = str(tmp_path / "in.mp4")
    _make_vid(src, size="640x360", dur="4")
    segs = [
        {"start": 0.5, "end": 1.5, "text_zh": "你好", "text_id": "Halo", "bbox": [0.2, 0.66, 0.8, 0.72]},
        {"start": 2.0, "end": 3.0, "text_zh": "再见", "text_id": "Sampai jumpa", "bbox": [0.25, 0.67, 0.75, 0.73]},
    ]
    old_state = (lp.ALWAYS_BLUR, lp.OUTPUT_720P, lp.BLUR_MODE, lp.WORK_DIR)
    lp.WORK_DIR = str(tmp_path / "work")
    os.makedirs(lp.WORK_DIR, exist_ok=True)
    try:
        out = str(tmp_path / "out.mp4")
        lp.render_hardsub(src, "", out, segs, 640, 360)
        assert os.path.getsize(out) > 0

        bad = str(tmp_path / "bad.mp4")
        with open(bad, "wb") as f:
            f.write(b"\x00" * 48)
        assert not lp._hardsub_ok(bad)
        assert lp._hardsub_ok(out)

        band = lp.compute_band(segs, 360)
        lp.ALWAYS_BLUR = True
        fc, _ = lp.build_blur(segs, band, 640, 360, "static")
        assert "enable=" not in fc, fc
        lp.ALWAYS_BLUR = False
        fc2, _ = lp.build_blur(segs, band, 640, 360, "static")
        assert "enable=" in fc2

        assert lp.BLUR_RADIUS == 20
        lp.ALWAYS_BLUR = True
        fc_dyn, _ = lp.build_blur(segs, band, 640, 360, "dynamic")
        assert "gblur=sigma=7.5" in fc_dyn and "boxblur" not in fc_dyn, fc_dyn
        assert "between(t,0.100,1.900)" in fc_dyn, fc_dyn
        no_bbox = [{"start": 0.5, "end": 1.5, "text_zh": "你好", "text_id": "Halo"}]
        fc_nb, _ = lp.build_blur(no_bbox, band, 640, 360, "dynamic")
        assert fc_nb is not None and "between(t,0.100,1.900)" in fc_nb, fc_nb

        many = [{"start": 0, "end": 1, "text_zh": "x"} for _ in range(lp.DYNAMIC_MAX_BOX + 1)]
        assert lp._blur_mode_for(many, "dynamic") == "static"
        assert lp._blur_mode_for(many[:-1], "dynamic") == "dynamic"
        assert lp._blur_mode_for(many, "static") == "static"
        assert lp._blur_mode_for(many, "none") == "none"

        assert lp.build_blur(segs, band, 640, 360, "none") == (None, None)
        out_none = str(tmp_path / "out_none.mp4")
        lp.render_hardsub(src, "", out_none, segs, 640, 360, blur_mode="none")
        assert os.path.getsize(out_none) > 0

        band1 = (0.169, 0.63, 0.831, 0.718)
        mv_static = lp.subtitle_margin_v("static", band1, 1080, 1920, 45)
        assert 595 <= mv_static <= 605, mv_static
        assert lp.subtitle_margin_v("dynamic", band1, 1080, 1920, 45) == mv_static
        assert lp.subtitle_margin_v("none", band1, 1080, 1920, 45) == 115
        assert lp.subtitle_margin_v("none", None, 1080, 1920, 45) == 115
        out_mv = str(tmp_path / "out_mv.mp4")
        lp.render_hardsub(src, "", out_mv, segs, 640, 360, blur_mode="none")
        ass_mv = open(os.path.join(lp.WORK_DIR, "out_mv.ass"), encoding="utf-8").read()
        assert ",30,30,21,1" in ass_mv, ass_mv

        big = str(tmp_path / "big.mp4")
        _make_vid(big, size="1920x1080", dur="2")
        assert lp.OUTPUT_720P is False
        assert lp.output_size(1920, 1080) is None
        assert lp.output_size(1080, 1920) is None
        lp.OUTPUT_720P = True
        assert lp.output_size(1920, 1080) == (1280, 720)
        assert lp.output_size(1080, 1920) == (720, 1280)
        assert lp.output_size(640, 360) is None
        out_big = str(tmp_path / "out_big.mp4")
        lp.render_hardsub(big, "", out_big, segs, 1920, 1080)
        assert lp.probe(out_big)[1:] == (1280, 720)
        lp.OUTPUT_720P = False
        out_big2 = str(tmp_path / "out_big2.mp4")
        lp.render_hardsub(big, "", out_big2, segs, 1920, 1080)
        assert lp.probe(out_big2)[1:] == (1920, 1080)
        lp.OUTPUT_720P = True
        out_big3 = str(tmp_path / "out_big3.mp4")
        lp.render_hardsub(big, "", out_big3, segs, 1920, 1080, blur_mode="static")
        assert lp.probe(out_big3)[1:] == (1280, 720)

        lp_src = open(lp.__file__, encoding="utf-8").read()
        assert '"-preset", "p5"' in lp_src and '"p6"' not in lp_src
        assert '"hevc_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "28", "-b:v", "0"' in lp_src
    finally:
        lp.ALWAYS_BLUR, lp.OUTPUT_720P, lp.BLUR_MODE, lp.WORK_DIR = old_state


def test_local_translate_chain_and_overrides(tmp_path, monkeypatch):
    old_cache_path = lp.TR_CACHE_PATH
    old_ovr = (lp.GLOSSARY_NAMES, lp.NAME_OVERRIDES)
    old_providers = (lp.cf_translate, lp.llama_translate, lp.gemini_translate, lp.tiprouter_translate)
    old_cf_url = lp.CF_API_URL
    old_delay = lp.TRANSLATE_RETRY_DELAY
    lp.TR_CACHE_PATH = str(tmp_path / "cache.json")
    try:
        lp._cache.clear()
        lp._cache_prov.clear()
        calls = []

        def fake_cf(lines, model=None):
            calls.append((model, list(lines)))
            return [{"你好": "Halo", "再见": "Sampai jumpa"}.get(t, "Terjemahan") for t in lines]

        lp.cf_translate = fake_cf
        segs2, failed2 = lp.translate_segments([{"text_zh": "你好"}, {"text_zh": "再见"}, {"text_zh": "你好"}])
        assert failed2 == [] and calls == [(lp.CF_MODELS[0], ["你好", "再见"])]
        assert segs2[0]["text_id"] == "Halo" and segs2[2]["text_id"] == "Halo"
        assert lp._cache_prov.get(lp._cache_key("你好")) == lp.CF_MODELS[0]

        lp._cache.clear()
        lp._cache_prov.clear()
        calls2 = []
        lp.cf_translate = lambda lines, model=None: (calls2.append(model), None)[1]
        lp.gemini_translate = lambda lines, model: (
            calls2.append(model),
            ["Tes" for _ in lines] if model == "gemini-flash-lite-latest" else None,
        )[1]
        segs3, failed3 = lp.translate_segments([{"text_zh": "测试"}])
        assert failed3 == [] and segs3[0]["text_id"] == "Tes"
        assert calls2 == list(lp.CF_MODELS) + ["gemini-3.6-flash", "gemini-flash-lite-latest"]
        assert lp._cache_prov.get(lp._cache_key("测试")) == "gemini-flash-lite-latest"

        lp._cache.clear()
        lp._cache_prov.clear()
        calls_s = []
        lp.cf_translate = lambda lines, model=None: None
        lp.gemini_translate = lambda lines, model: (calls_s.append(model), None)[1]
        lp.tiprouter_translate = lambda lines, model: (calls_s.append("step"), ["Tes" for _ in lines])[1]
        segs_s, failed_s = lp.translate_segments([{"text_zh": "测试"}])
        assert failed_s == [] and segs_s[0]["text_id"] == "Tes"
        assert calls_s == list(lp.GEMINI_MODELS) + ["step"]
        assert lp._cache_prov.get(lp._cache_key("测试")) == "step"

        lp._cache.clear()
        lp._cache_prov.clear()
        lp.cf_translate = lambda lines, model=None: None
        lp.gemini_translate = lambda lines, model: None
        lp.tiprouter_translate = lambda lines, model: None
        segs4, failed4 = lp.translate_segments([{"text_zh": "你好"}])
        assert len(failed4) == 1 and failed4[0]["text_zh"] == "你好"
        assert segs4[0]["text_id"] == "" and lp.validate_segments(segs4)

        lp._cache.clear()
        lp._cache_prov.clear()
        calls_p = []
        lp.cf_translate = lambda lines, model=None: (calls_p.append((model, list(lines))), None)[1]
        lp.gemini_translate = lambda lines, model: (calls_p.append((model, list(lines))), None)[1]
        lp.tiprouter_translate = lambda lines, model: (calls_p.append(("step", list(lines))), None)[1]
        segs_p, failed_p = lp.translate_segments([{"text_zh": "ALSURR 120."}, {"text_zh": "你好"}])
        assert len(failed_p) == 1 and segs_p[0]["text_id"] == "ALSURR 120."
        assert lp._cache_prov.get(lp._cache_key("ALSURR 120.")) == "passthrough"
        assert calls_p == [(m, ["你好"]) for m in lp.CF_MODELS] + [(m, ["你好"]) for m in lp.GEMINI_MODELS] + [("step", ["你好"])]

        lp.cf_translate, lp.llama_translate, lp.gemini_translate, lp.tiprouter_translate = old_providers
        seen2 = {}

        class _FakeResp2:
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
        lp.GLOSSARY_NAMES, lp.NAME_OVERRIDES, _ = lp.load_glossary(str(tmp_glos))
        monkeypatch.setenv("TIPROUTER_API_KEY", "test-key")
        monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: (seen2.update({"data": req.data.decode("utf-8")}), _FakeResp2())[1])
        out2 = lp.tiprouter_translate(["韩沐宸你好"], lp.STEP_MODEL)
        assert out2 == ["Halo Han Muchen"]
        assert "Han Muchen" in seen2["data"] and "韩沐宸" not in seen2["data"]
        payload2 = json.loads(seen2["data"])
        assert payload2["model"] == lp.STEP_MODEL and payload2["temperature"] == 0
        assert payload2["messages"][0]["content"] == lp._build_translate_system()
        assert "1. Han Muchen你好" in payload2["messages"][1]["content"]
        assert lp.apply_name_overrides("温薏和闺蜜") == "Wen Yi和sahabat"
        assert lp.apply_name_overrides("瘟疫") == "Wen Yi"

        calls429 = {"n": 0}

        def _fake_429(req, timeout=None):
            calls429["n"] += 1
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, None)

        monkeypatch.setenv("CF_API_TOKEN", "test-cf-key")
        lp.CF_API_URL = "https://api.cloudflare.com/client/v4/accounts/test-cf-account/ai/v1/chat/completions"
        monkeypatch.setattr(urllib.request, "urlopen", _fake_429)
        assert lp.llama_translate(["你好"]) is None
        assert lp.llama_translate(["你好"]) is None
        assert calls429["n"] == 1
        lp._DOWN_UNTIL.clear()
        lp._COUNT_429.clear()

        calls503 = {"n": 0}

        def _fake_503(req, timeout=None):
            calls503["n"] += 1
            if calls503["n"] == 1:
                raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", {}, None)
            return _FakeResp2()

        lp.TRANSLATE_RETRY_DELAY = 0
        monkeypatch.setattr(urllib.request, "urlopen", _fake_503)
        assert lp.llama_translate(["你好"]) == ["Halo Han Muchen"]
        assert calls503["n"] == 2

        assert lp._clean_id("Halo\u202fDunia") == "Halo Dunia"
        assert lp._clean_id("a\u00a0b") == "a b"

        lp._cache.clear()
        lp._cache_prov.clear()
        lp.cf_translate = lambda lines, model=None: None
        lp.gemini_translate = lambda lines, model: None
        lp.tiprouter_translate = lambda lines, model: ['"Sudah dipikirkan dengan baik"']
        segs5, failed5 = lp.translate_segments([{"text_zh": "我想好了"}])
        assert failed5 == [] and segs5[0]["text_id"] == "Sudah dipikirkan dengan baik"
    finally:
        lp.TR_CACHE_PATH = old_cache_path
        lp.GLOSSARY_NAMES, lp.NAME_OVERRIDES = old_ovr
        lp.cf_translate, lp.llama_translate, lp.gemini_translate, lp.tiprouter_translate = old_providers
        lp.CF_API_URL = old_cf_url
        lp.TRANSLATE_RETRY_DELAY = old_delay
        lp._DOWN_UNTIL.clear()
        lp._COUNT_429.clear()


def test_local_validate_normalize_namecard_credit():
    good = [
        {"start": 0.5, "end": 1.5, "text_zh": "你好", "text_id": "Halo"},
        {"start": 2.0, "end": 3.0, "text_zh": "再见", "text_id": "Sampai jumpa"},
    ]
    assert lp.validate_segments(good) == []
    assert lp.validate_segments([
        {"start": 0.5, "end": 2.5, "text_zh": "你好", "text_id": "Halo"},
        {"start": 2.0, "end": 3.0, "text_zh": "再见", "text_id": "Sampai jumpa"},
    ])
    assert lp.validate_segments([{"start": 0.5, "end": 1.5, "text_zh": "你好", "text_id": "你好"}])

    bad = [
        {"start": 2.0, "end": 4.42, "text_zh": "你好吗", "text_id": "Apa kabar kamu hari ini"},
        {"start": 3.64, "end": 5.1, "text_zh": "很好", "text_id": "Aku baik-baik saja, terima kasih"},
        {"start": 4.84, "end": 5.19, "text_zh": "谢谢", "text_id": "Terima kasih banyak ya"},
        {"start": 6.0, "end": 6.35, "text_zh": "再见", "text_id": "Sampai jumpa lagi nanti ya"},
        {"start": 10.0, "end": 12.0, "text_zh": "我想去看看那个地方",
         "text_id": "Aku ingin pergi melihat tempat itu besok pagi"},
    ]
    assert lp.validate_segments(bad)
    fixed, nstats = lp.normalize_segments(bad)
    assert lp.validate_segments(fixed) == []
    assert all(len(l) <= 42 for s in fixed for l in (s["text_id"] or "").split("\n"))
    assert nstats["trimmed"] >= 2 and nstats["wrapped"] >= 1

    card = {"start": 119.0, "end": 121.0, "text_zh": "丰宸集团总裁", "bbox": [0.05, 0.50, 0.12, 0.65]}
    assert lp.is_name_card(card["text_zh"], card["bbox"])
    assert lp.is_name_card("韩沐宸", [0.05, 0.50, 0.10, 0.62])
    assert not lp.is_name_card("你好吗", [0.2, 0.66, 0.8, 0.72])
    assert not lp.is_name_card("我是他的助理", [0.2, 0.66, 0.8, 0.72])
    kept, n_cards = lp.drop_name_cards([card, good[0]])
    assert n_cards == 1 and len(kept) == 1

    assert lp._is_credit_line("字幕by索兰娅")
    assert lp._is_credit_line("字幕 by 索兰娅")
    assert not lp._is_credit_line("你好吗")
    cred = [
        {"start": 156.0, "end": 158.0, "text_zh": "字幕by索兰娅", "text_id": "Subtitel oleh Solanya"},
        {"start": 1.0, "end": 2.0, "text_zh": "你好", "text_id": "Halo"},
    ]
    fixed_c, ns_c = lp.normalize_segments(cred)
    assert len(fixed_c) == 1 and fixed_c[0]["text_zh"] == "你好" and ns_c["dropped"] == 1


def test_local_ocr_sig_perf_config_and_profiles():
    a = np.zeros((64, 96, 3), dtype=np.uint8)
    assert lp._frame_sig(a) == lp._frame_sig(a.copy())
    assert lp._frame_sig(a) != lp._frame_sig(a + 1)

    old_profile = lp.PROFILE
    try:
        lp.apply_profile("pc")
        assert lp.FPS == 2.5
        assert lp.WHISPER_MODEL == "small"
        assert lp.WHISPER_BEAM == 1
        assert lp._whisper_fingerprint()["model"] == "small"
        assert lp._whisper_fingerprint()["beam_size"] == 1

        fp = lp.fingerprint()
        assert json.loads(json.dumps(fp)) == fp
        assert isinstance(fp["roi"], list)

        profs = lp.load_profiles()
        assert set(profs) == {"colab", "kaggle", "pc", "vm", "instabox"}
        assert "termux" not in profs
        for name, p in profs.items():
            for k in ("platform", "episodes_dir", "base_out_dir", "fps", "roi",
                      "min_conf", "upscale", "whisper_model", "whisper_beam", "blur_mode",
                      "ocr_engine"):
                assert k in p, (name, k)
        assert profs["colab"]["ocr_engine"] == "rapidocr3-gpu"
        assert profs["kaggle"]["ocr_engine"] == "rapidocr3-gpu"
        for cpu_prof in ("pc", "vm", "instabox"):
            assert profs[cpu_prof]["ocr_engine"] == "rapidocr1-cpu"
        assert profs["colab"]["mount_drive"] is True
        assert profs["kaggle"]["mount_drive"] is False
        assert profs["kaggle"]["episodes_dir"].startswith("/kaggle/input/")
        assert profs["colab"]["fps"] == 2.5 and profs["colab"]["whisper_model"] == "large-v3-turbo"
        assert profs["colab"]["whisper_beam"] == 5 and profs["colab"]["upscale"] == 1

        lp.apply_profile("colab")
        assert lp.PROFILE == "colab" and lp.FPS == 2.5
        assert lp.WHISPER_MODEL == "large-v3-turbo" and lp.WHISPER_BEAM == 5
        assert lp.OCR_ENGINE == "rapidocr3-gpu"
        assert lp.fingerprint()["profile"] == "colab"
        assert lp.fingerprint()["ocr"] == "rapidocr3-gpu"
        assert lp._whisper_fingerprint()["profile"] == "colab"

        lp.apply_profile("pc")
        assert lp.PROFILE == "pc" and lp.FPS == 2.5 and lp.WHISPER_MODEL == "small"
        assert lp.OCR_ENGINE == "rapidocr1-cpu" and lp.CRF == 26
        assert lp.fingerprint()["profile"] == "pc"
        assert lp.fingerprint()["ocr"] == "rapidocr1-cpu"

        with pytest.raises(ValueError):
            lp.apply_profile("termux")
    finally:
        lp.apply_profile(old_profile)


def test_local_fuse_and_rescan(tmp_path):
    src = str(tmp_path / "in.mp4")
    _make_vid(src, size="640x360", dur="4")

    ocr = [{"start": 0.0, "end": 2.0, "text_zh": "你好", "bbox": [0.2, 0.66, 0.8, 0.72]}]
    wh = [
        {"start": 0.2, "end": 1.8, "text": "你好",
         "words": [{"start": 0.2, "end": 1.0, "word": "你"}, {"start": 1.0, "end": 1.8, "word": "好"}]},
        {"start": 3.0, "end": 3.8, "text": "再见", "words": []},
    ]
    fused, fstats = lp.fuse_segments(ocr, wh)
    assert fused[0]["start"] == 0.2 and fused[0]["end"] == 1.8
    assert fstats["whisper_only"] == 1 and len(fused) == 2
    assert fused[1]["source"] == "asr"

    ocr_c = [{"start": 0.0, "end": 2.0, "text_zh": "你好", "bbox": [0.2, 0.66, 0.8, 0.72]}]
    wh_c = [{"start": 0.5, "end": 1.5, "text": "今天天气很好",
             "words": [{"start": 0.5, "end": 1.0, "word": "今天"},
                       {"start": 1.0, "end": 1.5, "word": "天气很好"}]}]
    fused_c, fstats_c = lp.fuse_segments(ocr_c, wh_c)
    assert fused_c[0]["start"] == 0.0 and fused_c[0]["end"] == 2.0
    assert fused_c[0]["conflict"] is True
    assert fstats_c["conflict"] == 1 and fstats_c["timing_fixed"] == 0

    orig_engine, orig_crop, orig_batch = lp.get_engine, lp.load_crop, lp.ocr_batch
    old_up = lp.UPSCALE
    lp.get_engine = lambda: object()
    lp.load_crop = lambda p: (None, 640, 360, 600, 300, True)
    calls = {"n": 0}

    def _fake_batch(engine, frames):
        calls["n"] += 1
        return [("我要睡了", [0.4, 0.66, 0.6, 0.72])] if calls["n"] == 2 else [("", None)]

    lp.ocr_batch = _fake_batch
    try:
        fused2 = [
            {"start": 0.0, "end": 0.5, "text_zh": "你好", "bbox": [0.2, 0.66, 0.8, 0.72],
             "source": "ocr", "conflict": False, "timing_unverified": False},
            {"start": 1.0, "end": 1.6, "text_zh": "睡了", "bbox": None,
             "source": "asr", "conflict": False, "timing_unverified": False},
            {"start": 2.0, "end": 2.6, "text_zh": "干杯", "bbox": None,
             "source": "asr", "conflict": False, "timing_unverified": False},
        ]
        out_rs, rstats, dropped = lp.rescan_misses(src, fused2)
    finally:
        lp.get_engine, lp.load_crop, lp.ocr_batch = orig_engine, orig_crop, orig_batch

    assert rstats == {"rescanned": 2, "recovered": 1, "still_missing": 1, "dropped": 1}, rstats
    rec = [s for s in out_rs if s["start"] == 1.0][0]
    assert rec["text_zh"] == "我要睡了" and rec["source"] == "ocr-rescan"
    assert rec["bbox"] == [0.4, 0.66, 0.6, 0.72]
    assert not [s for s in out_rs if s.get("text_zh") == "干杯"]
    assert [d for d in dropped if d["text_zh"] == "干杯" and d["reason"] == "asr_rescan_failed"]
    assert lp.UPSCALE == old_up

    fp = lp._whisper_fingerprint()
    assert fp["vad_mode"] == "per-chunk" and fp["temperature"] == [0.0, 0.2, 0.4]
    assert fp["no_speech_max"] == lp.NO_SPEECH_MAX == 0.5
    assert fp["drop_repeat_asr"] == lp.DROP_REPEAT_ASR == 3
    assert fp["drop_failed_asr"] == 1 and fp["model"] == "small" and fp["beam_size"] == 1

    rep = [{"start": float(i), "end": float(i) + 0.9, "text": t} for i, t in enumerate(
        ["我只想要把你弄得很快", "我只想要把你弄得很快", "我只想要把你弄得很快",
         "我只想要把你弄得很快", "换一句", "换一句", "别的"])]
    kept, n_rep = lp.drop_repeat_asr(rep)
    assert n_rep == 3
    assert [s["text"] for s in kept] == ["我只想要把你弄得很快", "换一句", "换一句", "别的"]


def test_local_whisper_vad_filters(tmp_path):
    fw_vad = pytest.importorskip("faster_whisper.vad")
    orig_gst = fw_vad.get_speech_timestamps
    try:
        fw_vad.get_speech_timestamps = lambda audio, vad_options=None, sampling_rate=16000: [
            {"start": 0, "end": len(audio)}
        ]
        nswav = str(tmp_path / "nospeech.wav")
        with wave.open(nswav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(struct.pack("<16000h", *([1000] * 16000)))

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

        lp._cpu_model = None
        ns = lp._transcribe_chunk(_NsModel(), nswav, 0.0, 1.0)
        assert len(ns) == 1 and ns[0]["text"] == "再见" and ns[0]["no_speech_prob"] == 0.4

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
        lp._cpu_model = None
        pc = lp._transcribe_chunk(cm, nswav, 0.0, 1.0)
        assert cm.calls == [8000, 8000] and len(pc) == 2
        assert pc[0]["start"] == 0.0 and pc[0]["end"] == 0.5
        assert pc[1]["start"] == 0.5 and pc[1]["end"] == 1.0
    finally:
        fw_vad.get_speech_timestamps = orig_gst
        lp._cpu_model = None


def test_local_parallel_and_ocr_api():
    old_ex, old_wh = lp.extract_segments, lp.whisper_episode
    calls = []

    def _fake_ocr(vid, dur):
        time.sleep(0.4)
        calls.append("ocr")
        return [{"start": 0.0, "end": 1.0, "text_zh": "你好"}], {"extract": 0.1, "ocr": 0.4}

    def _fake_wh(vid, dur):
        time.sleep(0.4)
        calls.append("whisper")
        return [], 0.4

    lp.extract_segments, lp.whisper_episode = _fake_ocr, _fake_wh
    try:
        t0 = time.time()
        o, _t, w, _tw = lp.parallel_ocr_whisper("x.mp4", 10.0)
        wall = time.time() - t0
    finally:
        lp.extract_segments, lp.whisper_episode = old_ex, old_wh
    assert sorted(calls) == ["ocr", "whisper"]
    assert wall < 0.7, f"paralel harus < 0.7s, dapat {wall:.2f}s"
    assert o[0]["text_zh"] == "你好" and w == []

    if importlib.util.find_spec("rapidocr_onnxruntime") is not None:
        from rapidocr_onnxruntime import RapidOCR as _ROCR
        eng = _ROCR()
        for m in ("text_detector", "text_recognizer", "sorted_boxes", "get_crop_img_list"):
            assert hasattr(eng, m)
        img = np.full((120, 400, 3), 255, dtype=np.uint8)
        res = lp.ocr_batch(eng, [(img, 400, 120)])
        assert isinstance(res, list) and len(res) == 1


def test_gradio_app_build():
    spec = importlib.util.spec_from_file_location("gradio_app", os.path.join(ROOT, "gradio_app.py"))
    gapp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gapp)
    demo_lp = gapp.build_app()
    assert type(demo_lp).__name__ == "Blocks"
    assert callable(gapp._run_job) and callable(gapp._start_run)


def test_local_extract_skip(tmp_path):
    src = str(tmp_path / "src.mp4")
    _make_vid(src, size="640x360", dur="4")
    per_ep = str(tmp_path / "per_episode")
    hard = str(tmp_path / "hardsub")
    merged = str(tmp_path / "merged")
    for d in (per_ep, hard, merged):
        os.makedirs(d, exist_ok=True)

    old = {k: getattr(lp, k) for k in ("PER_EP_DIR", "HARDSUB_DIR", "MERGED_DIR")}
    lp.PER_EP_DIR, lp.HARDSUB_DIR, lp.MERGED_DIR = per_ep, hard, merged
    try:
        stem = "skip_test"
        skip_vid = str(tmp_path / f"{stem}.mp4")
        shutil.copyfile(src, skip_vid)
        segs_skip = [{"start": 0.5, "end": 1.5, "text_zh": "你好", "text_id": "Halo",
                      "bbox": [0.2, 0.66, 0.8, 0.72]}]
        with open(os.path.join(per_ep, f"{stem}_ocr.json"), "w", encoding="utf-8") as f:
            json.dump({
                "episode": stem, "video_file": f"{stem}.mp4", "duration": 4.0,
                "width": 640, "height": 360, "fingerprint": lp.fingerprint(),
                "whisper_applied": True, "whisper_fingerprint": lp._whisper_fingerprint(),
                "segments": segs_skip,
            }, f, ensure_ascii=False)
        lp.write_srt(segs_skip, os.path.join(per_ep, f"{stem}_zh.srt"), "text_zh")
        lp.write_srt(segs_skip, os.path.join(per_ep, f"{stem}_id.srt"), "text_id")
        shutil.copyfile(src, os.path.join(hard, f"{stem}_id_hardsub.mp4"))

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            r = lp.process_episode(skip_vid, render=True)
        assert "== skip_test selesai" in buf.getvalue()
        assert "[ocr] chunk" not in buf.getvalue()
        assert "[extract]" not in buf.getvalue()
        assert r["segments"] == 1
        assert r["extract"] == 0.0 and r["ocr"] == 0.0 and r["whisper"] == 0.0
        assert r["translate"] == 0.0 and r["render"] == 0.0
    finally:
        for k, v in old.items():
            setattr(lp, k, v)
