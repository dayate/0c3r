"""Unit test lengkap untuk upgrade Paket 1-4 (performa, konteks drama, bugfix, parity)."""
import importlib.util
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
NB_DIR = ROOT / "notebook"
SRC = NB_DIR / "src"
SHARED = SRC / "shared"

for _p in (ROOT, NB_DIR, SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_colab_nb import expand_includes  # noqa: E402
from shared.drama_context import (  # noqa: E402
    build_translate_system_prompt,
    build_whisper_initial_prompt,
    load_or_build_drama_context,
)
from shared.job_state import JobState  # noqa: E402
from shared.srt_utils import write_srt  # noqa: E402
from shared.zh_norm import zh_match_score  # noqa: E402
import local_pipeline as lp  # noqa: E402


def _load_cfg_ns(tmp_path, profile="pc"):
    eps = tmp_path / "episodes"
    out = tmp_path / "out"
    eps.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    cfg = expand_includes((SRC / "cell_01_config.py").read_text(encoding="utf-8"), SHARED)
    cfg = cfg.replace('EPISODES_DIR = "/content/drive/MyDrive/duanju/episodes"', f'EPISODES_DIR = r"{eps}"')
    cfg = cfg.replace('BASE_OUT_DIR = "/content/drive/MyDrive/duanju/suba_hardsub"', f'BASE_OUT_DIR = r"{out}"')
    raw = yaml.safe_load((ROOT / "profiles.yaml").read_text(encoding="utf-8"))
    defs = raw.get("defaults") or {}
    profs = {}
    for k, v in (raw.get("profiles") or {}).items():
        m = dict(defs)
        m.update(v or {})
        profs[k] = m
    profs["pc"]["episodes_dir"] = str(eps)
    profs["pc"]["base_out_dir"] = str(out)
    profs["pc"]["local_dir"] = str(tmp_path / "local")
    cfg = cfg.replace('PROFILE = "colab"  # __PROFILE_NAME__', f'PROFILE = "{profile}"')
    cfg = cfg.replace("PROFILES = {}  # __PROFILES_JSON__", "PROFILES = " + repr(profs))
    ns = {"__name__": "__main__"}
    exec(compile(cfg, "cell_01_config.py", "exec"), ns)
    return ns


def _exec_cell(name, ns):
    code = expand_includes((SRC / name).read_text(encoding="utf-8"), SHARED)
    exec(compile(code, name, "exec"), ns)
    return ns


def test_load_crop_skips_upscale_when_gate_false(tmp_path):
    ns = _load_cfg_ns(tmp_path)
    ns["MAX_EPISODES"] = 0
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_04_ocr.py", ns)

    dark = np.zeros((360, 640, 3), dtype=np.uint8)
    arr, _w, _h, cw, ch, gate, _thumb = ns["load_crop"](dark)
    assert gate is False
    assert arr.shape[:2] == (ch, cw)

    bright = np.full((360, 640, 3), 250, dtype=np.uint8)
    arr_raw, _w2, _h2, cw2, ch2, gate2, _ = ns["load_crop"](bright, do_upscale=False)
    assert gate2 is True
    assert arr_raw.shape[:2] == (ch2, cw2)

    ns["OCR_RESIZE_FILTER"] = "lanczos"
    up_l = ns["upscale_crop"](arr_raw, cw2, ch2, 3)
    assert up_l.shape[:2] == (ch2 * 3, cw2 * 3)

    ns["OCR_RESIZE_FILTER"] = "bilinear"
    up_b = ns["upscale_crop"](arr_raw, cw2, ch2, 3)
    assert up_b.shape[:2] == (ch2 * 3, cw2 * 3)


def test_resolve_video_path_and_scratch_dir_prefer_local_dir(tmp_path):
    ns = _load_cfg_ns(tmp_path)
    ns["MAX_EPISODES"] = 0
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_03_extract.py", ns)
    _exec_cell("cell_04_ocr.py", ns)

    vid = tmp_path / "episodes" / "ep1.mp4"
    vid.write_bytes(b"remote")
    assert ns["resolve_video_path"](str(vid)) == str(vid)
    loc = Path(ns["copy_episode_to_local"](str(vid)))
    assert loc.exists()
    assert ns["resolve_video_path"](str(vid)) == str(loc)

    sdir = Path(ns["scratch_dir"]("audio"))
    assert sdir.exists()
    assert Path(ns["LOCAL_DIR"]) in sdir.parents


def test_rescan_misses_rawvideo_creates_no_png_in_work_dir(tmp_path):
    ns = _load_cfg_ns(tmp_path)
    ns["MAX_EPISODES"] = 0
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_04_ocr.py", ns)
    _exec_cell("cell_05_whisper.py", ns)

    vid = tmp_path / "episodes" / "ep1.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=24",
         "-t", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vid)],
        check=True,
    )
    ns["get_engine"] = lambda: object()
    ns["load_crop"] = lambda p: (None, 320, 240, 300, 100, True)
    calls = {"n": 0}

    def _batch(eng, frames):
        calls["n"] += 1
        return [("找到了", [0.3, 0.65, 0.7, 0.75])] if calls["n"] == 2 else [("", None)]

    ns["ocr_batch"] = _batch
    fused = [{"start": 0.4, "end": 1.0, "text_zh": "asr", "bbox": None, "source": "asr"}]
    out_segs, rstats, dropped = ns["rescan_misses"](str(vid), fused)
    assert rstats["recovered"] == 1 and not dropped
    assert out_segs[0]["source"] == "ocr-rescan" and out_segs[0]["text_zh"] == "找到了"
    assert not (Path(ns["WORK_DIR"]) / "rescan").exists()


def test_drama_name_auto_paths_in_apply_notebook_profile(tmp_path, monkeypatch):
    ns = _load_cfg_ns(tmp_path)
    monkeypatch.setattr(os, "makedirs", lambda *a, **kw: None)
    ns["DUANJU_ROOT"] = "/content/drive/MyDrive/duanju"
    ns["DRAMA_NAME"] = "demo-drama"

    ns["apply_notebook_profile"]("colab")
    assert ns["EPISODES_DIR"].replace("\\", "/").endswith("/duanju/input/demo-drama")
    assert ns["BASE_OUT_DIR"].replace("\\", "/").endswith("/duanju/output/demo-drama")

    ns["apply_notebook_profile"]("kaggle")
    assert ns["EPISODES_DIR"] == "/kaggle/input/demo-drama"
    assert ns["BASE_OUT_DIR"] == "/kaggle/working/suba_hardsub/demo-drama"

    ns["apply_notebook_profile"]("pc")
    assert ns["EPISODES_DIR"] == os.path.join("input", "demo-drama")
    assert ns["BASE_OUT_DIR"] == os.path.join("output", "demo-drama")


def test_drama_context_gemini_extract_cache_and_lock(tmp_path, monkeypatch):
    eps = tmp_path / "eps"
    out = tmp_path / "out"
    eps.mkdir()
    out.mkdir()
    img1 = eps / "info_1.png"
    Image.new("RGB", (120, 80), color=(255, 255, 255)).save(img1)

    payload_json = {
        "title_zh": "测试短剧",
        "title_id": "Drama Uji",
        "synopsis": "Kisah dua tokoh utama.",
        "names": {"林辰": "Lin Chen", "苏晚": "Su Wan"},
        "overrides": {"林尘": "Lin Chen"},
        "characters": [{"name": "Lin Chen", "zh": "林辰", "aliases": [], "gender": "male", "note": "CEO"}],
        "terms": {"集团": "Grup"},
        "role_words": ["总裁"],
        "translation_style": "Gunakan aku/kamu.",
    }
    calls = {"http": 0}

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": json.dumps(payload_json)}}]}).encode("utf-8")

    def _fake_urlopen(req, timeout=None):
        calls["http"] += 1
        return _FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    ctx1, h1 = load_or_build_drama_context(str(eps), str(out), gemini_key="gem-test")
    assert calls["http"] == 1
    assert ctx1["title_zh"] == "测试短剧" and ctx1["names"]["林辰"] == "Lin Chen"
    ctx_file = out / "drama_context.yaml"
    assert ctx_file.exists()

    # Cache hit: 0 HTTP calls
    ctx2, h2 = load_or_build_drama_context(str(eps), str(out), gemini_key="gem-test")
    assert calls["http"] == 1 and h2 == h1 and ctx2["names"] == ctx1["names"]

    # Locked=True + image baru: tetap 0 HTTP calls
    saved = yaml.safe_load(ctx_file.read_text(encoding="utf-8"))
    saved["locked"] = True
    saved["names"]["林辰"] = "Lin Chen Locked"
    ctx_file.write_text(yaml.safe_dump(saved, allow_unicode=True), encoding="utf-8")
    img2 = eps / "info_2.jpg"
    Image.new("RGB", (60, 40), color=(0, 0, 0)).save(img2)
    ctx3, _ = load_or_build_drama_context(str(eps), str(out), gemini_key="gem-test")
    assert calls["http"] == 1 and ctx3["names"]["林辰"] == "Lin Chen Locked"

    # Fallback OCR + text LLM saat tanpa Gemini key
    out_fb = tmp_path / "out_fb"
    out_fb.mkdir()
    ctx_fb, _ = load_or_build_drama_context(
        str(eps), str(out_fb), gemini_key="",
        ocr_fn=lambda p: "剧名：测试短剧",
        text_llm_fn=lambda prompt: json.dumps({"title_zh": "测试短剧", "names": {"苏晚": "Su Wan"}}),
    )
    assert ctx_fb["names"]["苏晚"] == "Su Wan"


def test_whisper_initial_prompt_and_translate_system_prompt():
    ctx = {
        "title_zh": "测试剧",
        "title_id": "Drama Uji",
        "synopsis": "Sinopsis singkat.",
        "names": {f"人物{i}": f"Tokoh{i}" for i in range(60)},
        "characters": [{"name": "A", "zh": "甲", "aliases": ["乙"], "gender": "female", "note": "utama"}],
        "terms": {"保姆": "pengasuh"},
        "translation_style": "Natural.",
    }
    wp = build_whisper_initial_prompt(ctx)
    assert wp.startswith("以下是简体中文对话，人物：")
    assert len(wp) <= 220

    sp = build_translate_system_prompt(ctx)
    for kw in ("Judul drama:", "Sinopsis:", "Tokoh:", "Gunakan penulisan nama ini:",
               "Istilah khusus:", "Gaya terjemahan:"):
        assert kw in sp


def test_zh_match_score_trad_to_simp_and_substring():
    assert zh_match_score("别开玩笑了", "别开玩笑了 跟你房间可是因为这母蚊子都飞不进去") == 1.0
    assert zh_match_score("您这手能拿开了吗", "好 您這手能拿開的嗎") >= 0.5
    assert zh_match_score("你好", "今天天气很好") < 0.5


def test_translate_bisection_and_single_key_warning(tmp_path, monkeypatch):
    ns = _load_cfg_ns(tmp_path)
    ns["MAX_EPISODES"] = 0
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_06_translate.py", ns)

    monkeypatch.setenv("CF_API_TOKEN", "cf-tok")
    monkeypatch.setenv("CF_ACCOUNT_ID", "cf-acc")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("TIPROUTER_API_KEY", raising=False)
    ns["CF_API_URL"] = "https://api.cloudflare.com/client/v4/accounts/cf-acc/ai/v1/chat/completions"
    ns["TRANSLATE_BISECT_MIN"] = 10

    seen_sizes = []

    def _fake_llama(lines):
        seen_sizes.append(len(lines))
        if len(lines) > 20:
            return ["salah"]  # mismatch -> trigger bisect
        return [f"Terjemahan {i}" for i in range(len(lines))]

    ns["llama_translate"] = _fake_llama
    ns["gemini_translate"] = lambda *a: (_ for _ in ()).throw(AssertionError("Gemini jangan dipanggil"))
    ns["tiprouter_translate"] = lambda *a: (_ for _ in ()).throw(AssertionError("Step jangan dipanggil"))
    logs = []
    ns["dlog"] = logs.append

    segs = [{"start": float(i), "end": float(i) + 0.5, "text_zh": f"你好{i}"} for i in range(40)]
    out_segs, failed = ns["translate_segments"](segs)
    assert not failed and all(s["text_id"].startswith("Terjemahan ") for s in out_segs)
    assert seen_sizes == [40, 20, 20]

    # Single warning across multiple episodes
    assert sum("Gemini (3 varian) dilewati" in ln for ln in logs) == 1
    assert sum("Step dilewati" in ln for ln in logs) == 1
    logs.clear()
    ns["_cache"].clear()
    ns["translate_segments"]([{"start": 0.1, "end": 0.9, "text_zh": "新句"}])
    assert sum("Gemini (3 varian) dilewati" in ln for ln in logs) == 0
    assert sum("Step dilewati" in ln for ln in logs) == 0


def test_write_srt_contiguous_numbering(tmp_path):
    out_srt = tmp_path / "out.srt"
    segs = [
        {"start": 0.0, "end": 1.0, "text_zh": "Satu"},
        {"start": 1.2, "end": 2.0, "text_zh": ""},
        {"start": 2.2, "end": 3.0, "text_zh": "Dua"},
    ]
    write_srt(segs, str(out_srt), "text_zh")
    txt = out_srt.read_text(encoding="utf-8")
    assert "1\n00:00:00,000 --> 00:00:01,000\nSatu\n\n2\n00:00:02,200 --> 00:00:03,000\nDua\n\n" == txt


def test_apply_notebook_profile_applies_parallel_and_render_settings(tmp_path, monkeypatch):
    ns = _load_cfg_ns(tmp_path)
    monkeypatch.setattr(os, "makedirs", lambda *a, **kw: None)
    ns["PROFILES"]["pc"]["parallel_ocr_whisper"] = False
    ns["PROFILES"]["pc"]["ocr_resize_filter"] = "bilinear"
    ns["PROFILES"]["pc"]["video_codec"] = "h264"
    ns["PROFILES"]["pc"]["nvenc_cq"] = 23
    ns["apply_notebook_profile"]("pc")
    assert ns["PARALLEL_OCR_WHISPER"] is False
    assert ns["OCR_RESIZE_FILTER"] == "bilinear"
    assert ns["VIDEO_CODEC"] == "h264"
    assert ns["NVENC_CQ"] == 23


def test_render_hardening_escapes_and_empty_blur_win(tmp_path):
    ns = _load_cfg_ns(tmp_path)
    ns["MAX_EPISODES"] = 0
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_07_render.py", ns)

    escaped = ns["_sub_path"](r"C:\a[b]\c,d;e'f.ass")
    assert "\\[" in escaped and "\\]" in escaped and "\\," in escaped and "\\;" in escaped

    ass_out = tmp_path / "test.ass"
    ns["write_ass"]([{"start": 0.1, "end": 1.0, "text_id": "{tag} halo"}], str(ass_out), 640, 360, 24, 20)
    ass_txt = ass_out.read_text(encoding="utf-8")
    assert "｛tag｝ halo" in ass_txt and "{tag}" not in ass_txt

    ns["ALWAYS_BLUR"] = False
    assert ns["build_blur"]([{"start": 0.1, "end": 1.0, "text_zh": "你好"}], (0.1, 0.6, 0.9, 0.8), 640, 360, "static") == (None, None)


def test_kaggle_install_reinstalls_ort_gpu_and_asserts_cuda():
    src = (SRC / "cell_00b_install_kaggle.py").read_text(encoding="utf-8")
    assert "--force-reinstall" in src and "--no-deps" in src
    assert "CUDAExecutionProvider" in src


def test_job_state_try_start_and_gradio_local_profiles(tmp_path):
    js = JobState()
    assert js.try_start(stage="run1") is True
    assert js.try_start(stage="run2") is False
    assert js.snapshot()["stage"] == "run1"
    js.update(running=False)
    assert js.try_start(stage="run3") is True

    spec = importlib.util.spec_from_file_location("gradio_app", str(ROOT / "gradio_app.py"))
    gapp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gapp)
    choices = gapp._profile_choices()
    assert "colab" not in choices and "kaggle" not in choices and "pc" in choices

    # cell_10_gradio skips ocr_episode when PARALLEL_OCR_WHISPER=True
    eps = tmp_path / "eps"
    out = tmp_path / "out"
    eps.mkdir()
    out.mkdir()
    (eps / "ep1.mp4").write_bytes(b"0")
    calls = []
    gg = {
        "__name__": "__main__",
        "GRADIO_AUTOLAUNCH": False,
        "PARALLEL_OCR_WHISPER": True,
        "EPISODES_DIR": str(eps),
        "PER_EP_DIR": str(out / "per_episode"),
        "HARDSUB_EP_DIR": str(out / "episodes_hardsub_id"),
        "BASE_OUT_DIR": str(out),
        "PROFILE": "colab",
        "PROFILES": {"colab": {"note": "tes"}},
        "BLUR_MODE": "none",
        "apply_notebook_profile": lambda name: calls.append(("profile", name)),
    }
    for fn in ("extract_episode", "ocr_episode", "whisper_episode", "translate_episode", "render_episode"):
        gg[fn] = (lambda f: lambda vid_path, i=None, total=None: calls.append((f, os.path.basename(vid_path))))(fn)
    _exec_cell("cell_10_gradio.py", gg)
    gg["_run_job"]("colab", "none", ["ep1.mp4"], None)
    assert [c[0] for c in calls[1:]] == ["extract_episode", "whisper_episode", "translate_episode", "render_episode"]


def test_no_duplicate_helpers_in_notebook_cells():
    for cell_path in SRC.glob("cell_*.py"):
        txt = cell_path.read_text(encoding="utf-8")
        assert "def probe(" not in txt, cell_path
        assert "def density_report(" not in txt, cell_path
        assert "def _whisper_fingerprint(" not in txt, cell_path


def test_local_pipeline_parity():
    fp = lp.fingerprint()
    assert "dedupe" in fp and fp["dedupe"] == float(lp.FRAME_DEDUPE_THRESHOLD)
    assert lp.PASSTHROUGH_MIN_LEN == 5
    segs, failed = lp.translate_segments([
        {"start": 0.1, "end": 0.8, "text_zh": "C", "text_id": ""},
        {"start": 1.0, "end": 1.8, "text_zh": "Hello world", "text_id": ""},
    ])
    assert not failed
    assert segs[0].get("drop") is True and segs[0]["text_id"] == ""
    assert segs[1]["text_id"] == "Hello world"

