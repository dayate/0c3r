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

from build_colab_nb import expand_includes
from shared.drama_context import (
    _normalize_context_dict,
    build_translate_system_prompt,
    build_whisper_initial_prompt,
    find_context_images,
    is_whisper_prompt_leak,
    load_or_build_drama_context,
)
from shared.job_state import JobState
from shared.multisub import (
    build_ass_content,
    can_drop_source_zh,
    classify_episode_tracks,
    clean_dialog_ocr_text,
    cluster_frame_detections,
    is_drop_translation,
    is_latin_ocr_noise,
    is_llm_meta_comment,
    is_unverified_single_char_noise,
    merge_consecutive_duplicate_id,
    track_chunk_clusters,
)
from shared.srt_utils import list_episode_videos, resolve_existing_path, write_srt
from shared.validate import normalize_segments, validate_segments
from shared.zh_norm import zh_match_score
import local_pipeline as lp


def _load_cfg_ns(tmp_path, profile="pc"):
    eps = tmp_path / "episodes"
    out = tmp_path / "out"
    eps.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    cfg = expand_includes((SRC / "cell_01_config.py").read_text(encoding="utf-8"), SHARED)
    cfg = cfg.replace('EPISODES_DIR = "/content/drive/MyDrive/duanju/input"', f'EPISODES_DIR = r"{eps}"')
    cfg = cfg.replace('BASE_OUT_DIR = "/content/drive/MyDrive/duanju/output"', f'BASE_OUT_DIR = r"{out}"')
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
    assert ns["TEXT_GATE"] is False
    arr_ng, _w0, _h0, cw0, ch0, gate_ng, _ = ns["load_crop"](dark)
    assert gate_ng is True
    assert arr_ng.shape[:2] == (ch0, cw0)

    ns["TEXT_GATE"] = True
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

    ctx2, h2 = load_or_build_drama_context(str(eps), str(out), gemini_key="gem-test")
    assert calls["http"] == 1 and h2 == h1 and ctx2["names"] == ctx1["names"]

    saved = yaml.safe_load(ctx_file.read_text(encoding="utf-8"))
    saved["locked"] = True
    saved["names"]["林辰"] = "Lin Chen Locked"
    ctx_file.write_text(yaml.safe_dump(saved, allow_unicode=True), encoding="utf-8")
    img2 = eps / "info_2.jpg"
    Image.new("RGB", (60, 40), color=(0, 0, 0)).save(img2)
    ctx3, _ = load_or_build_drama_context(str(eps), str(out), gemini_key="gem-test")
    assert calls["http"] == 1 and ctx3["names"]["林辰"] == "Lin Chen Locked"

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
        "names": {"某家庭医生": "Dokter", **{f"人物{i}": f"Tokoh{i}" for i in range(60)}},
        "characters": [{"name": "A", "zh": "甲乙", "aliases": ["乙丙"], "gender": "female", "note": "utama"}],
        "terms": {"保姆": "pengasuh"},
        "translation_style": "Natural.",
    }
    wp = build_whisper_initial_prompt(ctx)
    assert "简体中文" not in wp and "以下是" not in wp
    assert "某家庭医生" not in wp
    assert wp.endswith("。")
    assert len(wp) <= 60
    assert wp.count("，") <= 5
    assert build_whisper_initial_prompt({}) == ""

    sp = build_translate_system_prompt(ctx)
    for kw in ("Judul drama:", "Sinopsis:", "Tokoh:", "Gunakan penulisan nama ini:",
               "Istilah khusus:", "Gaya terjemahan:", "[DROP]"):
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

    ns["TRANSLATE_PROVIDER"] = "auto"
    ns["TIPROUTER_ENABLED"] = True
    monkeypatch.setenv("CF_API_TOKEN", "cf-tok")
    monkeypatch.setenv("CF_ACCOUNT_ID", "cf-acc")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("TIPROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("TIPROUTER_API_KEY", raising=False)
    ns["CF_API_URL"] = "https://api.cloudflare.com/client/v4/accounts/cf-acc/ai/v1/chat/completions"
    ns["TRANSLATE_BISECT_MIN"] = 10
    ns["LLAMA_CHUNK"] = 40

    seen_sizes = []

    def _fake_llama(lines):
        seen_sizes.append(len(lines))
        if len(lines) > 20:
            return ["salah"]
        return [f"Terjemahan {i}" for i in range(len(lines))]

    ns["cf_translate"] = lambda lines, m=None: _fake_llama(lines)
    ns["gemini_translate"] = lambda *a: (_ for _ in ()).throw(AssertionError("Gemini jangan dipanggil"))
    ns["tiprouter_translate"] = lambda *a: (_ for _ in ()).throw(AssertionError("Step jangan dipanggil"))
    logs = []
    ns["dlog"] = logs.append

    segs = [{"start": float(i), "end": float(i) + 0.5, "text_zh": f"你好{i}"} for i in range(40)]
    out_segs, failed = ns["translate_segments"](segs)
    assert not failed and all(s["text_id"].startswith("Terjemahan ") for s in out_segs)
    assert seen_sizes == [40, 20, 20]

    assert sum(f"Gemini ({len(ns['GEMINI_MODELS'])} varian) dilewati" in ln for ln in logs) == 1
    assert sum("Step dilewati" in ln for ln in logs) == 1
    logs.clear()
    ns["_cache"].clear()
    ns["translate_segments"]([{"start": 0.1, "end": 0.9, "text_zh": "新句"}])
    assert sum(f"Gemini ({len(ns['GEMINI_MODELS'])} varian) dilewati" in ln for ln in logs) == 0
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
        "apply_notebook_profile": lambda name, **_kw: calls.append(("profile", name)),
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


def test_list_episode_videos_and_images_with_brackets_and_subfolder(tmp_path):
    bracket_dir = tmp_path / "[全87集] 测试短剧 [2026]"
    bracket_dir.mkdir()
    (bracket_dir / "ep2.mp4").write_bytes(b"2")
    (bracket_dir / "ep10.mp4").write_bytes(b"10")
    (bracket_dir / "info.jpg").write_bytes(b"img")

    vids = list_episode_videos(str(bracket_dir), max_episodes=10)
    assert [Path(v).name for v in vids] == ["ep2.mp4", "ep10.mp4"]
    imgs = find_context_images(str(bracket_dir))
    assert [Path(i).name for i in imgs] == ["info.jpg"]

    nested_root = tmp_path / "drama_root"
    sub = nested_root / "episodes"
    sub.mkdir(parents=True)
    (sub / "ep01.mp4").write_bytes(b"1")
    assert [Path(v).name for v in list_episode_videos(str(nested_root))] == ["ep01.mp4"]


def test_config_preserves_manual_episodes_dir_and_overrides(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "makedirs", lambda *a, **kw: None)
    custom_eps = tmp_path / "custom_[drama]"
    custom_out = tmp_path / "custom_out"
    custom_eps.mkdir()
    (custom_eps / "ep01.mp4").write_bytes(b"v")

    cfg = expand_includes((SRC / "cell_01_config.py").read_text(encoding="utf-8"), SHARED)
    cfg = cfg.replace('EPISODES_DIR = "/content/drive/MyDrive/duanju/input"', f'EPISODES_DIR = r"{custom_eps}"')
    cfg = cfg.replace('BASE_OUT_DIR = "/content/drive/MyDrive/duanju/output"', f'BASE_OUT_DIR = r"{custom_out}"')
    cfg = cfg.replace('BLUR_MODE = "none"', 'BLUR_MODE = "static"')
    cfg = cfg.replace('OCR_RESIZE_FILTER = "lanczos"', 'OCR_RESIZE_FILTER = "bilinear"')
    raw = yaml.safe_load((ROOT / "profiles.yaml").read_text(encoding="utf-8"))
    defs = raw.get("defaults") or {}
    profs = {k: {**defs, **(v or {})} for k, v in (raw.get("profiles") or {}).items()}
    cfg = cfg.replace("PROFILES = {}  # __PROFILES_JSON__", "PROFILES = " + repr(profs))

    ns = {"__name__": "__main__"}
    exec(compile(cfg, "cell_01_config.py", "exec"), ns)
    assert ns["EPISODES_DIR"] == str(custom_eps)
    assert ns["BASE_OUT_DIR"] == str(custom_out)
    assert ns["BLUR_MODE"] == "static"
    assert ns["OCR_RESIZE_FILTER"] == "bilinear"


def test_extract_zero_video_diagnostic(tmp_path, capsys):
    ns = _load_cfg_ns(tmp_path)
    missing_dir = tmp_path / "tidak_ada"
    ns["EPISODES_DIR"] = str(missing_dir)
    ns["MAX_EPISODES"] = 10
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_03_extract.py", ns)
    out_txt = capsys.readouterr().out
    assert "PERINGATAN: 0 video" in out_txt
    assert str(missing_dir) in out_txt


def test_whisper_prompt_leak_and_context_sanitization():
    raw_ctx = {
        "title_zh": "白月光",
        "title_id": "Tuan傅, Cinta Pertama Kembali",
        "names": {
            "傅淮舟": "Fu Huaizhou",
            "明婳": "Ming Hua",
            "林屹": "Lin Yi",
            "某家庭医生": "Dokter Keluarga",
        },
        "characters": [
            {"name": "Fu Huaizhou", "zh": "傅淮舟", "aliases": [], "gender": "male", "note": "Presdir"},
            {"name": "Dokter Keluarga", "zh": "某家庭医生", "aliases": [], "gender": "male", "note": "dokter"},
        ],
    }
    norm = _normalize_context_dict(raw_ctx)
    assert "某家庭医生" not in norm["names"]
    assert all(c["zh"] != "某家庭医生" for c in norm["characters"])
    assert "傅" not in norm["title_id"] and "Tuan Fu," in norm["title_id"]

    assert is_whisper_prompt_leak("这简体中文是怎么回事", norm) is True
    assert is_whisper_prompt_leak("傅淮舟、明婳、林屹。", norm) is True
    assert is_whisper_prompt_leak("傅淮舟，明婳刚才去哪了？", norm) is False


def test_multisub_clustering_tracking_and_classification():
    roi = (0.05, 0.55, 0.95, 0.93)
    cw, ch, up = 900, 720, 1
    def _q(x0, y0, x1, y1):
        px0 = (x0 - roi[0]) / (roi[2] - roi[0]) * cw
        px1 = (x1 - roi[0]) / (roi[2] - roi[0]) * cw
        py0 = (y0 - roi[1]) / (roi[3] - roi[1]) * ch
        py1 = (y1 - roi[1]) / (roi[3] - roi[1]) * ch
        return [[px0, py0], [px1, py0], [px1, py1], [px0, py1]]

    cl0 = cluster_frame_detections(
        ["(财经新闻播报)", "1876 ICE"],
        [0.95, 0.90],
        [_q(0.15, 0.81, 0.70, 0.845), _q(0.60, 0.57, 0.80, 0.60)],
        up, cw, ch, roi, min_conf=0.55, namecard_mode="overlay",
    )
    cl1 = cluster_frame_detections(
        ["我的妻子", "(财经新闻播报)", "林屹"],
        [0.98, 0.95, 0.92],
        [_q(0.30, 0.66, 0.65, 0.715), _q(0.15, 0.81, 0.70, 0.845), _q(0.10, 0.58, 0.14, 0.78)],
        up, cw, ch, roi, min_conf=0.55, namecard_mode="overlay", role_words=("企业家",),
    )
    cl2 = cluster_frame_detections(
        ["是我得到的", "(著名企业家林屹)"],
        [0.97, 0.94],
        [_q(0.25, 0.66, 0.72, 0.715), _q(0.15, 0.81, 0.70, 0.845)],
        up, cw, ch, roi, min_conf=0.55, namecard_mode="overlay",
    )
    tracked = track_chunk_clusters([cl0, cl1, cl1, cl2, cl2], 0.0, 5.0, 1.0, min_dur=0.35)
    classified, info = classify_episode_tracks(
        tracked, multi_subtitle=True, namecard_mode="overlay", ctx_names={"林屹": "Lin Yi"},
    )
    tracks = {s["text_zh"]: s["track"] for s in classified}
    assert tracks["我的妻子"] == "dialog"
    assert tracks["是我得到的"] == "dialog"
    assert tracks["(财经新闻播报)"] == "secondary"
    assert tracks["(著名企业家林屹)"] == "secondary"
    assert tracks["林屹"] == "namecard"
    assert "1876 ICE" not in tracks and info["dropped_bg"] >= 1
    assert 0.60 <= info["dialog_band"][0] < 0.70 < info["dialog_band"][1]

    np_clusters = cluster_frame_detections(
        np.array(["你好", "世界"]),
        np.array([0.95, 0.90]),
        np.array([_q(0.20, 0.66, 0.50, 0.71), _q(0.55, 0.66, 0.80, 0.71)], dtype=np.float32),
        up, cw, ch, roi, min_conf=0.55, namecard_mode="overlay",
    )
    assert len(np_clusters) == 1 and np_clusters[0]["text"] == "你好 世界"


def test_per_track_validation_and_multi_style_ass():
    segs = [
        {"start": 1.0, "end": 3.0, "text_zh": "你好", "text_id": "Halo",
         "track": "dialog", "bbox": [0.2, 0.66, 0.8, 0.72]},
        {"start": 0.5, "end": 4.0, "text_zh": "(新闻)", "text_id": "(Berita)",
         "track": "secondary", "bbox": [0.1, 0.80, 0.7, 0.84]},
        {"start": 1.2, "end": 9.0, "text_zh": "林屹", "text_id": "Lin Yi — Pengusaha",
         "track": "namecard", "bbox": [0.1, 0.25, 0.16, 0.45]},
    ]
    norm, _ = normalize_segments(segs)
    assert len(norm) == 3
    assert validate_segments(norm) == []

    overlap_same = [
        {"start": 1.0, "end": 3.0, "text_zh": "一", "text_id": "Satu", "track": "dialog"},
        {"start": 2.0, "end": 4.0, "text_zh": "二", "text_id": "Dua", "track": "dialog"},
    ]
    trimmed, st = normalize_segments(overlap_same)
    assert st["trimmed"] == 1 and trimmed[0]["end"] == 1.96

    ass = build_ass_content(norm, 1080, 1920, "Noto Sans", 45, 115, blur_mode="none")
    assert "Style: Default,Noto Sans,45," in ass and ",30,30,115,1" in ass
    assert "Style: Secondary,Noto Sans,45," in ass
    assert "Style: NameCard,Noto Sans,45," in ass and ",1,2,1,8,30,30,115,1" in ass
    assert "Dialogue: 0," in ass and ",Default,," in ass and "\\an8\\pos(540," in ass
    assert "Dialogue: 1," in ass and ",Secondary,,0,0,0,,(Berita)" in ass
    assert "Dialogue: 2," in ass and ",NameCard,,0,0,0,,Lin Yi" in ass


def test_dedupe_consecutive_id_and_drop_translation(tmp_path, monkeypatch):
    assert is_drop_translation("[DROP]") is True
    assert is_drop_translation("[Teks tidak jelas/Rusak]") is True
    assert is_drop_translation("Selamat pagi") is False

    merged = merge_consecutive_duplicate_id([
        {"start": 1.0, "end": 1.8, "text_zh": "生日", "text_id": "Hari ini ulang tahunmu,", "track": "dialog"},
        {"start": 1.85, "end": 2.6, "text_zh": "生日 SINCE 1876", "text_id": "Hari ini ulang tahunmu.", "track": "dialog"},
        {"start": 1.85, "end": 2.6, "text_zh": "(生日)", "text_id": "Hari ini ulang tahunmu.", "track": "secondary"},
    ])
    assert len(merged) == 2
    assert merged[0]["end"] == 2.6 and merged[0]["track"] == "dialog"
    assert merged[1]["track"] == "secondary"

    ns = _load_cfg_ns(tmp_path)
    ns["MAX_EPISODES"] = 0
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_06_translate.py", ns)
    monkeypatch.setenv("CF_API_TOKEN", "cf-tok")
    monkeypatch.setenv("CF_ACCOUNT_ID", "cf-acc")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("TIPROUTER_API_KEY", raising=False)
    ns["CF_API_URL"] = "https://api.cloudflare.com/client/v4/accounts/cf-acc/ai/v1/chat/completions"
    ns["cf_translate"] = lambda lines, m=None: ["[DROP]" for _ in lines]
    segs, failed = ns["translate_segments"]([{"start": 0.0, "end": 1.0, "text_zh": "乱码 129 C"}])
    assert not failed
    assert segs[0].get("drop") is True and segs[0]["text_id"] == ""


def test_case_insensitive_duanju_input_folder(tmp_path, monkeypatch):
    ns = _load_cfg_ns(tmp_path)
    monkeypatch.setattr(os, "makedirs", lambda *a, **kw: None)
    root = tmp_path / "duanju"
    cap_in = root / "Input" / "White-Moonlight"
    cap_in.mkdir(parents=True)
    (cap_in / "ep01.mp4").write_bytes(b"v")
    (cap_in / "info.png").write_bytes(b"img")

    resolved = resolve_existing_path(str(root / "input" / "white-moonlight"))
    assert resolved == str(cap_in)
    assert [Path(v).name for v in list_episode_videos(str(root / "input" / "white-moonlight"))] == ["ep01.mp4"]
    assert [Path(i).name for i in find_context_images(str(root / "input" / "white-moonlight"))] == ["info.png"]

    ns["DUANJU_ROOT"] = str(root)
    ns["DRAMA_NAME"] = "White-Moonlight"
    ns["apply_notebook_profile"]("colab")
    assert ns["EPISODES_DIR"] == str(cap_in)

    custom_dir = tmp_path / "CustomFolder"
    custom_dir.mkdir()
    ns["EPISODES_DIR"] = str(custom_dir)
    ns["apply_notebook_profile"]("colab", preserve_overrides=True)
    assert ns["EPISODES_DIR"] == str(custom_dir)


def test_local_pipeline_drama_io_dirs(tmp_path):
    old_dirs = (lp.INPUT_DIR, lp.OUTPUT_DIR, lp.PER_EP_DIR, lp.HARDSUB_DIR,
                lp.MERGED_DIR, lp.WORK_DIR, lp.FRAME_DIR, lp.CHUNK_DIR, lp.CACHE_DIR, lp.TR_CACHE_PATH)
    try:
        cap_in = tmp_path / "Input" / "White-Moonlight"
        cap_in.mkdir(parents=True)
        out_d = tmp_path / "output" / "White-Moonlight"
        lp._set_io_dirs(str(tmp_path / "input" / "white-moonlight"), str(out_d), work_dir=str(out_d / "work"))
        assert lp.INPUT_DIR == str(cap_in)
        assert lp.OUTPUT_DIR == str(out_d)
        assert lp.PER_EP_DIR == str(out_d / "per_episode")
        assert lp.TR_CACHE_PATH == str(out_d / "translation_cache.json")
    finally:
        (lp.INPUT_DIR, lp.OUTPUT_DIR, lp.PER_EP_DIR, lp.HARDSUB_DIR,
         lp.MERGED_DIR, lp.WORK_DIR, lp.FRAME_DIR, lp.CHUNK_DIR, lp.CACHE_DIR, lp.TR_CACHE_PATH) = old_dirs


def test_secondary_drop_guard_latin_noise_and_llama_preamble(tmp_path, monkeypatch):
    assert can_drop_source_zh("(随着厄尔尼诺气候效应加深)", "secondary") is False
    assert can_drop_source_zh("(普通说明)", "dialog") is False
    assert can_drop_source_zh("今天天气不错吧", "dialog") is False
    assert can_drop_source_zh("林屹", "namecard") is False
    assert can_drop_source_zh("22 能C正", "dialog") is True
    assert can_drop_source_zh("金", "dialog") is True

    assert is_latin_ocr_noise("PA:GS0908") is True
    assert is_latin_ocr_noise("PAGS0908") is True
    assert is_latin_ocr_noise("I s p p ai") is True
    assert is_latin_ocr_noise("trUnz ot gyCOMAD SDstIOs") is True
    assert is_latin_ocr_noise("TUTTER O SÉCOMMENDATION DANCE") is True
    assert is_latin_ocr_noise("ALSURR 120.") is False
    assert is_latin_ocr_noise("Hello world") is False

    ns = _load_cfg_ns(tmp_path)
    ns["MAX_EPISODES"] = 0
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_06_translate.py", ns)
    monkeypatch.setenv("CF_API_TOKEN", "cf-tok")
    monkeypatch.setenv("CF_ACCOUNT_ID", "cf-acc")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("TIPROUTER_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "gem-tok")
    ns["CF_API_URL"] = "https://api.cloudflare.com/client/v4/accounts/cf-acc/ai/v1/chat/completions"

    class _PreResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({
                "choices": [{"message": {"content": "Berikut terjemahannya:\n1. Halo\n2. Dunia"}}]
            }).encode("utf-8")

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _PreResp())
    out_api = ns["_translate_via_api"]("https://example.com", "k", "m", ["一", "二"], 10)
    assert out_api == ["Halo", "Dunia"]

    ns["cf_translate"] = lambda lines, m=None: ["[DROP]" for _ in lines]
    ns["gemini_translate"] = lambda lines, m: [
        "(Efek El Nino makin parah)" if m == "gemini-flash-lite-latest" else None for _ in lines
    ]
    segs = [
        {"start": 0.0, "end": 1.0, "text_zh": "(随着厄尔尼诺气候效应加深)", "track": "secondary"},
        {"start": 1.0, "end": 2.0, "text_zh": "PA:GS0908", "track": "dialog"},
    ]
    tr_segs, failed = ns["translate_segments"](segs)
    assert not failed
    assert tr_segs[0]["text_id"] == "(Efek El Nino makin parah)"
    assert tr_segs[0].get("drop") is not True
    assert tr_segs[1].get("drop") is True


def test_below_zh_layout_and_fixed_mode():
    segs = [
        {"start": 1.0, "end": 2.0, "text_zh": "我的妻子", "text_id": "Istriku",
         "track": "dialog", "bbox": [0.3, 0.66, 0.7, 0.71]},
        {"start": 2.1, "end": 2.9, "text_zh": "你的白月光", "text_id": "Cinta pertama",
         "track": "dialog", "bbox": [0.3, 0.66, 0.7, 0.71]},
        {"start": 3.0, "end": 4.0, "text_zh": "非常底下", "text_id": "Terlalu bawah",
         "track": "dialog", "bbox": [0.3, 0.88, 0.7, 0.93]},
        {"start": 1.0, "end": 2.0, "text_zh": "(新闻)", "text_id": "(Berita)",
         "track": "secondary", "bbox": [0.2, 0.81, 0.8, 0.85]},
        {"start": 5.0, "end": 6.0, "text_zh": "林屹", "text_id": "Lin Yi",
         "track": "namecard", "bbox": [0.1, 0.25, 0.2, 0.40]},
    ]
    ass_below = build_ass_content(segs, 1080, 1920, "Noto Sans", 45, 115,
                                  blur_mode="none", sub_pos_mode="below_zh")
    d_lines = [ln for ln in ass_below.splitlines() if ",Default,," in ln]
    s_lines = [ln for ln in ass_below.splitlines() if ",Secondary,," in ln]
    n_lines = [ln for ln in ass_below.splitlines() if ",NameCard,," in ln]
    assert len(d_lines) == 3
    assert "\\an8\\pos(540," in d_lines[0]
    assert "\\an8\\pos(540," in d_lines[1]
    assert "\\an2\\pos(540," in d_lines[2]
    assert s_lines[0].endswith(",0,0,0,,(Berita)")
    assert n_lines[0].endswith(",0,0,0,,Lin Yi")

    ass_fixed = build_ass_content(segs, 1080, 1920, "Noto Sans", 45, 115,
                                  blur_mode="none", sub_pos_mode="fixed")
    df_lines = [ln for ln in ass_fixed.splitlines() if ",Default,," in ln]
    assert len(df_lines) == 3 and "\\pos(" not in df_lines[0]


def test_dialog_only_strict_band_cleaning_and_noise_filters():
    segs = [
        {"start": 0.0, "end": 2.0, "text_zh": "Y 干嘛", "bbox": [0.3, 0.66, 0.7, 0.71]},
        {"start": 2.2, "end": 4.0, "text_zh": "GG 你喝酒了", "bbox": [0.3, 0.66, 0.7, 0.71]},
        {"start": 4.2, "end": 6.0, "text_zh": "见过他了 ZEGNA", "bbox": [0.3, 0.66, 0.7, 0.71]},
        {"start": 6.2, "end": 8.0, "text_zh": "(著名企业家林屹)", "bbox": [0.2, 0.81, 0.8, 0.85]},
        {"start": 8.2, "end": 9.5, "text_zh": "傅淮舟", "bbox": [0.1, 0.25, 0.2, 0.45], "kind": "namecard"},
    ]
    kept, info = classify_episode_tracks(segs, multi_subtitle=False, namecard_mode="drop")
    texts = [s["text_zh"] for s in kept]
    assert texts == ["干嘛", "你喝酒了", "见过他了"]
    assert all(s["track"] == "dialog" for s in kept)
    assert info["dropped_bg"] == 2

    assert clean_dialog_ocr_text("您放心 8") == "您放心"
    assert clean_dialog_ocr_text("他就答应了 AUTTER OF RECOMMENDATION DANCE") == "他就答应了"
    assert clean_dialog_ocr_text("W集团正式完成入驻") == "W集团正式完成入驻"
    assert clean_dialog_ocr_text("5% 涨幅") == "5% 涨幅"
    assert clean_dialog_ocr_text("7:00 11月3日星期一") == "7:00 11月3日星期一"
    assert clean_dialog_ocr_text("见 CEO 去了") == "见 CEO 去了"

    assert is_latin_ocr_noise("S0908") is True
    assert is_latin_ocr_noise("TEXASABN") is True
    assert is_latin_ocr_noise("ALSURR 120.") is False
    assert is_latin_ocr_noise("Hello world") is False


def test_strict_llm_batch_parser_and_meta_comment_rejection(tmp_path, monkeypatch):
    ns = _load_cfg_ns(tmp_path)
    ns["MAX_EPISODES"] = 0
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_06_translate.py", ns)
    monkeypatch.setenv("CF_API_TOKEN", "cf-tok")
    monkeypatch.setenv("CF_ACCOUNT_ID", "cf-acc")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("TIPROUTER_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "gem-tok")
    ns["CF_API_URL"] = "https://api.cloudflare.com/client/v4/accounts/cf-acc/ai/v1/chat/completions"

    mock_payloads = [
        "Berikut adalah terjemahan dari baris-baris tersebut:\n1. Aku ingin kamu mati\n2. Gila",
        "1. Satu\n3. Tiga\n4. Empat",
        "1. Satu\n1. Duplikat",
        "Berikut terjemahannya:\n1. Satu\n2. Dua\n3. Tiga",
    ]

    class _SeqResp:
        def __init__(self, body):
            self._body = body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": self._body}}]}).encode("utf-8")

    it = iter(mock_payloads)
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _SeqResp(next(it)))

    assert ns["_translate_via_api"]("https://example.com", "k", "m", ["一", "二", "三"], 10) is None
    assert ns["_translate_via_api"]("https://example.com", "k", "m", ["一", "二", "三"], 10) is None
    assert ns["_translate_via_api"]("https://example.com", "k", "m", ["一", "二"], 10) is None
    assert ns["_translate_via_api"]("https://example.com", "k", "m", ["一", "二", "三"], 10) == ["Satu", "Dua", "Tiga"]

    assert is_llm_meta_comment("Berikut adalah terjemahan dari baris-baris tersebut:") is True
    assert is_llm_meta_comment('(Tidak ada terjemahan yang tepat, mungkin "tidak berkelas")') is True
    assert is_drop_translation("(Tidak ada terjemahan yang tepat)") is False
    assert is_drop_translation("(Tidak dapat diterjemahkan karena kalimat rusak)") is True

    ns["_cache"].clear()
    ns["_cache_prov"].clear()
    ns["gemini_translate"] = lambda lines, m: (
        [
            '(Tidak ada terjemahan yang tepat, mungkin "tidak berkelas")' if ln == "没品"
            else ("(Tidak dapat diterjemahkan karena kalimat rusak)" if ln == "22 C" else "Halo")
            for ln in lines
        ] if m == ns["GEMINI_MODELS"][0] else [
            "Tidak berkelas" if (m == "gemini-flash-lite-latest" and ln == "没品") else None
            for ln in lines
        ]
    )
    tr_segs, failed = ns["translate_segments"]([
        {"start": 0.0, "end": 1.0, "text_zh": "你好", "track": "dialog"},
        {"start": 1.0, "end": 2.0, "text_zh": "没品", "track": "dialog"},
        {"start": 2.0, "end": 3.0, "text_zh": "22 C", "track": "dialog"},
    ])
    assert not failed
    assert tr_segs[0]["text_id"] == "Halo"
    assert tr_segs[1]["text_id"] == "Tidak berkelas"
    assert tr_segs[2].get("drop") is True


def test_local_load_env_reads_dotenv(tmp_path, monkeypatch):
    old_base = lp.BASE_DIR
    monkeypatch.delenv("TEST_SUBA_KEY_XYZ", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "already-set")
    env_file = tmp_path / ".env"
    env_file.write_text('GEMINI_API_KEY="from-dotenv"\nTIPROUTER_API_KEY=\'tip-from-env\'\n', encoding="utf-8")
    monkeypatch.delenv("TIPROUTER_API_KEY", raising=False)
    try:
        lp.BASE_DIR = str(tmp_path)
        lp._load_local_env()
        assert os.environ.get("GEMINI_API_KEY") == "already-set"
        assert os.environ.get("TIPROUTER_API_KEY") == "tip-from-env"
    finally:
        lp.BASE_DIR = old_base


def test_geometry_guard_single_char_rescan_box_idiom_and_debug_log_switch(tmp_path):
    segs = [
        {"start": 0.0, "end": 1.5, "text_zh": "我的妻子", "bbox": [0.35, 0.66, 0.65, 0.71]},
        {"start": 1.6, "end": 3.0, "text_zh": "只是个替身", "bbox": [0.32, 0.66, 0.68, 0.71]},
        {"start": 3.2, "end": 4.2, "text_zh": "拒绝 按受", "bbox": [0.35, 0.71, 0.65, 0.727]},
        {"start": 4.4, "end": 5.4, "text_zh": "哈业贬景", "bbox": [0.07, 0.66, 0.28, 0.692]},
    ]
    kept, info = classify_episode_tracks(segs, multi_subtitle=False, namecard_mode="drop")
    assert [s["text_zh"] for s in kept] == ["我的妻子", "只是个替身"]
    assert info["dropped_bg"] == 2

    assert is_unverified_single_char_noise("人") is True
    assert is_unverified_single_char_noise("金") is True
    assert is_unverified_single_char_noise("妈") is False
    assert is_unverified_single_char_noise("好") is False

    ns = _load_cfg_ns(tmp_path)
    ns["MAX_EPISODES"] = 0
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_04_ocr.py", ns)
    _exec_cell("cell_05_whisper.py", ns)
    fused, _ = ns["fuse_segments"](
        [{"start": 1.0, "end": 2.0, "text_zh": "人", "bbox": [0.45, 0.66, 0.55, 0.71], "track": "dialog"}],
        [],
    )
    assert fused == []

    vid = tmp_path / "episodes" / "ep_rs.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=24",
         "-t", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vid)],
        check=True,
    )
    ns["get_engine"] = lambda: object()
    ns["load_crop"] = lambda p: (None, 320, 240, 300, 100, True)
    ns["ocr_batch"] = lambda eng, frames: [("巨大误检", [0.05, 0.55, 0.95, 0.84])]
    out_rs, rstats, dropped_rs = ns["rescan_misses"](
        str(vid),
        [{"start": 0.4, "end": 1.0, "text_zh": "asr", "bbox": None, "source": "asr", "track": "dialog"}],
    )
    assert out_rs == [] and rstats["recovered"] == 0 and len(dropped_rs) == 1

    sp = build_translate_system_prompt({"title_zh": "白月光"})
    assert "diselingkuhi" in sp and "idiom" in sp.lower()

    d1 = tmp_path / "drama1"
    d2 = tmp_path / "drama2"
    d1.mkdir()
    d2.mkdir()
    orig_out, orig_err = sys.stdout, sys.stderr
    try:
        ns_log = {"__name__": "__main__", "BASE_OUT_DIR": str(d1)}
        _exec_cell("cell_01c_debug_log.py", ns_log)
        assert (d1 / "log-colab.txt").exists()
        ns_log["BASE_OUT_DIR"] = str(d2)
        ns_log["_install_debug_log"]()
        assert (d2 / "log-colab.txt").exists()
        ns_log["stop_debug_log"]()
    finally:
        sys.stdout, sys.stderr = orig_out, orig_err


def test_consensus_drop_on_long_cjk_ocr_gibberish(tmp_path, monkeypatch):
    ns = _load_cfg_ns(tmp_path)
    ns["MAX_EPISODES"] = 0
    ns["TRANSLATE_MODE"] = "line_cache"
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_06_translate.py", ns)
    monkeypatch.setenv("CF_API_TOKEN", "cf-tok")
    monkeypatch.setenv("CF_ACCOUNT_ID", "cf-acc")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("TIPROUTER_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "gem-tok")
    monkeypatch.setenv("TIPROUTER_API_KEY", "tip-tok")
    ns["CF_API_URL"] = "https://api.cloudflare.com/client/v4/accounts/cf-acc/ai/v1/chat/completions"

    g1 = "程丘，标道口屋理好页， #行生夫文，它之體直唇越入化安比，滚蓬僵僵的原方 129"
    g2 = "道热入贸复送，道图图的报"
    g3 = "大角在0天人四婴码国带史通巨盈组可宁开橱氏"
    g4 = "扮大您在限系人包安动国带买通盈组可了开厨义"

    ns["TRANSLATE_PROVIDER"] = "auto"
    ns["_cache"].clear()
    ns["_cache_prov"].clear()
    calls = {"gem": [], "step": 0}
    ns["cf_translate"] = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("cf should not be called after consensus drop"))

    def _gem(lines, model):
        calls["gem"].append(model)
        if model == ns["GEMINI_MODELS"][0]:
            return ["Halo" if x == "你好" else "[DROP]" for x in lines]
        if model == "gemini-flash-lite-latest":
            return ["[DROP]" for _ in lines]
        raise AssertionError(f"model {model} should not be called after consensus drop")

    ns["gemini_translate"] = _gem
    ns["tiprouter_translate"] = lambda *a: (_ for _ in ()).throw(AssertionError("step should not be called"))

    segs = [
        {"start": 0.0, "end": 1.0, "text_zh": "你好", "track": "dialog"},
        {"start": 50.0, "end": 51.0, "text_zh": g1, "track": "dialog"},
        {"start": 59.0, "end": 60.0, "text_zh": g2, "track": "dialog"},
        {"start": 61.0, "end": 62.0, "text_zh": g3, "track": "dialog"},
        {"start": 62.0, "end": 63.0, "text_zh": g4, "track": "dialog"},
    ]
    out_segs, failed = ns["translate_segments"](segs)
    assert failed == []
    assert out_segs[0]["text_id"] == "Halo"
    assert all(s.get("drop") is True and s["text_id"] == "" for s in out_segs[1:])
    assert calls["gem"] == list(ns["GEMINI_MODELS"][:2])
    assert ns["_cache_get"](g1) == "__DROP_CONFIRMED__"

    ns["cf_translate"] = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("cache should hit"))
    ns["gemini_translate"] = lambda *a: (_ for _ in ()).throw(AssertionError("cache should hit"))
    out_cached, failed_cached = ns["translate_segments"]([
        {"start": 50.0, "end": 51.0, "text_zh": g1, "track": "dialog"},
        {"start": 61.0, "end": 62.0, "text_zh": g3, "track": "dialog"},
    ])
    assert failed_cached == [] and all(s.get("drop") is True for s in out_cached)


def test_drama_context_retries_failed_llm_cache_on_resume(tmp_path, monkeypatch):
    eps = tmp_path / "eps"
    out = tmp_path / "out"
    eps.mkdir()
    out.mkdir()
    meta_file = eps / "series.json"
    meta_file.write_text(json.dumps({"id": "7721247827073960984", "title": "与他隐婚的第三年", "intro": "Sinopsis"}, ensure_ascii=False), encoding="utf-8")

    from shared.drama_context import collect_local_metadata, find_context_metadata_files, hash_files
    metas = find_context_metadata_files(str(eps))
    _, valid_metas = collect_local_metadata(metas)
    h = hash_files(valid_metas)
    (out / "drama_context.yaml").write_text(
        yaml.safe_dump({
            "locked": False,
            "images_hash": h,
            "title_zh": "与他隐婚的第三年",
            "title_id": "",
            "names": {},
        }, allow_unicode=True),
        encoding="utf-8",
    )

    calls = {"http": 0}
    payload_json = {
        "title_zh": "与他隐婚的第三年",
        "title_id": "Tahun Ketiga Nikah Diam-Diam",
        "synopsis": "Drama nikah rahasia.",
        "names": {"陆沉": "Lu Chen"},
    }

    class _FakeResp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self):
            return json.dumps({"choices": [{"message": {"content": json.dumps(payload_json, ensure_ascii=False)}}]}).encode("utf-8")

    def _fake_urlopen(req, timeout=None):
        calls["http"] += 1
        return _FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    ctx1, _ = load_or_build_drama_context(str(eps), str(out), gemini_key="gem-test")
    assert calls["http"] == 1
    assert ctx1["title_id"] == "Tahun Ketiga Nikah Diam-Diam"
    assert ctx1["names"]["陆沉"] == "Lu Chen"

    ctx2, _ = load_or_build_drama_context(str(eps), str(out), gemini_key="gem-test")
    assert calls["http"] == 1
    assert ctx2["title_id"] == "Tahun Ketiga Nikah Diam-Diam"




