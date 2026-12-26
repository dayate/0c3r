import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
NB_DIR = ROOT / "notebook"
SRC = NB_DIR / "src"
SHARED = SRC / "shared"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(NB_DIR) not in sys.path:
    sys.path.insert(0, str(NB_DIR))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from build_colab_nb import expand_includes
from shared.job_state import JobState
from shared.namecard import is_name_card
from shared.validate import collect_non_mandarin
from shared.qa_density import density_report
import local_pipeline as lp


def _exec_cell(name, ns):
    text = (SRC / name).read_text(encoding="utf-8")
    code = expand_includes(text, SHARED)
    exec(compile(code, name, "exec"), ns)
    return ns


def test_b1_strip_ansi_local():
    assert lp.strip_ansi("\x1b[32m[INFO] ok\x1b[0m") == "[INFO] ok"


def test_c3_merge_srt_rejects_mandarin(tmp_path):
    per_ep = tmp_path / "per_episode"
    merged = tmp_path / "merged"
    per_ep.mkdir()
    merged.mkdir()
    (per_ep / "ep1_ocr.json").write_text(json.dumps({
        "episode": "ep1",
        "duration": 5.0,
        "segments": [{"start": 0.5, "end": 2.0, "text_zh": "你好", "text_id": "Halo 世界"}],
    }, ensure_ascii=False), encoding="utf-8")

    ns = {"__name__": "__main__", "PER_EP_DIR": str(per_ep), "MERGED_DIR": str(merged), "MAX_EPISODES": 10}
    _exec_cell("cell_01b_validate.py", ns)
    with pytest.raises(ValueError, match="Mandarin"):
        _exec_cell("cell_08_merge_srt.py", ns)


def test_c4_glossary_no_hardcoded_drama_names(tmp_path):
    for p in list(SRC.glob("*.py")) + list(SRC.glob("*.md")) + list(ROOT.glob("*.py")):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for forbidden in ("Han Muchen", "Wen Yi", "瘟疫"):
            assert forbidden not in txt, f"{forbidden} masih ada di {p}"

    glos_p = tmp_path / "test_drama.yaml"
    glos_p.write_text(
        "names:\n  韩沐宸: Han Muchen\noverrides:\n  瘟疫: Wen Yi\nrole_words:\n  - 总裁\n",
        encoding="utf-8",
    )
    names, overrides, roles = lp.load_glossary(str(glos_p))
    assert names.get("韩沐宸") == "Han Muchen"
    assert overrides.get("瘟疫") == "Wen Yi"
    assert "总裁" in roles


def test_c5_skip_gemini_without_key_and_fail_without_any_key(monkeypatch, tmp_path):
    ns = {"__name__": "__main__"}
    cfg_txt = expand_includes((SRC / "cell_01_config.py").read_text(encoding="utf-8"), SHARED)
    cfg_txt = cfg_txt.replace('EPISODES_DIR = "/content/drive/MyDrive/duanju/input"', f'EPISODES_DIR = r"{tmp_path}"')
    cfg_txt = cfg_txt.replace('BASE_OUT_DIR = "/content/drive/MyDrive/duanju/output"', f'BASE_OUT_DIR = r"{tmp_path}"')
    exec(compile(cfg_txt, "cfg", "exec"), ns)
    _exec_cell("cell_01b_validate.py", ns)
    ns["MAX_EPISODES"] = 0
    logs = []
    ns["dlog"] = logs.append
    ns["TRANSLATE_MODE"] = "line_cache"
    _exec_cell("cell_06_translate.py", ns)

    for k in ("CF_API_TOKEN", "CF_ACCOUNT_ID", "GEMINI_API_KEY", "TIPROUTER_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    ns["CF_API_URL"] = ""
    ns["TIPROUTER_API_KEY"] = ""
    ns["_cache"] = {}
    with pytest.raises(RuntimeError, match="Tidak ada provider terjemahan"):
        ns["translate_segments"]([{"start": 0.5, "end": 1.5, "text_zh": "你好"}])

    ns["TRANSLATE_PROVIDER"] = "auto"
    ns["TIPROUTER_ENABLED"] = True
    monkeypatch.setenv("TIPROUTER_API_KEY", "dummy")
    ns["tiprouter_translate"] = lambda lines, m: ["Halo" for _ in lines]
    ns["llama_translate"] = lambda lines: None
    ns["gemini_translate"] = lambda lines, m: (_ for _ in ()).throw(AssertionError("Gemini tidak boleh dipanggil"))
    logs.clear()
    out, failed = ns["translate_segments"]([{"start": 0.5, "end": 1.5, "text_zh": "你好"}])
    assert not failed and out[0]["text_id"] == "Halo"
    assert sum(1 for ln in logs if f"Gemini ({len(ns['GEMINI_MODELS'])} varian) dilewati" in ln) == 1


def test_c6_cooldown_429(tmp_path):
    ns = {"__name__": "__main__"}
    cfg_txt = expand_includes((SRC / "cell_01_config.py").read_text(encoding="utf-8"), SHARED)
    cfg_txt = cfg_txt.replace('EPISODES_DIR = "/content/drive/MyDrive/duanju/input"', f'EPISODES_DIR = r"{tmp_path}"')
    cfg_txt = cfg_txt.replace('BASE_OUT_DIR = "/content/drive/MyDrive/duanju/output"', f'BASE_OUT_DIR = r"{tmp_path}"')
    exec(compile(cfg_txt, "cfg", "exec"), ns)
    _exec_cell("cell_01b_validate.py", ns)
    ns["MAX_EPISODES"] = 0
    ns["TRANSLATE_MODE"] = "line_cache"
    _exec_cell("cell_06_translate.py", ns)
    ns["mark_429"]("x")
    assert ns["is_down"]("x") is True


def test_c7_merge_vid_reencodes_mismatch(tmp_path):
    hard_dir = tmp_path / "hardsub"
    work_dir = tmp_path / "work"
    merged_dir = tmp_path / "merged"
    hard_dir.mkdir()
    work_dir.mkdir()
    merged_dir.mkdir()

    v1 = hard_dir / "ep1_id_hardsub.mp4"
    v2 = hard_dir / "ep2_id_hardsub.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=24",
                    "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "1",
                    "-c:v", "libx264", "-c:a", "aac", "-shortest", str(v1)], check=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=24",
                    "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "1",
                    "-c:v", "libx264", "-c:a", "aac", "-shortest", str(v2)], check=True)

    logs = []
    ns = {
        "__name__": "__main__",
        "HARDSUB_EP_DIR": str(hard_dir),
        "WORK_DIR": str(work_dir),
        "MERGED_DIR": str(merged_dir),
        "MAX_EPISODES": 10,
        "dlog": logs.append,
    }
    _exec_cell("cell_09_merge_vid.py", ns)
    out_mp4 = merged_dir / "merged_all_episodes_id_hardsub.mp4"
    assert out_mp4.exists() and out_mp4.stat().st_size > 0
    assert any("parameter tidak seragam, encode ulang" in ln for ln in logs)


def test_c9_density_report():
    logs = []
    warns = density_report([("a", 48, 123.6), ("b", 25, 103.1), ("c", 60, 166.6)], log_fn=logs.append)
    assert warns == ["b"]
    assert any("PERINGATAN b" in ln for ln in logs)


def test_c11_collect_non_mandarin():
    items = collect_non_mandarin([
        {"start": 1.0, "end": 2.0, "text_zh": "ALSURR 120."},
        {"start": 2.5, "end": 3.5, "text_zh": "你好"},
    ])
    assert len(items) == 1 and items[0]["text_zh"] == "ALSURR 120."


def test_d1_d2_preflight(monkeypatch):
    ns = {"__name__": "__main__", "PROFILE": "colab", "CF_API_URL": "", "CF_ACCOUNT_ID": ""}
    logs = []
    ns["dlog"] = logs.append
    _exec_cell("cell_02_preflight.py", ns)
    for k in ("CF_API_TOKEN", "CF_ACCOUNT_ID", "GEMINI_API_KEY", "TIPROUTER_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(RuntimeError, match="Tidak ada key terjemahan"):
        ns["preflight"](min_free_gb=0.01, need_one_provider=True, total_durasi_video_detik=120.0)
    assert any("PERINGATAN CPU" in ln for ln in logs)


def test_e2_e3_e7_and_f2_f9(tmp_path):
    ns = {"__name__": "__main__"}
    cfg_txt = expand_includes((SRC / "cell_01_config.py").read_text(encoding="utf-8"), SHARED)
    cfg_txt = cfg_txt.replace('EPISODES_DIR = "/content/drive/MyDrive/duanju/input"', f'EPISODES_DIR = r"{tmp_path}"')
    cfg_txt = cfg_txt.replace('BASE_OUT_DIR = "/content/drive/MyDrive/duanju/output"', f'BASE_OUT_DIR = r"{tmp_path}"')
    exec(compile(cfg_txt, "cfg", "exec"), ns)
    _exec_cell("cell_01b_validate.py", ns)
    ns["MAX_EPISODES"] = 0
    _exec_cell("cell_04_ocr.py", ns)
    a = np.zeros((16, 64), dtype=np.uint8)
    assert ns["roi_sama"](a, a.copy()) is True
    b = np.full((16, 64), 255, dtype=np.uint8)
    assert ns["roi_sama"](a, b) is False

    logs = []
    ns["dlog"] = logs.append
    _exec_cell("cell_07_render.py", ns)
    segs300 = [{"start": i * 0.5, "end": i * 0.5 + 0.4, "text_zh": "你好", "text_id": "Halo",
                "bbox": [0.2, 0.66, 0.8, 0.72]} for i in range(300)]
    band = ns["compute_band"](segs300, 360)
    fc, label = ns["build_blur"](segs300, band, 640, 360, "dynamic")
    assert label == "[bg]" and any("dialihkan ke static" in ln for ln in logs)

    for p in SRC.glob("*.py"):
        txt = p.read_text(encoding="utf-8")
        assert "def natural_key(" not in txt, p
        assert "def normalize_segments(" not in txt, p
        assert "def is_name_card(" not in txt, p

    assert not list(SRC.glob("nb_new_*"))

    js = JobState()
    js.update(running=True, stage="ocr")
    snap = js.snapshot()
    assert snap["running"] is True and snap["stage"] == "ocr"

    ns["TRANSLATE_MODE"] = "line_cache"
    _exec_cell("cell_06_translate.py", ns)
    ns["GLOSSARY_HASH"] = "hash_a"
    k1 = ns["_cache_key"]("你好")
    ns["GLOSSARY_HASH"] = "hash_b"
    k2 = ns["_cache_key"]("你好")
    assert k1 != k2

    assert is_name_card("总裁", [0.05, 0.50, 0.12, 0.65], role_words=("总裁",))


def test_render_constant_quality_default_no_bitrate_cap(monkeypatch, tmp_path):
    ns = {"__name__": "__main__"}
    cfg_txt = expand_includes((SRC / "cell_01_config.py").read_text(encoding="utf-8"), SHARED)
    cfg_txt = cfg_txt.replace('EPISODES_DIR = "/content/drive/MyDrive/duanju/input"', f'EPISODES_DIR = r"{tmp_path}"')
    cfg_txt = cfg_txt.replace('BASE_OUT_DIR = "/content/drive/MyDrive/duanju/output"', f'BASE_OUT_DIR = r"{tmp_path}"')
    exec(compile(cfg_txt, "cfg", "exec"), ns)
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_07_render.py", ns)

    assert ns["BITRATE_FACTOR"] == 0
    assert ns["CRF"] == 26
    cmds = []
    ns["has_nvenc"] = lambda: True
    ns["probe"] = lambda p: (1.0, 640, 360)

    def _fake_run(cmd, dur, tag, bar=None, stem=""):
        cmds.append(cmd)
        Path(cmd[-1]).write_bytes(b"ok")
        return 0, "", 0.1

    ns["run_ffmpeg"] = _fake_run
    vid = tmp_path / "in.mp4"
    vid.write_bytes(b"src")
    out = tmp_path / "out.mp4"
    enc, _ = ns["render_hardsub"](str(vid), str(out), [{"start": 0.1, "end": 0.9, "text_zh": "你好", "text_id": "Halo"}], 640, 360, mode="none")
    assert enc == "hevc_nvenc"
    assert "-hwaccel" in cmds[0] and "cuda" in cmds[0]
    assert "-preset" in cmds[0] and cmds[0][cmds[0].index("-preset") + 1] == "p5"
    assert "-rc" in cmds[0] and "vbr" in cmds[0]
    assert "-cq" in cmds[0] and "31" in cmds[0]
    assert "-spatial-aq" in cmds[0] and cmds[0][cmds[0].index("-spatial-aq") + 1] == "1"
    assert "-aq-strength" in cmds[0] and cmds[0][cmds[0].index("-aq-strength") + 1] == "8"
    assert "-rc-lookahead" in cmds[0] and cmds[0][cmds[0].index("-rc-lookahead") + 1] == "20"
    assert "-bf" in cmds[0] and cmds[0][cmds[0].index("-bf") + 1] == "3"
    assert "-b_ref_mode" in cmds[0] and cmds[0][cmds[0].index("-b_ref_mode") + 1] == "middle"
    assert "-temporal-aq" not in cmds[0]  # Turing HEVC NVENC rejects temporal AQ
    assert "-b:v" in cmds[0] and cmds[0][cmds[0].index("-b:v") + 1] == "0"
    assert "-maxrate" in cmds[0] and int(cmds[0][cmds[0].index("-maxrate") + 1]) >= 1_200_000

    # CUDA decode failure falls back to CPU decode + hevc_nvenc
    cmds_fb = []

    def _cuda_fail_then_ok(cmd, dur, tag, bar=None, stem=""):
        cmds_fb.append(cmd)
        if "-hwaccel" in cmd:
            return 1, "hwaccel failed", 0.05
        Path(cmd[-1]).write_bytes(b"ok")
        return 0, "", 0.1

    ns["run_ffmpeg"] = _cuda_fail_then_ok
    out_fb = tmp_path / "out_fb.mp4"
    enc_fb, _ = ns["render_hardsub"](str(vid), str(out_fb), [{"start": 0.1, "end": 0.9, "text_zh": "你好", "text_id": "Halo"}], 640, 360, mode="none")
    assert enc_fb == "hevc_nvenc" and len(cmds_fb) == 2
    assert "-hwaccel" in cmds_fb[0] and "-hwaccel" not in cmds_fb[1]

    ns["run_ffmpeg"] = _fake_run
    cmds.clear()
    ns["NVENC_MAXRATE_FACTOR"] = 0
    out2 = tmp_path / "out_nocap.mp4"
    ns["render_hardsub"](str(vid), str(out2), [{"start": 0.1, "end": 0.9, "text_zh": "你好", "text_id": "Halo"}], 640, 360, mode="none")
    assert "-maxrate" not in cmds[0]


def test_c8_whisper_episode_updates_global_dropped_and_lines(tmp_path):
    per_ep = tmp_path / "per_episode"
    work = tmp_path / "work"
    per_ep.mkdir()
    work.mkdir()
    vid = tmp_path / "ep1.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=24",
                    "-t", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(vid)], check=True)
    (per_ep / "ep1_ocr.json").write_text(json.dumps({
        "episode": "ep1",
        "segments": [{"start": 0.1, "end": 0.8, "text_zh": "你好", "bbox": [0.2, 0.6, 0.8, 0.8]}],
    }), encoding="utf-8")

    ns = {"__name__": "__main__"}
    cfg_txt = expand_includes((SRC / "cell_01_config.py").read_text(encoding="utf-8"), SHARED)
    cfg_txt = cfg_txt.replace('EPISODES_DIR = "/content/drive/MyDrive/duanju/input"', f'EPISODES_DIR = r"{tmp_path}"')
    cfg_txt = cfg_txt.replace('BASE_OUT_DIR = "/content/drive/MyDrive/duanju/output"', f'BASE_OUT_DIR = r"{tmp_path}"')
    exec(compile(cfg_txt, "cfg", "exec"), ns)
    ns["PER_EP_DIR"] = str(per_ep)
    ns["WORK_DIR"] = str(work)
    ns["MAX_EPISODES"] = 0
    ns["PARALLEL_OCR_WHISPER"] = False
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_04_ocr.py", ns)
    _exec_cell("cell_05_whisper.py", ns)
    ns["get_engine"] = lambda: object()
    ns["_transcribe_episode_asr"] = lambda *a, **kw: ([], ns["_whisper_fingerprint"]())
    assert ns["whisper_episode"](str(vid), 1, 1) is True
    assert ns["DROPPED"]["ep1"] == 0 and ns["LINES"]["ep1"] == 1


def test_gemini_dilewati_sekali_tanpa_key(monkeypatch, tmp_path):
    ns = {"__name__": "__main__"}
    cfg_txt = expand_includes((SRC / "cell_01_config.py").read_text(encoding="utf-8"), SHARED)
    cfg_txt = cfg_txt.replace('EPISODES_DIR = "/content/drive/MyDrive/duanju/input"', f'EPISODES_DIR = r"{tmp_path}"')
    cfg_txt = cfg_txt.replace('BASE_OUT_DIR = "/content/drive/MyDrive/duanju/output"', f'BASE_OUT_DIR = r"{tmp_path}"')
    exec(compile(cfg_txt, "cfg", "exec"), ns)
    ns["MAX_EPISODES"] = 0
    _exec_cell("cell_01b_validate.py", ns)
    ns["TRANSLATE_MODE"] = "line_cache"
    _exec_cell("cell_06_translate.py", ns)

    ns["TRANSLATE_PROVIDER"] = "auto"
    ns["TIPROUTER_ENABLED"] = True
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEYS", raising=False)
    for _ki in range(1, 11):
        monkeypatch.delenv(f"GEMINI_API_KEY_{_ki}", raising=False)
    monkeypatch.delenv("CF_API_TOKEN", raising=False)
    monkeypatch.delenv("CF_ACCOUNT_ID", raising=False)
    ns["_get_secret"] = lambda name, fallback="": (
        "" if (name.startswith("GEMINI_API_KEY") or name in ("CF_API_TOKEN", "CF_ACCOUNT_ID")) else "x"
    )
    ns["CF_API_URL"] = ""
    log = []
    ns["dlog"] = log.append
    panggil = []
    ns["_translate_via_api"] = lambda url, key, model, lines, *a, **k: panggil.append(model) or [f"id {i}" for i in range(len(lines))]

    segs = [{"start": 0.1, "end": 1.0, "text_zh": "你好", "text_id": ""}]
    out_segs, failed = ns["translate_segments"](segs)
    assert not failed
    assert out_segs[0]["text_id"] == "id 0"
    assert sum("Gemini" in l and "dilewati" in l for l in log) == 1
    assert not any("gemini" in m for m in panggil)


def test_s4_02_filter_noise_non_mandarin(tmp_path):
    ns = {"__name__": "__main__"}
    cfg_txt = expand_includes((SRC / "cell_01_config.py").read_text(encoding="utf-8"), SHARED)
    cfg_txt = cfg_txt.replace('EPISODES_DIR = "/content/drive/MyDrive/duanju/input"', f'EPISODES_DIR = r"{tmp_path}"')
    cfg_txt = cfg_txt.replace('BASE_OUT_DIR = "/content/drive/MyDrive/duanju/output"', f'BASE_OUT_DIR = r"{tmp_path}"')
    exec(compile(cfg_txt, "cfg", "exec"), ns)
    ns["MAX_EPISODES"] = 0
    _exec_cell("cell_01b_validate.py", ns)
    ns["TRANSLATE_MODE"] = "line_cache"
    _exec_cell("cell_06_translate.py", ns)

    segs = [
        {"start": 0.1, "end": 0.8, "text_zh": "C", "text_id": ""},
        {"start": 1.0, "end": 1.8, "text_zh": "0000", "text_id": ""},
        {"start": 2.0, "end": 2.8, "text_zh": "GLLI", "text_id": ""},
        {"start": 3.0, "end": 4.0, "text_zh": "Hello world", "text_id": ""},
    ]
    out_segs, failed = ns["translate_segments"](segs)
    assert not failed
    assert [s["text_id"] for s in out_segs[:3]] == ["", "", ""]
    assert all(s.get("drop") is True for s in out_segs[:3])
    assert out_segs[3]["text_id"] == "Hello world"

    cleaned, nstats = ns["normalize_segments"](out_segs)
    assert nstats["dropped"] == 3
    assert [s["text_id"] for s in cleaned] == ["Hello world"]


def test_drama_context_propagates_context_note(tmp_path):
    import json
    import sys

    if str(SHARED) not in sys.path:
        sys.path.insert(0, str(SHARED))
    import drama_context as dc

    series_json = tmp_path / "series.json"
    series_json.write_text(
        json.dumps(
            {
                "id": "7700112233",
                "title": "月下重逢",
                "intro": "古装宫廷",
                "contextNote": "Gaya kolosal baku, panggil Tuan Gu sebagai Yang Mulia Gu",
                "episodes": [],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    parsed = dc.parse_drama_json(str(series_json))
    assert parsed is not None
    assert "Yang Mulia Gu" in parsed["context_note"]

    merged, used = dc.collect_local_metadata([str(series_json)])
    assert used == [str(series_json)]
    assert merged is not None
    assert "Yang Mulia Gu" in merged["context_note"]

    ctx, _ = dc.extract_context_from_sources([str(series_json)], [])
    assert ctx is not None
    assert "Yang Mulia Gu" in ctx["user_note"]

    prompt = dc.build_translate_system_prompt(ctx)
    assert "PRIORITAS TINGGI" in prompt
    assert "Yang Mulia Gu" in prompt

