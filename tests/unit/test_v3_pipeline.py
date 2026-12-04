import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
NB_DIR = ROOT / "notebook"
SRC = NB_DIR / "src"
SHARED = SRC / "shared"

for _p in (ROOT, NB_DIR, SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_colab_nb import expand_includes
from shared.drama_context import build_auto_glossary_prompt, merge_auto_glossary
from shared.funasr_verify import verify_episode_funasr
from shared.multisub import (
    classify_episode_tracks,
    cluster_frame_detections,
    is_flash_gibberish,
    is_latin_ocr_noise,
    track_chunk_clusters_v3,
)
from shared.roi_probe import WIDE_ROI, auto_probe_roi, compute_crop_rect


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
    profs = {k: {**defs, **(v or {})} for k, v in (raw.get("profiles") or {}).items()}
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


def _make_vid(path, size="360x640", dur="3"):
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
         f"testsrc=size={size}:rate=24", "-t", str(dur), "-c:v", "libx264",
         "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )


def test_v3_compute_crop_rect_and_auto_probe_roi(tmp_path):
    (cw, ch, cx, cy), eff = compute_crop_rect(1080, 1920, (0.05, 0.50, 0.95, 0.95))
    assert cw % 2 == 0 and ch % 2 == 0 and cx % 2 == 0 and cy % 2 == 0
    assert 0.0 <= eff[0] < eff[2] <= 1.0 and 0.0 <= eff[1] < eff[3] <= 1.0

    vid = tmp_path / "ep01.mp4"
    _make_vid(vid, size="360x640", dur="3")
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    def _fake_engine():
        def _run(arr):
            h_c, w_c = arr.shape[:2]
            py0, py1 = int(h_c * 0.45), int(h_c * 0.55)
            box = [[w_c * 0.2, py0], [w_c * 0.8, py0], [w_c * 0.8, py1], [w_c * 0.2, py1]]
            return SimpleNamespace(txts=["你好世界"], scores=[0.95], boxes=[box])
        return _run

    roi, preview = auto_probe_roi([str(vid)], str(out_dir), _fake_engine, n_frames=15)
    assert roi[0] == 0.04 and roi[2] == 0.96
    assert 0.55 < roi[1] < roi[3] < 0.95
    assert Path(preview).exists()
    ctx_yaml = yaml.safe_load((out_dir / "drama_context.yaml").read_text(encoding="utf-8"))
    assert list(roi) == ctx_yaml["roi"]
    assert ctx_yaml["roi_locked"] is False

    ctx_yaml["roi"] = [0.04, 0.70, 0.96, 0.88]
    ctx_yaml["roi_locked"] = True
    (out_dir / "drama_context.yaml").write_text(yaml.safe_dump(ctx_yaml), encoding="utf-8")
    roi_locked, _ = auto_probe_roi([str(vid)], str(out_dir), lambda: (_ for _ in ()).throw(AssertionError("should not probe")), force=True)
    assert roi_locked == (0.04, 0.70, 0.96, 0.88)

    out_empty = tmp_path / "out_empty"
    out_empty.mkdir()
    roi_fb, _ = auto_probe_roi([str(vid)], str(out_empty), lambda: (lambda arr: SimpleNamespace(txts=[], scores=[], boxes=[])), n_frames=15)
    assert roi_fb == WIDE_ROI


def test_v3_fuzzy_tracking_majority_vote_and_symmetric_guard():
    frames = [
        [{"text": "你今天吃了吗啊", "bbox": [0.2, 0.70, 0.8, 0.75], "kind": "horiz", "conf": 0.9}],
        [{"text": "你今天吃了吗啊", "bbox": [0.2, 0.70, 0.8, 0.75], "kind": "horiz", "conf": 0.92}],
        [{"text": "你今天吃了嘛啊", "bbox": [0.2, 0.70, 0.8, 0.75], "kind": "horiz", "conf": 0.85}],
        [{"text": "你今天吃了吗啊", "bbox": [0.2, 0.70, 0.8, 0.75], "kind": "horiz", "conf": 0.94}],
    ]
    segs = track_chunk_clusters_v3(frames, 0.0, 1.6, fps=2.5, min_dur=0.35, fuzzy_min=0.85)
    assert len(segs) == 1
    assert segs[0]["text_zh"] == "你今天吃了吗啊"
    assert segs[0]["conf"] > 0.88

    asym = [
        [{"text": "你好", "bbox": [0.3, 0.70, 0.5, 0.75], "kind": "horiz", "conf": 0.9}],
        [{"text": "你好今天天气真的很不错啊", "bbox": [0.2, 0.70, 0.8, 0.75], "kind": "horiz", "conf": 0.9}],
    ]
    segs_asym = track_chunk_clusters_v3(asym, 0.0, 2.0, fps=1.0, min_dur=0.35, fuzzy_min=0.85)
    assert len(segs_asym) == 2

    tie = [
        [{"text": "今天", "bbox": [0.3, 0.70, 0.7, 0.75], "kind": "horiz", "conf": 0.8}],
        [{"text": "今天好", "bbox": [0.3, 0.70, 0.7, 0.75], "kind": "horiz", "conf": 0.8}],
    ]
    segs_tie = track_chunk_clusters_v3(tie, 0.0, 1.0, fps=2.0, min_dur=0.35, fuzzy_min=0.6)
    assert len(segs_tie) == 1 and segs_tie[0]["text_zh"] == "今天好"


def test_v3_ocr_chunk_native_crop_and_auto_fallback(tmp_path):
    ns = _load_cfg_ns(tmp_path)
    ns["MAX_EPISODES"] = 0
    ns["AUTO_PROBE_ROI"] = False
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_04_ocr.py", ns)

    vid = tmp_path / "episodes" / "ep01.mp4"
    _make_vid(vid, size="360x640", dur="3")
    ns["ROI"] = (0.04, 0.70, 0.96, 0.88)
    ns["get_engine"] = lambda: (lambda arr: SimpleNamespace(
        txts=["这是测试台词"], scores=[0.95],
        boxes=[[[20, 10], [arr.shape[1] - 20, 10], [arr.shape[1] - 20, arr.shape[0] - 10], [20, arr.shape[0] - 10]]],
    ))

    out_json = tmp_path / "chunk.json"
    segs, _ = ns["ocr_chunk_v3"](str(vid), 0.0, 2.0, str(out_json))
    assert out_json.exists()
    assert len(segs) == 1 and segs[0]["text_zh"] == "这是测试台词"

    ns["probe"] = lambda p: (60.0, 360, 640)
    calls = []

    def _fake_ocr_segs(vp, dur, bar=None, ep_index=None, roi_override=None, ignore_chunk_cache=False):
        calls.append(roi_override)
        if roi_override is None:
            return [{"start": 1.0, "end": 2.0, "text_zh": "只有一句", "bbox": [0.2, 0.72, 0.8, 0.78]}], {"ocr": 0.1}
        return [
            {"start": 1.0, "end": 3.0, "text_zh": "第一句台词", "bbox": [0.2, 0.62, 0.8, 0.68]},
            {"start": 5.0, "end": 7.0, "text_zh": "第二句台词", "bbox": [0.2, 0.62, 0.8, 0.68]},
            {"start": 9.0, "end": 11.0, "text_zh": "第三句台词", "bbox": [0.2, 0.62, 0.8, 0.68]},
        ], {"ocr": 0.2}

    ns["ocr_segments"] = _fake_ocr_segs
    segs_ep, _, _, _ = ns["ocr_episode"](str(vid), 1, 1)
    assert calls == [None, ns["WIDE_ROI"]]
    assert len(segs_ep) == 3
    ep_payload = json.loads((Path(ns["PER_EP_DIR"]) / "ep01_ocr.json").read_text(encoding="utf-8"))
    assert ep_payload["roi_fallback"] is True


def test_v3_auto_glossary_contextual_translate_and_nonblocking(tmp_path, monkeypatch):
    ns = _load_cfg_ns(tmp_path)
    ns["MAX_EPISODES"] = 0
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_06_translate.py", ns)

    ctx_path = Path(ns["BASE_OUT_DIR"]) / "drama_context.yaml"
    ctx_path.write_text(yaml.safe_dump({"locked": False, "names": {"林辰": "Lin Chen"}, "terms": {}}), encoding="utf-8")
    p = build_auto_glossary_prompt(["林辰和苏晚去了星河集团"], {"names": {"林辰": "Lin Chen"}})
    assert "星河集团" in p
    updated, changed = merge_auto_glossary(str(ctx_path), {"names": {"苏晚": "Su Wan"}, "terms": {"星河集团": "Grup Xinghe"}})
    assert changed is True and updated["names"]["苏晚"] == "Su Wan" and updated["auto_glossary_done"] is True
    ctx_locked = yaml.safe_load(ctx_path.read_text(encoding="utf-8"))
    ctx_locked["locked"] = True
    ctx_path.write_text(yaml.safe_dump(ctx_locked), encoding="utf-8")
    _, changed_locked = merge_auto_glossary(str(ctx_path), {"names": {"新人": "Xin Ren"}})
    assert changed_locked is False

    monkeypatch.setenv("CF_API_TOKEN", "cf-tok")
    monkeypatch.setenv("CF_ACCOUNT_ID", "cf-acc")
    ns["CF_API_URL"] = "https://api.cloudflare.com/client/v4/accounts/cf-acc/ai/v1/chat/completions"
    ns["TRANSLATE_EPISODE_CHUNK"] = 5
    ns["LLAMA_CHUNK"] = 5
    ns["TRANSLATE_CONTEXT_LINES"] = 2

    seen_calls = []

    def _fake_llama(lines, context_lines=None):
        seen_calls.append((list(lines), list(context_lines or [])))
        return [x.replace("台词", "Dialog ") for x in lines]

    ns["llama_translate"] = _fake_llama
    segs_8 = [{"start": float(i), "end": float(i) + 0.8, "text_zh": f"台词{i}", "track": "dialog"} for i in range(8)]
    segs_8.append({"start": 9.0, "end": 9.8, "text_zh": "台词0", "track": "dialog"})
    out_ep, failed_ep = ns["translate_segments"](segs_8)
    assert not failed_ep
    assert len(seen_calls) == 2
    assert len(seen_calls[0][0]) == 5 and seen_calls[0][1] == []
    assert len(seen_calls[1][0]) == 4 and seen_calls[1][1] == ["台词3", "台词4"]
    assert out_ep[-1]["text_id"] == "Dialog 0"

    ep1 = Path(ns["EPISODES_DIR"]) / "ep1.mp4"
    ep2 = Path(ns["EPISODES_DIR"]) / "ep2.mp4"
    ep1.write_bytes(b"0")
    ep2.write_bytes(b"0")
    (Path(ns["PER_EP_DIR"]) / "ep1_ocr.json").write_text(json.dumps({
        "episode": "ep1", "segments": [{"start": 0.0, "end": 1.0, "text_zh": "你好", "track": "dialog"}],
    }), encoding="utf-8")
    (Path(ns["PER_EP_DIR"]) / "ep2_ocr.json").write_text(json.dumps({
        "episode": "ep2", "segments": [{"start": 0.0, "end": 1.0, "text_zh": "再见", "track": "dialog"}],
    }), encoding="utf-8")

    ns["FAILED_EPISODES"] = []
    ns["llama_translate"] = lambda lines, context_lines=None: None if lines == ["你好"] else ["Sampai jumpa"]
    ns["gemini_translate"] = lambda *a, **kw: None
    ns["tiprouter_translate"] = lambda *a, **kw: None
    assert ns["translate_episode"](str(ep1), 1, 2) is False
    assert ns["translate_episode"](str(ep2), 2, 2) is True
    assert (Path(ns["PER_EP_DIR"]) / "ep1_review.json").exists()
    assert not (Path(ns["PER_EP_DIR"]) / "ep1_id.srt").exists()
    assert (Path(ns["PER_EP_DIR"]) / "ep2_id.srt").exists()
    assert [x["episode"] for x in ns["FAILED_EPISODES"]] == ["ep1"]

    _exec_cell("cell_07_render.py", ns)
    assert ns["render_episode"](str(ep1), 1, 2) is None


def test_v3_funasr_verify_and_preflight_no_ctranslate2(tmp_path):
    segs = [
        {"start": 0.5, "end": 1.8, "text_zh": "错误文本", "conf": 0.60, "track": "dialog"},
        {"start": 5.0, "end": 6.5, "text_zh": "正常台词", "conf": 0.95, "track": "dialog"},
    ]
    asr_mock = [
        {"start": 0.5, "end": 1.8, "text": "正确台词"},
        {"start": 2.5, "end": 4.0, "text": "漏掉的台词"},
        {"start": 5.0, "end": 6.5, "text": "不要覆盖高置信"},
    ]
    verified, stats = verify_episode_funasr(
        "dummy.mp4", segs, 7.0,
        drama_context={"names": {"林辰": "Lin Chen"}},
        asr_fn=lambda vp, hotwords="": asr_mock,
    )
    assert stats == {"verified": 1, "filled_gaps": 1}
    assert [s["text_zh"] for s in verified] == ["正确台词", "漏掉的台词", "正常台词"]

    ns_pre = {"__name__": "__main__", "PROFILE": "pc"}
    _exec_cell("cell_02_preflight.py", ns_pre)
    assert "ctranslate2" not in (SRC / "cell_02_preflight.py").read_text(encoding="utf-8")


def test_v3_multi_gpu_split_helper(tmp_path):
    ns = _load_cfg_ns(tmp_path, profile="kaggle")
    ns["MAX_EPISODES"] = 0
    ns["AUTO_PROBE_ROI"] = False
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_04_ocr.py", ns)
    buckets = ns["_split_round_robin"](["a.mp4", "b.mp4", "c.mp4", "d.mp4", "e.mp4"], 2)
    assert buckets == [["a.mp4", "c.mp4", "e.mp4"], ["b.mp4", "d.mp4"]]


def test_v31_roi_padding_latin_noise_overlap_dedupe_and_flash_filter(tmp_path):
    vid = tmp_path / "ep_roi.mp4"
    _make_vid(vid, size="360x640", dur="3")
    out_dir = tmp_path / "out_roi"
    out_dir.mkdir()

    def _eng():
        def _run(arr):
            h_c, w_c = arr.shape[:2]
            py0, py1 = int(h_c * 0.42), int(h_c * 0.52)
            box = [[w_c * 0.2, py0], [w_c * 0.8, py0], [w_c * 0.8, py1], [w_c * 0.2, py1]]
            return SimpleNamespace(txts=["我的妻子"], scores=[0.98], boxes=[box])
        return _run

    roi, _ = auto_probe_roi([str(vid)], str(out_dir), _eng, n_frames=15)
    assert roi[1] >= 0.648, roi

    for noisy in (
        "PA-GS0908", "ZEGNA", "V ZEGNA", "C ZEGNA", "SINGE 1876",
        "FEXASANE", "CEXASA&A", "V DETTER OF RECOMMENIWTION DANCE",
        "ULITER OF RECOMMENDATION DANCE",
    ):
        assert is_latin_ocr_noise(noisy) is True, noisy
    for valid_lat in ("ALSURR 120.", "Hello world", "Perfect"):
        assert is_latin_ocr_noise(valid_lat) is False, valid_lat

    roi_n = (0.05, 0.55, 0.95, 0.93)
    cw, ch = 900, 720
    def _q(x0, y0, x1, y1):
        px0 = (x0 - roi_n[0]) / (roi_n[2] - roi_n[0]) * cw
        px1 = (x1 - roi_n[0]) / (roi_n[2] - roi_n[0]) * cw
        py0 = (y0 - roi_n[1]) / (roi_n[3] - roi_n[1]) * ch
        py1 = (y1 - roi_n[1]) / (roi_n[3] - roi_n[1]) * ch
        return [[px0, py0], [px1, py0], [px1, py1], [px0, py1]]

    cl_ov = cluster_frame_detections(
        ["是一", "一场交易"], [0.95, 0.95],
        [_q(0.30, 0.66, 0.41, 0.71), _q(0.40, 0.66, 0.60, 0.71)],
        1, cw, ch, roi_n,
    )
    assert len(cl_ov) == 1 and cl_ov[0]["text"] == "是一场交易", cl_ov

    assert is_flash_gibberish("程江道口屋理好灾神行生夫文包之舰谊唇载入北安庄滚薄", 0.4) is True
    assert is_flash_gibberish("正常对话长度", 0.4) is False
    segs = [
        {"start": 0.4, "end": 0.8, "text_zh": "现在", "bbox": [0.42, 0.66, 0.58, 0.71]},
        {"start": 1.0, "end": 2.2, "text_zh": "我的妻子", "bbox": [0.35, 0.66, 0.65, 0.71]},
        {"start": 3.0, "end": 3.4, "text_zh": "人", "bbox": [0.46, 0.66, 0.54, 0.71]},
        {"start": 4.0, "end": 4.4, "text_zh": "程江道口屋理好灾神行生夫文包之舰谊唇载入北安庄滚薄", "bbox": [0.25, 0.66, 0.75, 0.71]},
    ]
    kept, info = classify_episode_tracks(segs, multi_subtitle=False, namecard_mode="drop")
    assert [s["text_zh"] for s in kept] == ["现在", "我的妻子"]
    assert info["dropped_bg"] == 2

    prompt = build_auto_glossary_prompt(["林辰来了"], {})
    assert "Lin Chen" in prompt and "SPASI" in prompt

    ns = _load_cfg_ns(tmp_path)
    ns["MAX_EPISODES"] = 0
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_06_translate.py", ns)
    (Path(ns["BASE_OUT_DIR"]) / "drama_context.yaml").write_text(
        yaml.safe_dump({"locked": False, "names": {}, "terms": {}}), encoding="utf-8"
    )
    ep_v = Path(ns["EPISODES_DIR"]) / "ep1.mp4"
    ep_v.write_bytes(b"0")
    (Path(ns["PER_EP_DIR"]) / "ep1_ocr.json").write_text(json.dumps({
        "episode": "ep1",
        "segments": [
            {"start": 1.0, "end": 1.4, "text_zh": "噪声一帧", "conf": 0.60},
            {"start": 2.0, "end": 3.2, "text_zh": "林辰来了", "conf": 0.98},
        ],
    }), encoding="utf-8")
    seen_prompt = []
    ns["auto_glossary_llm_fn"] = lambda pr: (seen_prompt.append(pr), '{"names": {"林辰": "Lin Chen"}, "terms": {}}')[1]
    assert ns["run_auto_glossary"]([str(ep_v)]) is True
    assert "林辰来了" in seen_prompt[0] and "噪声一帧" not in seen_prompt[0]


def test_v32_sequential_dedupe_diagnostics_and_llama_chunk(tmp_path):
    ns = _load_cfg_ns(tmp_path)
    assert ns["OCR_COARSE_STRIDE"] == 1
    assert ns["LLAMA_CHUNK"] == 60
    assert ns["OCR_MODEL_VERSION"] == ""
    assert ns["FPS"] == 2.5

    assert is_latin_ocr_noise("120 CHA") is True
    assert is_latin_ocr_noise("100 USD") is False
    assert is_latin_ocr_noise("500 RMB") is False
    assert is_latin_ocr_noise("100 VIP") is False

    ns["MAX_EPISODES"] = 0
    ns["AUTO_PROBE_ROI"] = False
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_04_ocr.py", ns)

    class _FakeSess:
        def __init__(self, provs):
            self._provs = provs
        def get_providers(self):
            return self._provs

    fake_engine_obj = SimpleNamespace(
        text_det=SimpleNamespace(session=SimpleNamespace(session=_FakeSess(["CUDAExecutionProvider", "CPUExecutionProvider"]))),
        text_rec=SimpleNamespace(session=SimpleNamespace(session=_FakeSess(["CPUExecutionProvider"]))),
    )
    det_p, rec_p = ns["_inspect_rapidocr_providers"](fake_engine_obj)
    assert det_p == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert rec_p == ["CPUExecutionProvider"]

    vid = tmp_path / "episodes" / "ep_seq.mp4"
    _make_vid(vid, size="360x640", dur="3")
    ns["ROI"] = (0.04, 0.70, 0.96, 0.88)
    logs = []
    ns["dlog"] = logs.append
    ns["get_engine"] = lambda: (lambda arr: SimpleNamespace(
        txts=["稳定台词"], scores=[0.96],
        boxes=[[[20, 10], [arr.shape[1] - 20, 10], [arr.shape[1] - 20, arr.shape[0] - 10], [20, arr.shape[0] - 10]]],
        elapse_list=[0.02, 0.0, 0.03],
    ))

    out_json = tmp_path / "seq_chunk.json"
    segs, _ = ns["ocr_chunk_v3"](str(vid), 0.0, 3.0, str(out_json))
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["evals"] >= 1
    assert data["det_s"] > 0 and data["rec_s"] > 0
    assert any("evals=" in ln and "det=" in ln and "rec=" in ln for ln in logs), logs
    assert len(segs) == 1 and segs[0]["text_zh"] == "稳定台词"


def test_v33_det_limit_and_latin_noise(tmp_path):
    assert is_latin_ocr_noise("ANN XAS") is True
    assert is_latin_ocr_noise("100 USD") is False
    assert is_latin_ocr_noise("100000 USD") is False
    assert is_latin_ocr_noise("2025 01") is False
    assert is_latin_ocr_noise("ALSURR 120.") is False

    for fname in ("cell_04_ocr.py", "cell_02c_calibrate.py"):
        src = (SRC / fname).read_text(encoding="utf-8")
        assert '"Det.limit_type": "max"' in src
        assert '"Det.limit_side_len": 960' in src

    ns = _load_cfg_ns(tmp_path)
    ns["MAX_EPISODES"] = 0
    ns["AUTO_PROBE_ROI"] = False
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_04_ocr.py", ns)
    fp = ns["ocr_fingerprint"]()
    assert fp["det_limit"] == "max:960"


