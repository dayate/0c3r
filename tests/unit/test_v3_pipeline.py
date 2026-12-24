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
from shared.drama_context import (
    build_auto_glossary_prompt,
    load_or_build_drama_context,
    merge_auto_glossary,
    parse_drama_json,
    parse_drama_txt,
)
from shared.funasr_verify import verify_episode_funasr
from shared.multisub import (
    classify_episode_tracks,
    clean_dialog_ocr_text,
    cluster_frame_detections,
    detect_batch_alignment_shift,
    heal_ocr_spike_sandwiches,
    is_flash_gibberish,
    is_latin_ocr_noise,
    is_llm_meta_comment,
    track_chunk_clusters_v3,
)
from shared.roi_probe import WIDE_ROI, auto_probe_roi, compute_crop_rect
from shared.validate import _wrap_text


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
    ns["TRANSLATE_PROVIDER"] = "llama"
    ns["TRANSLATE_EPISODE_CHUNK"] = 5
    ns["LLAMA_CHUNK"] = 5
    ns["TRANSLATE_CONTEXT_LINES"] = 2

    seen_calls = []

    def _fake_llama(lines, context_lines=None):
        seen_calls.append((list(lines), list(context_lines or [])))
        return [x.replace("台词", "Dialog ") for x in lines]

    ns["cf_translate"] = lambda lines, m=None, context_lines=None: _fake_llama(lines, context_lines=context_lines)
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
    ns["cf_translate"] = lambda lines, m=None, context_lines=None: None if lines == ["你好"] else ["Sampai jumpa"]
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


def test_funasr_splitting_guards_and_graceful_fallback(tmp_path):
    from shared.funasr_verify import _parse_funasr_result

    # 1. Token timestamps without sentence_info split on punctuation & pause >= 0.6s
    txt = "你好世界，这是测试！下一句"
    # 11 non-punct chars: 你好世界 这是测试 下一句
    ts = [
        [0, 200], [200, 400], [400, 600], [600, 800],  # 你好世界，
        [900, 1100], [1100, 1300], [1300, 1500], [1500, 1700],  # 这是测试！
        [2500, 2700], [2700, 2900], [2900, 3100],  # 下一句 (pause 0.8s)
    ]
    parsed = _parse_funasr_result([{"text": txt, "timestamp": ts}], max_chars=18)
    assert [p["text"] for p in parsed] == ["你好世界", "这是测试", "下一句"]
    assert parsed[0]["start"] == 0.0 and parsed[0]["end"] == 0.8

    # 2. Long sentence_info without token timestamps splits <= max_chars
    long_sent = "这是一个非常非常长的句子需要按照标点符号切分成适合竖屏阅读的短字幕"
    parsed_long = _parse_funasr_result(
        [{"text": long_sent, "sentence_info": [{"start": 0, "end": 6000, "text": long_sent}]}],
        max_chars=18,
    )
    assert len(parsed_long) >= 2
    assert all(len(p["text"]) <= 18 for p in parsed_long)

    # 3. Overlap + length-ratio guard & 1-char noise filter & 0.04s margin
    segs = [
        {"start": 1.0, "end": 3.0, "text_zh": "一二三四五六七八", "conf": 0.60, "track": "dialog"},
        {"start": 6.0, "end": 7.0, "text_zh": "正常台词", "conf": 0.95, "track": "dialog"},
    ]
    asr_mock = [
        {"start": 1.0, "end": 1.2, "text": "短"},  # overlap 0.2s < 45% of 2.0s -> must NOT replace!
        {"start": 3.5, "end": 4.2, "text": "啊"},  # 1-char non-dialog noise -> dropped
        {"start": 4.5, "end": 6.02, "text": "补充台词"},  # clamped to <= 5.96
    ]
    verified, stats = verify_episode_funasr(
        "dummy.mp4", segs, 8.0, asr_fn=lambda vp, hotwords="": asr_mock,
    )
    assert stats == {"verified": 0, "filled_gaps": 1}
    assert verified[0]["text_zh"] == "一二三四五六七八"
    assert verified[1]["text_zh"] == "补充台词" and verified[1]["end"] <= 5.96

    # 4. Graceful fallback in cell_05_whisper.py when FunASR fails to load
    per_ep = tmp_path / "per_ep"
    per_ep.mkdir()
    vid = tmp_path / "ep1.mp4"
    _make_vid(vid, size="160x120", dur="2")
    (per_ep / "ep1_ocr.json").write_text(json.dumps({"duration": 2.0, "segments": segs}), encoding="utf-8")
    ns_fa = {
        "__name__": "__main__",
        "EPISODES_DIR": str(tmp_path),
        "PER_EP_DIR": str(per_ep),
        "MAX_EPISODES": 5,
        "WHISPER_ENABLED": False,
        "ENABLE_FUNASR_VERIFY": True,
        "STAGE_TIMES": {},
        "list_episode_videos": lambda *_a, **_kw: [str(vid)],
        "_get_funasr_model": lambda: (_ for _ in ()).throw(RuntimeError("modelscope offline")),
    }
    _exec_cell("cell_05_whisper.py", ns_fa)
    assert json.loads((per_ep / "ep1_ocr.json").read_text(encoding="utf-8"))["segments"] == segs

    # 5. Long ASR segment spanning multiple gaps must NEVER be duplicated & adjacent OCR duplicate skipped
    from shared.funasr_verify import _is_adjacent_ocr_duplicate, _read_wav_pcm, _write_wav_slice
    segs_multi = [
        {"start": 2.0, "end": 3.0, "text_zh": "第一句对白", "conf": 0.95, "track": "dialog"},
        {"start": 5.0, "end": 6.0, "text_zh": "第二句对白", "conf": 0.95, "track": "dialog"},
    ]
    asr_span = [
        {"start": 0.2, "end": 8.0, "text": "跨越多个空隙的长句子不能重复"},
        {"start": 6.1, "end": 7.4, "text": "第二句对白"},  # repeats adjacent OCR
    ]
    out_m, stats_m = verify_episode_funasr("dummy.mp4", segs_multi, 9.0, asr_fn=lambda vp, hotwords="": asr_span)
    assert stats_m["filled_gaps"] == 0
    assert _is_adjacent_ocr_duplicate("第二句对白", 6.1, 7.4, segs_multi) is True

    # 6. WAV PCM slicing produces valid duration
    import wave as _wave
    src_wav = tmp_path / "src.wav"
    slice_wav = tmp_path / "slice.wav"
    with _wave.open(str(src_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * (16000 * 3))
    pcm, sr, sw, nc = _read_wav_pcm(str(src_wav))
    assert _write_wav_slice(str(slice_wav), pcm, sr, sw, nc, 0.5, 1.5) is True
    with _wave.open(str(slice_wav), "rb") as wf:
        assert wf.getnframes() == 16000


def test_funasr_v4_hotwords_vad_noise_and_asr_translate_tag(tmp_path, monkeypatch):
    from shared.funasr_verify import (
        build_funasr_hotwords,
        _is_valid_asr_segment,
        _extract_vad_speech_intervals,
    )

    # 1. Hotwords collect names + terms + characters[].zh, deduped & capped <=10 chars
    hw = build_funasr_hotwords({
        "names": {"顾修明": "Gu Xiuming", "沈星辞": "Shen Xingci", "EnglishOnly": "X"},
        "terms": {"无删减番外": "Uncut", "顾修明": "dup", "这是一段超过十个字的非常长的句子": "long"},
        "characters": [{"zh": "林薇", "name": "Lin Wei"}, {"zh": "顾修明"}],
    })
    assert hw == "顾修明 沈星辞 无删减番外 林薇"

    # 2. Noise & pronoun filter
    for bad_txt in ("我", "他", "这", "啦啦啦啦啦啦", "嘎嘎嘎之间", "嗯嗯嗯嗯"):
        assert _is_valid_asr_segment(bad_txt, 1.0) is False, bad_txt
    for good_txt in ("滚", "好", "哈哈哈真的吗", "顾修明来了"):
        assert _is_valid_asr_segment(good_txt, 1.0) is True, good_txt

    # 3. Explicit VAD interval parsing, merging <0.25s, padding 0.06s, dropping <0.30s, empty & fallback
    class _FakeVad:
        def __init__(self, out):
            self._out = out

        def generate(self, **_kw):
            if isinstance(self._out, Exception):
                raise self._out
            return self._out

    ivs = _extract_vad_speech_intervals(
        _FakeVad([{"value": [[1000, 2000], [2150, 3000], [5000, 5100]]}]),
        "dummy.wav",
        6.0,
    )
    assert ivs == [(0.94, 3.06)]  # first two merged (<0.25s gap) & padded 0.06s; third <0.30s dropped
    assert _extract_vad_speech_intervals(_FakeVad([{"value": []}]), "dummy.wav", 6.0) == []
    assert _extract_vad_speech_intervals(_FakeVad(RuntimeError("vad err")), "dummy.wav", 6.0) == [(0.0, 6.0)]

    # 4. System prompt contains [ASR] rules & costume-drama poetic safeguard
    from shared.drama_context import build_translate_system_prompt
    prompt = build_translate_system_prompt({"names": {"顾修明": "Gu Xiuming"}})
    assert "[ASR]" in prompt
    assert "kolosal" in prompt.lower()
    assert "无删减番外" in prompt

    # 5. cell_06_translate prefixes [ASR] only on funasr-gap, strips echoed [ASR], allows 1-vote drop for ASR
    ns = _load_cfg_ns(tmp_path)
    ns["MAX_EPISODES"] = 0
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_06_translate.py", ns)

    monkeypatch.setenv("CF_API_TOKEN", "cf-tok")
    monkeypatch.setenv("CF_ACCOUNT_ID", "cf-acc")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-tok")
    ns["CF_API_URL"] = "https://api.cloudflare.com/client/v4/accounts/cf-acc/ai/v1/chat/completions"
    ns["TRANSLATE_PROVIDER"] = "auto"
    ns["CF_MODELS"] = ["cf-test"]
    ns["GEMINI_MODELS"] = ["gem-test"]
    ns["TRANSLATE_CONTEXT_LINES"] = 0

    seen_gem = []
    def _fake_gem(lines, m=None, context_lines=None):
        seen_gem.append(list(lines))
        return [
            "[ASR] Terjemahan ASR bersih",  # echoed tag must be stripped
            "[ASR] [DROP]",                 # 1-vote drop for funasr-gap
            "Dialog OCR biasa",             # normal OCR
            "[DROP]",                       # OCR must NOT drop on 1 vote!
        ]

    ns["gemini_translate"] = _fake_gem
    ns["cf_translate"] = lambda lines, m=None, context_lines=None: ["Baris OCR selamat"]

    segs_mix = [
        {"start": 0.0, "end": 1.0, "text_zh": "语音补全一句", "track": "dialog", "source": "funasr-gap"},
        {"start": 1.2, "end": 2.2, "text_zh": "情话多说一点", "track": "dialog", "source": "funasr-gap"},
        {"start": 3.0, "end": 4.0, "text_zh": "正常硬字幕", "track": "dialog"},
        {"start": 4.2, "end": 5.2, "text_zh": "第二句硬字幕", "track": "dialog"},
    ]
    out_mix, failed_mix = ns["translate_segments"](segs_mix)
    assert not failed_mix
    assert seen_gem[0] == ["[ASR] 语音补全一句", "[ASR] 情话多说一点", "正常硬字幕", "第二句硬字幕"]
    assert out_mix[0]["text_id"] == "Terjemahan ASR bersih"
    assert out_mix[1].get("drop") is True
    assert out_mix[2]["text_id"] == "Dialog OCR biasa"
    assert out_mix[3]["text_id"] == "Baris OCR selamat" and not out_mix[3].get("drop")


def test_funasr_v5_short_token_timing_and_leak_filters():
    from shared.funasr_verify import _parse_funasr_result, _is_valid_asr_segment

    # 1. sentence_info with <=20 chars MUST still use token timestamps & split >=0.45s pauses
    short_sent = "你好呀，你来了"  # 6 CJK chars <= 20
    s_ts = [
        [1200, 1450], [1450, 1700], [1700, 1950],  # 你好呀
        [2700, 2900], [2900, 3150], [3150, 3400],  # 你来了 (0.75s pause)
    ]
    parsed = _parse_funasr_result(
        [{"text": short_sent, "sentence_info": [{"start": 0, "end": 8000, "text": short_sent, "timestamp": s_ts}]}],
        max_chars=20,
    )
    assert len(parsed) == 2
    assert parsed[0] == {"start": 1.2, "end": 1.95, "text": "你好呀"}
    assert parsed[1] == {"start": 2.7, "end": 3.4, "text": "你来了"}

    # 2. for_gap=True rejects 1-char, repeated 2-char, weak pairs, phrase-repeat hallucination, and bad 2-char durations
    for bad in ("是", "好", "我我", "我嗯", "一呀", "的，我", "还给我还给我还给我还给我"):
        assert _is_valid_asr_segment(bad, 1.0, for_gap=True) is False, bad
    assert _is_valid_asr_segment("给你", 0.45, for_gap=True) is False  # <0.55s 2-char
    assert _is_valid_asr_segment("灭口", 4.88, for_gap=True) is False  # >2.5s 2-char
    assert _is_valid_asr_segment("给你", 0.90, for_gap=True) is True
    assert _is_valid_asr_segment("不愧是书香门第", 2.8, for_gap=True) is True

    # 3. Latin device/UI bezel filter
    assert is_latin_ocr_noise("MacBook Pro") is True
    assert is_latin_ocr_noise("iPhone 15 Pro") is True
    assert is_latin_ocr_noise("Pride and Prejudice") is False


def test_funasr_fa_zh_alignment_splits_merged_utterance(tmp_path):
    from shared.funasr_verify import _align_funasr_timestamps, _parse_funasr_result

    txt_out = tmp_path / "fa_align.txt"
    seen_txt = []

    class _FakeFa:
        def generate(self, input=None, data_type=None, **_kw):
            wav_p, t_p = input
            seen_txt.append(Path(t_p).read_text(encoding="utf-8"))
            assert data_type == ("sound", "text")
            return [{
                "timestamp": [
                    [2000, 2300], [2300, 2600], [2600, 2900], [2900, 3200],  # 这个腰背
                    [11000, 11300], [11300, 11600], [11600, 11900], [11900, 12200], [12200, 12600],  # 哪来的声音
                ]
            }]

    text = "这个腰背，哪来的声音？"
    ts = _align_funasr_timestamps(_FakeFa(), "dummy.wav", text, str(txt_out))
    assert seen_txt == ["这个腰背哪来的声音\n"]
    assert ts is not None and len(ts) == 9

    parsed = _parse_funasr_result([{"text": text, "timestamp": ts}], max_chars=20, pause_split_s=0.45, clip_dur=13.6)
    assert len(parsed) == 2
    assert parsed[0] == {"start": 2.0, "end": 3.2, "text": "这个腰背"}
    assert parsed[1] == {"start": 11.0, "end": 12.6, "text": "哪来的声音"}

    class _BadFa:
        def generate(self, **_kw):
            raise RuntimeError("fa offline")

    assert _align_funasr_timestamps(_BadFa(), "dummy.wav", text, str(txt_out)) is None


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
    assert roi[1] >= 0.625, roi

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
    assert ns["LLAMA_CHUNK"] == 25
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


def test_v34_shift_guard_spike_healer_and_noise_filters(tmp_path, monkeypatch):
    for noisy in ("62093872", "144444444444444441", "A·8880", "B-1234"):
        assert is_latin_ocr_noise(noisy) is True, noisy
    for valid_lat in ("2025 01", "100 USD", "ALSURR 120.", "Hello world"):
        assert is_latin_ocr_noise(valid_lat) is False, valid_lat

    frames = [
        [{"text": "厉家不是顶级豪门吗", "bbox": [0.2009, 0.6479, 0.7944, 0.6906], "kind": "horiz", "conf": 0.9985}],
        [{"text": "厉家不是顶级豪门吗 个月0号窗", "bbox": [0.2009, 0.6198, 0.9565, 0.6906], "kind": "horiz", "conf": 0.8572}],
        [{"text": "厉家不是顶级豪门吗", "bbox": [0.2019, 0.6490, 0.7935, 0.6896], "kind": "horiz", "conf": 0.9995}],
    ]
    segs = track_chunk_clusters_v3(frames, 107.2, 1.2, fps=2.5, min_dur=0.35, fuzzy_min=0.85)
    assert len(segs) == 1
    assert segs[0]["start"] == 107.2 and segs[0]["end"] == 108.4
    assert segs[0]["text_zh"] == "厉家不是顶级豪门吗"
    assert segs[0]["bbox"] == [0.2009, 0.6479, 0.7944, 0.6906]

    healed = heal_ocr_spike_sandwiches([
        {"start": 107.2, "end": 107.6, "text_zh": "厉家不是顶级豪门吗", "bbox": [0.2009, 0.6479, 0.7944, 0.6906], "conf": 0.9985, "track": "dialog"},
        {"start": 107.6, "end": 108.0, "text_zh": "厉家不是顶级豪门吗 个月0号窗", "bbox": [0.2009, 0.6198, 0.9565, 0.6906], "conf": 0.8572, "track": "dialog"},
        {"start": 108.0, "end": 108.4, "text_zh": "厉家不是顶级豪门吗", "bbox": [0.2019, 0.6490, 0.7935, 0.6896], "conf": 0.9995, "track": "dialog"},
    ])
    assert len(healed) == 1 and healed[0]["text_zh"] == "厉家不是顶级豪门吗"

    assert detect_batch_alignment_shift(
        ["最后将原主害到", "身败名裂", "林荞", "怎么这么评价宁心儿"],
        ["Pada akhirnya membuat nyonya hancur", "Lin Qiao", "Bagaimana bisa menilai Ning Xiner begitu?", "Senior"],
        glossary_names={"宁心儿": "Ning Xiner", "林荞": "Lin Qiao"},
    ) is not None
    assert detect_batch_alignment_shift(
        ["镶嵌了几百颗的钻石", "也就值个五六百万吧", "厉害"],
        ["Jadi harganya sekitar lima atau enam juta", "Luar biasa", "Jadi harganya sekitar lima atau enam juta"],
    ) is not None
    assert detect_batch_alignment_shift(
        ["嗯", "他是我老公", "明天去医院检查"],
        ["Sebenarnya hari ini dia sudah berjanji akan datang menemuiku di rumah sakit", "Dia suamiku", "Besok periksa ke rumah sakit"],
    ) is not None
    assert detect_batch_alignment_shift(
        ["林荞来了", "小心走路摔跤", "小心走路摔跤"],
        ["Lin Qiao datang", "Hati-hati jangan sampai terjatuh", "Hati-hati jangan sampai terjatuh"],
        glossary_names={"林荞": "Lin Qiao"},
    ) is None

    ns = _load_cfg_ns(tmp_path)
    ns["MAX_EPISODES"] = 0
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_04_ocr.py", ns)
    _exec_cell("cell_06_translate.py", ns)

    class _FakeSess:
        def __init__(self, provs):
            self._provs = provs
        def get_providers(self):
            return self._provs

    v3_engine = SimpleNamespace(
        text_detector=SimpleNamespace(session=SimpleNamespace(infer=_FakeSess(["CUDAExecutionProvider"]))),
        text_recognizer=SimpleNamespace(session=SimpleNamespace(infer=_FakeSess(["CUDAExecutionProvider", "CPUExecutionProvider"]))),
    )
    assert ns["_inspect_rapidocr_providers"](v3_engine) == (
        ["CUDAExecutionProvider"],
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    monkeypatch.setenv("CF_API_TOKEN", "cf-tok")
    monkeypatch.setenv("CF_ACCOUNT_ID", "cf-acc")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-tok")
    ns["CF_API_URL"] = "https://api.cloudflare.com/client/v4/accounts/cf-acc/ai/v1/chat/completions"
    ns["TRANSLATE_EPISODE_CHUNK"] = 10
    ns["LLAMA_CHUNK"] = 10
    ns["TRANSLATE_BISECT_MIN"] = 10
    ns["GLOSSARY_NAMES"] = {"林荞": "Lin Qiao", "宁心儿": "Ning Xiner"}

    def _shifted_llama(lines, context_lines=None):
        return ["Lin Qiao", "Ning Xiner datang", "Tunggu sebentar", "Tunggu sebentar"]

    def _aligned_gemini(lines, model, context_lines=None):
        mapping = {
            "第一句": "Kalimat pertama",
            "林荞": "Lin Qiao",
            "宁心儿来了": "Ning Xiner datang",
            "等一下": "Tunggu sebentar",
        }
        return [mapping[x] for x in lines]

    ns["cf_translate"] = lambda lines, m=None, context_lines=None: _shifted_llama(lines, context_lines=context_lines)
    ns["gemini_translate"] = _aligned_gemini
    ns["tiprouter_translate"] = lambda *a, **kw: None
    segs_in = [
        {"start": 0.0, "end": 1.0, "text_zh": "第一句", "track": "dialog"},
        {"start": 1.2, "end": 2.0, "text_zh": "林荞", "track": "dialog"},
        {"start": 2.2, "end": 3.2, "text_zh": "宁心儿来了", "track": "dialog"},
        {"start": 3.4, "end": 4.2, "text_zh": "等一下", "track": "dialog"},
    ]
    out_segs, failed = ns["translate_segments"](segs_in)
    assert not failed
    assert [s["text_id"] for s in out_segs] == ["Kalimat pertama", "Lin Qiao", "Ning Xiner datang", "Tunggu sebentar"]


def test_v34_real_drama_regressions(tmp_path):
    # 1. Outlier-only merge normalization in cell_09_merge_vid.py
    hard_dir = tmp_path / "hard"
    work_dir = tmp_path / "work"
    merged_dir = tmp_path / "merged"
    hard_dir.mkdir()
    work_dir.mkdir()
    merged_dir.mkdir()

    v1 = hard_dir / "001_id_hardsub.mp4"
    v2 = hard_dir / "002_id_hardsub.mp4"
    v3 = hard_dir / "003_id_hardsub.mp4"
    for vp, fps_val in ((v1, 24), (v2, 30), (v3, 24)):
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"testsrc=size=320x240:rate={fps_val}",
             "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "1",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(vp)],
            check=True,
        )
    m_logs = []
    ns_m = {
        "__name__": "__main__",
        "HARDSUB_EP_DIR": str(hard_dir),
        "WORK_DIR": str(work_dir),
        "MERGED_DIR": str(merged_dir),
        "MAX_EPISODES": 10,
        "dlog": m_logs.append,
    }
    _exec_cell("cell_09_merge_vid.py", ns_m)
    out_mp4 = merged_dir / "merged_all_episodes_id_hardsub.mp4"
    assert out_mp4.exists() and out_mp4.stat().st_size > 0
    assert any("normalisasi 1 outlier" in ln for ln in m_logs), m_logs
    assert (work_dir / "merge_norm" / "002_id_hardsub.mp4").exists()
    assert not (work_dir / "merge_norm" / "001_id_hardsub.mp4").exists()
    out_streams = ns_m["probe_streams"](str(out_mp4))
    v_out = next(s for s in out_streams if s.get("codec_type") == "video")
    assert v_out["codec_name"] == "h264" and v_out["r_frame_rate"] == "24/1"

    # 2. Shift detector on real Angin Laut Ep 040, Menikah-Lagi Ep 069 & Ep 034 vs valid Ep 048
    assert detect_batch_alignment_shift(
        ["首先得是个", "真正的男人", "他负责任", "正直", "要我自惭形秽"],
        ["Pertama-tama, dia harus seorang pria sejati", "Pria yang bertanggung jawab", "Jujur", "Sampai aku merasa tidak berdaya", "Memiliki rasa tanggung jawab"],
    ) is not None
    assert detect_batch_alignment_shift(
        ["就在", "孩子的满月宴上", "到时候", "我要让"],
        ["Di pesta perayaan sebulan anak", "Nanti", "Aku ingin membuat", "Seluruh kota tahu"],
    ) is not None
    assert detect_batch_alignment_shift(
        ["不是更方便办事吗", "对哦", "我们走"],
        ["Benar juga", "Aku tidak terpikir soal ini", "Ayo pergi"],
    ) is not None
    assert detect_batch_alignment_shift(
        ["还生了两个孩子", "妈妈妈妈", "你就答应爸爸吧"],
        ["Juga punya dua anak", "Ibu, Ibu", "Tolong setujui Ayah"],
    ) is None
    assert detect_batch_alignment_shift(
        ["我女儿说得没错", "明明是你儿子", "别说了"],
        ["Anakku benar", "Jelas anakmu", "Sudahlah"],
    ) is None

    # 3. LLM meta-refusal regex
    for bad_meta in (
        "(tidak jelas, mungkin singkatan atau kode)",
        "(tidak jelas, mungkin ada kesalahan penulisan)",
        "(tidak diterjemahkan karena terdapat\nkarakter acak)",
        "Tidak ada terjemahan karena input tidak\nlengkap atau rusak.",
        "(tidak ada terjemahan karena sama dengan baris sebelumnya)",
    ):
        assert is_llm_meta_comment(bad_meta) is True, bad_meta
    for ok_id in ("Tidak jelas", "Maaf, Tuan Lu"):
        assert is_llm_meta_comment(ok_id) is False, ok_id

    # 4. classify_episode_tracks: max_h drop outro & early non-ZH drop
    segs_cls = [
        {"start": 0.0, "end": 1.2, "text_zh": "我的妻子", "bbox": [0.32, 0.66, 0.68, 0.706], "conf": 0.999},
        {"start": 1.3, "end": 2.1, "text_zh": "你在哪里", "bbox": [0.32, 0.66, 0.68, 0.706], "conf": 0.999},
        {"start": 2.2, "end": 3.0, "text_zh": "我回来了", "bbox": [0.32, 0.66, 0.68, 0.706], "conf": 0.999},
        {"start": 3.2, "end": 4.2, "text_zh": "一切", "bbox": [0.40, 0.625, 0.60, 0.730], "conf": 0.988},
        {"start": 4.4, "end": 4.8, "text_zh": "Y", "bbox": [0.45, 0.66, 0.55, 0.706], "conf": 0.90},
        {"start": 5.0, "end": 5.4, "text_zh": "7", "bbox": [0.45, 0.66, 0.55, 0.706], "conf": 0.90},
        {"start": 5.6, "end": 6.0, "text_zh": "V", "bbox": [0.45, 0.66, 0.55, 0.706], "conf": 0.90},
        {"start": 6.2, "end": 7.2, "text_zh": "水仕", "bbox": [0.25, 0.625, 0.55, 0.7474], "conf": 0.754},
        {"start": 7.4, "end": 7.8, "text_zh": "小A", "bbox": [0.30, 0.63, 0.70, 0.7628], "conf": 0.653},
    ]
    kept_cls, info_cls = classify_episode_tracks(segs_cls, multi_subtitle=False, namecard_mode="drop")
    assert [s["text_zh"] for s in kept_cls] == ["我的妻子", "你在哪里", "我回来了", "一切"]
    assert info_cls["dropped_bg"] == 5

    # 5. Horizontal gap split in cluster_frame_detections
    roi_n = (0.04, 0.65, 0.96, 0.80)
    cw, ch = 1000, 300
    def _q(x0, y0, x1, y1):
        px0 = (x0 - roi_n[0]) / (roi_n[2] - roi_n[0]) * cw
        px1 = (x1 - roi_n[0]) / (roi_n[2] - roi_n[0]) * cw
        py0 = (y0 - roi_n[1]) / (roi_n[3] - roi_n[1]) * ch
        py1 = (y1 - roi_n[1]) / (roi_n[3] - roi_n[1]) * ch
        return [[px0, py0], [px1, py0], [px1, py1], [px0, py1]]

    cl_hgap = cluster_frame_detections(
        ["弦姐坐这", "5.11"], [0.99, 0.85],
        [_q(0.35, 0.70, 0.65, 0.745), _q(0.75, 0.70, 0.85, 0.745)],
        1, cw, ch, roi_n,
    )
    assert [c["text"] for c in cl_hgap] == ["弦姐坐这", "5.11"]

    # 6. clean_dialog_ocr_text stripping plates, badges, serials
    assert clean_dialog_ocr_text("我 X05116") == "我"
    assert clean_dialog_ocr_text("争奇斗艳呢 1684696") == "争奇斗艳呢"
    assert clean_dialog_ocr_text("弦姐坐这 5.11 TACTIOAL SERES") == "弦姐坐这"
    assert clean_dialog_ocr_text("参加班会港A15826") == "参加班会"
    assert clean_dialog_ocr_text("立刻去救治伤员 F123967") == "立刻去救治伤员"

    # 7. is_latin_ocr_noise improvements & preservation
    for noisy_lat in ("HAN-WD", "6ZVT153", "WwwSA", "29 00000", "Jaáh RtesSun", "TES DEPARTI 04 APR-1 03 APR20 Exprr O"):
        assert is_latin_ocr_noise(noisy_lat) is True, noisy_lat
    for keep_lat in ("ALSURR 120.", "2025 01", "100 USD", "Hello world", "Perfect"):
        assert is_latin_ocr_noise(keep_lat) is False, keep_lat

    # 8. merge_auto_glossary does not contradict existing names
    ctx_p = tmp_path / "drama_context.yaml"
    ctx_p.write_text(yaml.safe_dump({"locked": False, "names": {"李大爷": "Kakek Li"}, "terms": {}}), encoding="utf-8")
    upd, _ = merge_auto_glossary(str(ctx_p), {"names": {}, "terms": {"李大爷": "Paman Li", "陆总": "Direktur Lu"}})
    assert upd["names"]["李大爷"] == "Kakek Li"
    assert "李大爷" not in upd["terms"]
    assert upd["terms"]["陆总"] == "Direktur Lu"

    # 9. Balanced 2-line _wrap_text & idempotency
    wrapped = _wrap_text("Aku sudah masuk ke pulau terpencil sejak lama", 42)
    assert wrapped == ["Aku sudah masuk ke pulau", "terpencil sejak lama"]
    assert _wrap_text("\n".join(wrapped), 42) == wrapped

    # 10. _inspect_rapidocr_providers on nested RapidOCR 3.x object
    ns_ocr = _load_cfg_ns(tmp_path)
    ns_ocr["MAX_EPISODES"] = 0
    ns_ocr["AUTO_PROBE_ROI"] = False
    _exec_cell("cell_01b_validate.py", ns_ocr)
    _exec_cell("cell_04_ocr.py", ns_ocr)

    class _FakeSess:
        def __init__(self, provs):
            self._provs = provs
        def get_providers(self):
            return self._provs

    nested_engine = SimpleNamespace(
        det=SimpleNamespace(predictor=SimpleNamespace(ort_session=_FakeSess(["CUDAExecutionProvider"]))),
        rec=SimpleNamespace(predictor=SimpleNamespace(ort_session=_FakeSess(["CUDAExecutionProvider", "CPUExecutionProvider"]))),
    )
    assert ns_ocr["_inspect_rapidocr_providers"](nested_engine) == (
        ["CUDAExecutionProvider"],
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )


def test_v35_metadata_provider_retry_and_antipinyin(tmp_path, monkeypatch):
    # 1. JSON + TXT metadata parsing and non-duplicate merge with screenshot
    meta_dir = tmp_path / "drama_meta"
    meta_dir.mkdir()
    out_meta = tmp_path / "out_meta"
    out_meta.mkdir()

    json_p = meta_dir / "drama_info.json"
    json_p.write_text(json.dumps({
        "id": "7477420292994763801",
        "title": "再婚关系",
        "intro": "结婚五年，沈南乔决定离婚并嫁给陆寒舟。",
        "tags": ["爱情", "都市爱情"],
        "episodeCount": 2,
        "cast": [],
        "episodes": [
            {"index": 1, "videoId": "ep01_id", "duration": 100},
            {"index": 2, "videoId": "ep02_id", "duration": 95},
        ],
    }, ensure_ascii=False), encoding="utf-8")

    txt_p = meta_dir / "detail.txt"
    txt_p.write_text(
        "剧名：再婚关系\n"
        "剧的标签：爱情 / 先婚后爱 / 现代\n"
        "总集数：2\n\n"
        "【剧情简介】\n"
        "结婚五年，沈南乔倾尽娘家资源助丈夫公司上市，果断离婚转身嫁给港城陆寒舟。\n\n"
        "【演员资料】\n\n"
        "1. 姚慧\n"
        "本剧饰演：沈南乔\n"
        "演员简介：姚慧，2002年出生，中国内地女演员。\n\n"
        "2. 张旋\n"
        "本剧饰演：陆寒舟\n"
        "演员简介：张旋，中国内地影视剧男演员。\n",
        encoding="utf-8",
    )

    from PIL import Image
    img_p = meta_dir / "detail.jpg"
    Image.new("RGB", (64, 64), (10, 20, 30)).save(img_p)

    pj = parse_drama_json(str(json_p))
    pt = parse_drama_txt(str(txt_p))
    assert pj["episode_count"] == 2 and pj["episode_ids"] == ["ep01_id", "ep02_id"]
    assert [(c["zh"], c["gender"]) for c in pt["characters"]] == [("沈南乔", "female"), ("陆寒舟", "male")]

    seen_prompts = []
    def _fake_llm(prompt):
        seen_prompts.append(prompt)
        return json.dumps({
            "title_zh": "再婚关系",
            "title_id": "Hubungan Pernikahan Kedua",
            "synopsis": "Shen Nanqiao bercerai dan menikah dengan Lu Hanzhou.",
            "names": {"沈南乔": "Shen Nanqiao", "陆寒舟": "Lu Hanzhou"},
            "overrides": {},
            "characters": [
                {"name": "Shen Nanqiao", "zh": "沈南乔", "aliases": [], "gender": "unknown", "note": "Tokoh utama"}
            ],
            "terms": {"陆总": "Direktur Lu"},
            "role_words": ["董事长"],
            "translation_style": "aku/kamu modern",
        }, ensure_ascii=False)

    ctx, _ = load_or_build_drama_context(
        str(meta_dir), str(out_meta),
        ocr_fn=lambda p: "OCR tambahan",
        text_llm_fn=_fake_llm,
        auto_extract=True,
    )
    assert len(seen_prompts) == 1
    assert "再婚关系" in seen_prompts[0] and "OCR tambahan" in seen_prompts[0]
    assert ctx["title_id"] == "Hubungan Pernikahan Kedua"
    assert ctx["expected_episode_count"] == 2
    assert ctx["episode_ids"] == ["ep01_id", "ep02_id"]
    zh_chars = [c["zh"] for c in ctx["characters"]]
    assert zh_chars.count("沈南乔") == 1 and "陆寒舟" in zh_chars
    ch_map = {c["zh"]: c for c in ctx["characters"]}
    assert ch_map["沈南乔"]["gender"] == "female" and ch_map["陆寒舟"]["gender"] == "male"

    # 2. Anti-Pinyin & generic noun filtering in merge_auto_glossary
    ctx_file = out_meta / "drama_context.yaml"
    upd, _ = merge_auto_glossary(str(ctx_file), {
        "names": {"经理": "Jingli", "阿妈": "A Ma", "知意": "Zhi Yi"},
        "terms": {
            "嫌疑人": "Xianyiren",
            "老公": "Laogong",
            "大明星": "Da Mingxing",
            "霍氏": "Huo Shi",
            "霍太太": "Nyonya Huo",
            "陆总": "Direktur Lu",
        },
    })
    for bad_nm in ("经理", "阿妈"):
        assert bad_nm not in upd["names"], bad_nm
    assert upd["names"]["知意"] == "Zhi Yi"
    for bad_t in ("嫌疑人", "老公", "大明星", "霍氏"):
        assert bad_t not in upd["terms"], bad_t
    assert upd["terms"]["霍太太"] == "Nyonya Huo"
    assert upd["terms"]["陆总"] == "Direktur Lu"

    # 3. TRANSLATE_PROVIDER modes & TIPROUTER_ENABLED=False default
    ns = _load_cfg_ns(tmp_path)
    assert ns["TRANSLATE_PROVIDER"] == "auto"
    assert ns["TIPROUTER_ENABLED"] is False
    assert ns["GEMINI_MODELS"] == [
        "gemini-3.1-flash-lite",
        "gemini-flash-lite-latest",
        "gemini-3.5-flash-lite",
        "gemini-3-flash-preview",
        "gemini-3.8-flash",
    ]
    assert ns["CF_MODELS"] == [
        "@cf/aisingapore/gemma-sea-lion-v4-27b-it",
        "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
    ]
    ns["MAX_EPISODES"] = 0
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_06_translate.py", ns)

    monkeypatch.setenv("CF_API_TOKEN", "cf-tok")
    monkeypatch.setenv("CF_ACCOUNT_ID", "cf-acc")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-tok")
    monkeypatch.setenv("TIPROUTER_API_KEY", "tip-tok")
    ns["CF_API_URL"] = "https://api.cloudflare.com/client/v4/accounts/cf-acc/ai/v1/chat/completions"

    calls_mode = []
    ns["cf_translate"] = lambda lines, m=None, context_lines=None: (calls_mode.append(m), ["Halo" for _ in lines])[1]
    ns["gemini_translate"] = lambda lines, m, context_lines=None: (calls_mode.append(m), ["Halo" for _ in lines] if m == ns["GEMINI_MODELS"][0] else None)[1]
    ns["tiprouter_translate"] = lambda lines, m, context_lines=None: (calls_mode.append("step"), ["Halo" for _ in lines])[1]

    ns["TRANSLATE_PROVIDER"] = "gemini"
    out_g, fail_g = ns["translate_segments"]([{"start": 0.0, "end": 1.0, "text_zh": "你好", "track": "dialog"}])
    assert not fail_g and calls_mode == [ns["GEMINI_MODELS"][0]]

    calls_mode.clear()
    ns["TRANSLATE_PROVIDER"] = "cloudflare"
    out_cf, fail_cf = ns["translate_segments"]([{"start": 0.0, "end": 1.0, "text_zh": "你好", "track": "dialog"}])
    assert not fail_cf and calls_mode == [ns["CF_MODELS"][0]]

    calls_mode.clear()
    ns["TRANSLATE_PROVIDER"] = "llama"
    ns["cf_translate"] = lambda lines, m=None, context_lines=None: (
        calls_mode.append(m),
        ["Halo" for _ in lines] if m == ns["CF_MODELS"][1] else None,
    )[1]
    out_l, fail_l = ns["translate_segments"]([{"start": 0.0, "end": 1.0, "text_zh": "你好", "track": "dialog"}])
    assert not fail_l and calls_mode == list(ns["CF_MODELS"])

    calls_mode.clear()
    ns["TRANSLATE_PROVIDER"] = "auto"
    ns["gemini_translate"] = lambda lines, m, context_lines=None: (calls_mode.append(m), None)[1]
    out_a, fail_a = ns["translate_segments"]([{"start": 0.0, "end": 1.0, "text_zh": "你好", "track": "dialog"}])
    assert not fail_a and calls_mode == list(ns["GEMINI_MODELS"]) + list(ns["CF_MODELS"])

    # 4 & 5. Stale *_review.json cleanup + failed-only Retry cell
    ep1 = Path(ns["EPISODES_DIR"]) / "ep1.mp4"
    ep2 = Path(ns["EPISODES_DIR"]) / "ep2.mp4"
    ep3 = Path(ns["EPISODES_DIR"]) / "ep3.mp4"
    for ep in (ep1, ep2, ep3):
        ep.write_bytes(b"0")

    pe = Path(ns["PER_EP_DIR"])
    hd = Path(ns["HARDSUB_EP_DIR"])
    # ep1: complete (OCR + ID SRT + hardsub)
    (pe / "ep1_ocr.json").write_text(json.dumps({
        "episode": "ep1", "segments": [{"start": 0.0, "end": 1.0, "text_zh": "你好", "text_id": "Halo", "track": "dialog"}],
    }), encoding="utf-8")
    (pe / "ep1_id.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nHalo\n\n", encoding="utf-8")
    (hd / "ep1_id_hardsub.mp4").write_bytes(b"vid")
    # ep2: failed translate (has _review.json & missing text_id)
    (pe / "ep2_ocr.json").write_text(json.dumps({
        "episode": "ep2", "segments": [{"start": 0.0, "end": 1.0, "text_zh": "再见", "track": "dialog"}],
    }), encoding="utf-8")
    (pe / "ep2_review.json").write_text(json.dumps({"episode": "ep2", "failed": [{"text_zh": "再见"}]}), encoding="utf-8")
    # ep3: missing OCR completely

    _exec_cell("cell_07b_retry_failed.py", ns)
    ns["OUTPUT_FORMAT"] = "hardsub"
    plan0 = ns["find_failed_episodes"]([str(ep1), str(ep2), str(ep3)], str(pe), str(hd))
    assert plan0["ocr"] == [str(ep3)]
    assert plan0["translate"] == [str(ep2)]
    assert plan0["render"] == []

    retried_calls = {"ocr": [], "tr": [], "rn": []}
    def _mock_ocr_ep(vp, i=1, t=1):
        retried_calls["ocr"].append(Path(vp).stem)
        (pe / f"{Path(vp).stem}_ocr.json").write_text(json.dumps({
            "episode": Path(vp).stem,
            "segments": [{"start": 0.0, "end": 1.0, "text_zh": "谢谢", "track": "dialog"}],
        }), encoding="utf-8")
        return [], 1.0, 1080, 1920

    ns["ocr_episode"] = _mock_ocr_ep
    orig_tr_ep = ns["translate_episode"]
    def _wrap_tr_ep(vp, i=1, t=1):
        retried_calls["tr"].append(Path(vp).stem)
        return orig_tr_ep(vp, i, t)
    ns["translate_episode"] = _wrap_tr_ep
    ns["render_episode"] = lambda vp, i=1, t=1: (
        retried_calls["rn"].append(Path(vp).stem),
        (hd / f"{Path(vp).stem}_id_hardsub.mp4").write_bytes(b"vid"),
        ("hevc_nvenc", 0.5),
    )[2]

    ns["_DOWN_UNTIL"]["gemini-3.1-flash-lite"] = 10**12
    ns["TRANSLATE_PROVIDER"] = "cloudflare"
    summary = ns["run_retry_failed"]([str(ep1), str(ep2), str(ep3)])
    assert ns["_DOWN_UNTIL"] == {}
    assert retried_calls["ocr"] == ["ep3"]
    assert retried_calls["tr"] == ["ep2", "ep3"]
    assert set(retried_calls["rn"]) == {"ep2", "ep3"}
    assert "ep1" not in retried_calls["ocr"] + retried_calls["tr"] + retried_calls["rn"]
    assert not (pe / "ep2_review.json").exists()
    assert summary == {
        "ocr": 1, "translate": 2, "render": 2,
        "remaining_ocr": 0, "remaining_translate": 0, "remaining_render": 0,
    }

    # 6. Split-clause name_shift allowed on D-M split, real shifts still rejected
    assert detect_batch_alignment_shift(
        ["就是陆寒舟的", "亡妻了吧", "真可怜"],
        ["Itu milik Lu Hanzhou", "Istri mendiangnya, kan?", "Kasihan sekali"],
        glossary_names={"陆寒舟": "Lu Hanzhou"},
    ) is None  # backward d=-1 is NOT split; wait: check d=+1 direction below!
    assert detect_batch_alignment_shift(
        ["就是陆寒舟的", "亡妻了吧", "真可怜"],
        ["Itu milik", "Mendiang istri Lu Hanzhou, kan?", "Kasihan sekali"],
        glossary_names={"陆寒舟": "Lu Hanzhou"},
    ) is None
    assert detect_batch_alignment_shift(
        ["今天是我和心蕊", "新幼儿园的家长班会", "走吧"],
        ["Hari ini adalah", "Rapat orang tua TK baru aku dan Xin Rui", "Ayo pergi"],
        glossary_names={"心蕊": "Xin Rui"},
    ) is None
    assert detect_batch_alignment_shift(
        ["把沈南乔之前画的", "那些画给找出来", "快去"],
        ["Cari lukisan yang dulu", "Digambar Shen Nanqiao", "Cepat pergi"],
        glossary_names={"沈南乔": "Shen Nanqiao"},
    ) is None
    assert detect_batch_alignment_shift(
        ["沈南乔来了。", "快点走吧", "陆寒舟呢"],
        ["Cepat pergi", "Shen Nanqiao datang", "Mana Lu Hanzhou"],
        glossary_names={"沈南乔": "Shen Nanqiao"},
    ) is not None

    # 7. Remaining 3 noise patterns
    for n3 in ("Ee 2025-10-26", "MISH a8sn8", "PQRS TUV WXYZ 中"):
        assert is_latin_ocr_noise(n3) is True, n3
    kept_p, info_p = classify_episode_tracks([
        {"start": 0.0, "end": 1.0, "text_zh": "PQRS TUV WXYZ 中", "bbox": [0.3, 0.66, 0.7, 0.71], "conf": 0.9},
        {"start": 1.2, "end": 2.4, "text_zh": "你好吗", "bbox": [0.3, 0.66, 0.7, 0.71], "conf": 0.99},
        {"start": 2.6, "end": 3.8, "text_zh": "我很好", "bbox": [0.3, 0.66, 0.7, 0.71], "conf": 0.99},
    ], multi_subtitle=False, namecard_mode="drop")
    assert [s["text_zh"] for s in kept_p] == ["你好吗", "我很好"]
    assert info_p["dropped_bg"] == 1


def test_v35_render_parallel_hwaccel_keypad_and_log_rotate(tmp_path, monkeypatch):
    from shared.multisub import _is_phone_ui_noise, classify_episode_tracks

    # 1. Keypad OCR typo & empty segment filtering
    assert _is_phone_ui_noise("符 PORS 123") is True
    assert _is_phone_ui_noise("zi 符 123") is True
    assert _is_phone_ui_noise("符号123号房间") is False
    assert _is_phone_ui_noise("你好") is False

    kept, info = classify_episode_tracks([
        {"start": 0.0, "end": 1.0, "text_zh": "   ", "bbox": [0.3, 0.66, 0.7, 0.71], "conf": 0.99},
        {"start": 1.2, "end": 2.4, "text_zh": "你好", "bbox": [0.3, 0.66, 0.7, 0.71], "conf": 0.99},
        {"start": 2.6, "end": 3.8, "text_zh": "再见", "bbox": [0.3, 0.66, 0.7, 0.71], "conf": 0.99},
    ], multi_subtitle=False, namecard_mode="drop")
    assert [s["text_zh"] for s in kept] == ["你好", "再见"]
    assert info["dropped_bg"] == 1

    # 2. Auto-rotate log-colab.txt when BASE_OUT_DIR changes between drama configs
    import sys
    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    out_a.mkdir()
    out_b.mkdir()
    ns = _load_cfg_ns(tmp_path)
    ns["BASE_OUT_DIR"] = str(out_a)
    orig_out, orig_err = sys.stdout, sys.stderr
    try:
        _exec_cell("cell_01c_debug_log.py", ns)
        assert (out_a / "log-colab.txt").exists()
        ns["BASE_OUT_DIR"] = str(out_b)
        ns["_sync_debug_log_dir"]()
        print("MARKER_B_ONLY", flush=True)
        ns["stop_debug_log"]()
    finally:
        sys.stdout, sys.stderr = orig_out, orig_err
    assert "MARKER_B_ONLY" in (out_b / "log-colab.txt").read_text(encoding="utf-8")
    assert "MARKER_B_ONLY" not in (out_a / "log-colab.txt").read_text(encoding="utf-8")

    # 3. Parallel RENDER_WORKERS=2 + single probe per episode in cell_07_render.py
    ns_r = _load_cfg_ns(tmp_path)
    ns_r["MAX_EPISODES"] = 0
    ns_r["OUTPUT_FORMAT"] = "hardsub"
    ns_r["RENDER_WORKERS"] = 2
    ns_r["NVENC_PRESET"] = "p3"
    ns_r["NVENC_HWACCEL"] = True
    _exec_cell("cell_01b_validate.py", ns_r)
    _exec_cell("cell_07_render.py", ns_r)
    ep_paths = []
    for ep in ("ep1", "ep2", "ep3"):
        vp = Path(ns_r["EPISODES_DIR"]) / f"{ep}.mp4"
        vp.write_bytes(b"v")
        ep_paths.append(str(vp))
        (Path(ns_r["PER_EP_DIR"]) / f"{ep}_ocr.json").write_text(json.dumps({
            "episode": ep,
            "segments": [{"start": 0.1, "end": 0.9, "text_zh": "你好", "text_id": "Halo", "track": "dialog"}],
        }), encoding="utf-8")

    probe_calls = []
    seen_cmds = []
    ns_r["has_nvenc"] = lambda: True
    ns_r["probe"] = lambda p: (probe_calls.append(Path(p).name), (1.0, 640, 360))[1]
    ns_r["source_bitrate"] = lambda p: 800_000
    ns_r["run_ffmpeg"] = lambda cmd, dur, tag, bar=None, stem="": (
        seen_cmds.append(cmd),
        Path(cmd[-1]).write_bytes(b"mp4"),
        (0, "", 0.1),
    )[2]
    ns_r["render_episodes"](ep_paths)
    assert len(probe_calls) == 3
    assert len(seen_cmds) == 3
    assert all("-hwaccel" in c and "cuda" in c and "-preset" in c and "p3" in c for c in seen_cmds)
    assert all((Path(ns_r["HARDSUB_EP_DIR"]) / f"{ep}_id_hardsub.mp4").exists() for ep in ("ep1", "ep2", "ep3"))


def test_v35_interactive_roi_helpers_and_manual_lock(tmp_path, monkeypatch):
    import io
    from PIL import Image
    from shared.roi_probe import (
        render_roi_preview_bytes,
        save_roi_to_context,
        suggest_calibration_timestamps,
        unlock_and_reprobe_roi,
    )

    assert suggest_calibration_timestamps(0.8) == [0.4]
    ts_list = suggest_calibration_timestamps(100.0, n=5)
    assert ts_list == [8.0, 29.0, 50.0, 71.0, 92.0]

    vid = tmp_path / "ep_calib.mp4"
    _make_vid(vid, size="360x640", dur="3")
    out_dir = tmp_path / "out_calib"
    out_dir.mkdir()

    # 1. Extract and render preview JPEG, then re-render from cached_rgb without ffmpeg
    jpg1, rgb = render_roi_preview_bytes(str(vid), 1.0, 360, 640, (0.04, 0.58, 0.96, 0.80), max_w=240)
    assert jpg1 and rgb is not None and rgb.shape == (640, 360, 3)
    with Image.open(io.BytesIO(jpg1)) as im:
        assert im.size == (240, 427)

    monkeypatch.setattr("shared.roi_probe._extract_frame_rgb", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should use cached_rgb")))
    jpg2, rgb2 = render_roi_preview_bytes(str(vid), 1.0, 360, 640, (0.04, 0.60, 0.96, 0.85), max_w=240, cached_rgb=rgb)
    assert jpg2 and jpg2 != jpg1 and rgb2 is rgb
    monkeypatch.undo()

    # 2. Validation + save_roi_to_context + lock respected by auto_probe_roi
    with pytest.raises(ValueError, match="ROI tidak valid"):
        save_roi_to_context(str(out_dir), (0.8, 0.5, 0.4, 0.9))
    with pytest.raises(ValueError, match="ROI tidak valid"):
        save_roi_to_context(str(out_dir), (0.0, 0.5, 1.2, 0.9))

    saved = save_roi_to_context(str(out_dir), (0.04, 0.58, 0.96, 0.84), roi_locked=True, preview_jpg_bytes=jpg2)
    assert saved == (0.04, 0.58, 0.96, 0.84)
    assert (out_dir / "roi_preview.jpg").read_bytes() == jpg2
    ctx_y = yaml.safe_load((out_dir / "drama_context.yaml").read_text(encoding="utf-8"))
    assert ctx_y["roi"] == [0.04, 0.58, 0.96, 0.84] and ctx_y["roi_locked"] is True

    locked_roi, _ = auto_probe_roi(
        [str(vid)], str(out_dir),
        lambda: (_ for _ in ()).throw(AssertionError("locked ROI must skip probe")),
        force=True,
    )
    assert locked_roi == (0.04, 0.58, 0.96, 0.84)

    # 3. unlock_and_reprobe_roi unlocks and runs engine
    def _reprobe_eng():
        def _run(arr):
            h_c, w_c = arr.shape[:2]
            py0, py1 = int(h_c * 0.40), int(h_c * 0.50)
            box = [[w_c * 0.2, py0], [w_c * 0.8, py0], [w_c * 0.8, py1], [w_c * 0.2, py1]]
            return SimpleNamespace(txts=["你好世界"], scores=[0.96], boxes=[box])
        return _run

    reprobed, _ = unlock_and_reprobe_roi([str(vid)], str(out_dir), _reprobe_eng, n_frames=15)
    ctx_after = yaml.safe_load((out_dir / "drama_context.yaml").read_text(encoding="utf-8"))
    assert ctx_after["roi_locked"] is False and list(reprobed) == ctx_after["roi"]

    # 4. set_manual_roi in cell_02c_calibrate.py updates global ROI & drama_context.yaml
    ns = _load_cfg_ns(tmp_path)
    ns["MAX_EPISODES"] = 0
    _exec_cell("cell_02c_calibrate.py", ns)
    new_r = ns["set_manual_roi"](0.04, 0.56, 0.96, 0.86, lock=True, preview_bytes=jpg2)
    assert new_r == (0.04, 0.56, 0.96, 0.86)
    assert ns["ROI"] == (0.04, 0.56, 0.96, 0.86)
    assert ns["DRAMA_CONTEXT"]["roi"] == [0.04, 0.56, 0.96, 0.86]
    assert ns["DRAMA_CONTEXT"]["roi_locked"] is True
    ctx_ns = yaml.safe_load((Path(ns["BASE_OUT_DIR"]) / "drama_context.yaml").read_text(encoding="utf-8"))
    assert ctx_ns["roi"] == [0.04, 0.56, 0.96, 0.86] and ctx_ns["roi_locked"] is True


def test_v35_tuneup_multikey_daily429_shift2names_markdown_and_noise(tmp_path, monkeypatch):
    import io
    import urllib.error
    import urllib.request
    from shared.drama_context import build_translate_system_prompt
    from shared.multisub import _is_phone_ui_noise, detect_batch_alignment_shift, is_latin_ocr_noise

    # 1. Config defaults & profiles
    ns = _load_cfg_ns(tmp_path)
    assert ns["TRANSLATE_TIMEOUT"] == 60
    assert ns["TRANSLATE_WORKERS"] == 2
    assert ns["PROFILES"]["colab"]["translate_workers"] == 2
    assert ns["PROFILES"]["kaggle"]["translate_workers"] == 2

    # 2. Multi-key Gemini discovery & rotation on HTTP 429
    ns["MAX_EPISODES"] = 0
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_06_translate.py", ns)
    monkeypatch.setenv("GEMINI_API_KEY", "key-one")
    monkeypatch.setenv("GEMINI_API_KEY_2", "key-two")
    monkeypatch.setenv("GEMINI_API_KEYS", "key-one, key-three\nkey-two")
    assert ns["_get_gemini_api_keys"]() == ["key-one", "key-three", "key-two"]

    seen_auths = []

    class _OkResp:
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def read(self):
            return json.dumps({"choices": [{"message": {"content": "1. Halo *dunia*"}}]}).encode("utf-8")

    def _mock_urlopen(req, timeout=None):
        auth = req.get_header("Authorization")
        seen_auths.append(auth)
        if auth == "Bearer key-one":
            raise urllib.error.HTTPError(
                req.full_url, 429, "Too Many Requests", {},
                io.BytesIO(b'{"error":{"message":"Quota exceeded for GenerateRequestsPerDayPerProjectPerModel"}}'),
            )
        return _OkResp()

    monkeypatch.setattr(urllib.request, "urlopen", _mock_urlopen)
    out = ns["gemini_translate"](["你好"], "gemini-3.6-flash")
    assert out == ["Halo *dunia*"]
    assert seen_auths == ["Bearer key-one", "Bearer key-three"]
    # Daily 429 immediately marks key-one#model down for rest of session on 1st hit
    assert ns["is_down"]("gemini-3.6-flash#k1") is True
    assert ns["is_down"]("gemini-3.6-flash#k2") is False

    # 3. Markdown stripping in _clean_id & style prompt rules
    assert ns["_clean_id"]("Begitu *go public* dan **sukses**") == "Begitu go public dan sukses"
    sp = build_translate_system_prompt({"title_zh": "情深不樾"})
    assert "markdown" in sp.lower() and "huruf kecil" in sp.lower()

    # 4. Shift-guard allows 2 benign D-M split names in the same line, rejects 2 distinct lines
    assert detect_batch_alignment_shift(
        ["发了周子熠和温栀的", "订婚信息", "快去"],
        ["Mengunggah informasi pertunangan", "Zhou Ziyi dan Wen Zhi", "Cepat pergi"],
        glossary_names={"周子熠": "Zhou Ziyi", "温栀": "Wen Zhi"},
    ) is None
    assert detect_batch_alignment_shift(
        ["周子熠来了", "温栀走了", "快去"],
        ["Zhou Ziyi dan Wen Zhi", "Pergi sekarang", "Cepat"],
        glossary_names={"周子熠": "Zhou Ziyi", "温栀": "Wen Zhi"},
    ) is not None

    # 5. Real noise filters from Tian Tianyi 2
    assert _is_phone_ui_noise("8 ruv 0 WXY2 #") is True
    assert is_latin_ocr_noise("8 ruv 0 WXY2 #") is True
    assert is_latin_ocr_noise("mmmmmi") is True
    assert is_latin_ocr_noise("Hello world") is False
    assert is_latin_ocr_noise("100 USD") is False
    assert is_latin_ocr_noise("Perfect") is False


def test_colab_perf_log_throttle_engine_reuse_and_concurrent_save_cache(tmp_path, monkeypatch):
    import sys
    import threading

    # 1. _TeeWriter flush_interval buffers writes until flush/stop_debug_log
    dbg_src = expand_includes((SRC / "cell_01c_debug_log.py").read_text(encoding="utf-8"), SHARED)
    dbg_dir = tmp_path / "dbg_throttle"
    dbg_dir.mkdir()
    ns_dbg = {"__name__": "__main__", "BASE_OUT_DIR": str(dbg_dir)}
    orig_out, orig_err = sys.stdout, sys.stderr
    try:
        exec(compile(dbg_src, "dbg_throttle", "exec"), ns_dbg)
        tee = ns_dbg["_TeeWriter"](orig_out, open(dbg_dir / "t.log", "w", encoding="utf-8"), flush_interval=60.0)
        sys.stdout = tee
        print("buffered line", end="\n")
        assert tee._dirty_bytes > 0
        tee.flush()
        assert tee._dirty_bytes == 0
        tee._log.close()
        ns_dbg["stop_debug_log"]()
    finally:
        sys.stdout, sys.stderr = orig_out, orig_err

    # 2. cell_04_ocr.py get_engine() reuses _CALIB_ENGINE when _CALIB_ENGINE_KEY matches
    ns_ocr = _load_cfg_ns(tmp_path / "ocr_reuse")
    ns_ocr["MAX_EPISODES"] = 0
    ns_ocr["OCR_ENGINE"] = "rapidocr1-cpu"
    sentinel_eng = SimpleNamespace()
    ns_ocr["_CALIB_ENGINE"] = sentinel_eng
    ns_ocr["_CALIB_ENGINE_KEY"] = (False, "", 0.55)
    _exec_cell("cell_04_ocr.py", ns_ocr)
    assert ns_ocr["get_engine"]() is sentinel_eng

    # 3. save_cache() is thread-safe and writes compact JSON
    ns_tr = _load_cfg_ns(tmp_path / "tr_cache")
    ns_tr["_cache"]["k1"] = "v1"
    ns_tr["_cache_prov"]["k1"] = "gemini"

    def _writer(idx):
        for j in range(10):
            with ns_tr["_CACHE_LOCK"]:
                ns_tr["_cache"][f"t{idx}_{j}"] = f"val{j}"
            ns_tr["save_cache"]()

    threads = [threading.Thread(target=_writer, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    raw_cache = Path(ns_tr["CACHE_PATH"]).read_text(encoding="utf-8")
    assert "\n" not in raw_cache
    loaded = json.loads(raw_cache)
    assert loaded["k1"] == "v1" and len(loaded) == 41


def test_multikey_is_down_round_robin_reasoning_cache_and_real_shift_guard(tmp_path, monkeypatch):
    import io
    import re
    import time
    import types
    import urllib.error
    import urllib.request
    from shared.multisub import detect_batch_alignment_shift

    # 1. Multi-key is_down() stops dead-model bisecting when all keys hit daily 429
    ns = _load_cfg_ns(tmp_path / "mk_down")
    ns["MAX_EPISODES"] = 0
    ns["TRANSLATE_RETRY_DELAY"] = 0
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_06_translate.py", ns)

    monkeypatch.setenv("GEMINI_API_KEY", "k1")
    monkeypatch.setenv("GEMINI_API_KEY_2", "k2")
    monkeypatch.setenv("GEMINI_API_KEY_3", "k3")

    calls = []

    class _MockJsonResp:
        def __init__(self, obj):
            self._raw = json.dumps(obj).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return self._raw

    def _mock_429_and_ok(req, timeout=None):
        body = json.loads(req.data.decode("utf-8"))
        model = body["model"]
        calls.append((model, req.get_header("Authorization"), body.get("reasoning_effort")))
        if model == "gemini-3.1-flash-lite":
            raise urllib.error.HTTPError(
                req.full_url, 429, "Too Many Requests", {},
                io.BytesIO(b'{"error":{"message":"Quota exceeded GenerateRequestsPerDayPerProjectPerModel"}}'),
            )
        n = len([ln for ln in body["messages"][1]["content"].splitlines() if re.match(r"^\d+\.", ln)])
        resp_txt = "\n".join(f"{i}. Baris {i}" for i in range(1, n + 1))
        return _MockJsonResp({"choices": [{"message": {"content": resp_txt}}]})

    monkeypatch.setattr(urllib.request, "urlopen", _mock_429_and_ok)
    segs1 = [{"start": i * 1.0, "end": i * 1.0 + 0.8, "text_zh": f"你好{i}", "track": "dialog"} for i in range(15)]
    out1, fail1 = ns["translate_segments"](segs1)
    assert not fail1
    assert ns["is_down"]("gemini-3.1-flash-lite") is True

    calls.clear()
    segs2 = [{"start": i * 1.0, "end": i * 1.0 + 0.8, "text_zh": f"再见{i}", "track": "dialog"} for i in range(25)]
    out2, fail2 = ns["translate_segments"](segs2)
    assert not fail2
    # Dead model must have 0 calls on the next episode (no bisecting!)
    assert all(m != "gemini-3.1-flash-lite" for m, _, _ in calls)

    # 2. Round-robin key rotation & non-quota fast-exit (format mismatch/timeout don't retry other keys)
    ns["_DOWN_UNTIL"].clear()
    ns["_COUNT_429"].clear()
    ns["_GEMINI_RR_IDX"] = 0
    seen_auths = []

    def _mock_rr(req, timeout=None):
        body = json.loads(req.data.decode("utf-8"))
        seen_auths.append((req.get_header("Authorization"), body.get("reasoning_effort")))
        if body["model"] == "gemini-3.8-flash":
            # Format mismatch: only 1 line returned for 2 input lines
            resp_obj = {"choices": [{"message": {"content": "1. Hanya satu"}}]}
        else:
            resp_obj = {"choices": [{"message": {"content": "1. Halo\n2. Dunia"}}]}
        return _MockJsonResp(resp_obj)

    monkeypatch.setattr(urllib.request, "urlopen", _mock_rr)
    assert ns["gemini_translate"](["你", "好"], "gemini-3.1-flash-lite") == ["Halo", "Dunia"]
    assert ns["gemini_translate"](["你", "好"], "gemini-3-flash-preview") == ["Halo", "Dunia"]
    assert ns["gemini_translate"](["你", "好"], "gemini-3.5-flash-lite") == ["Halo", "Dunia"]
    assert seen_auths == [
        ("Bearer k1", None),
        ("Bearer k2", "none"),
        ("Bearer k3", None),
    ]

    seen_auths.clear()
    assert ns["gemini_translate"](["你", "好"], "gemini-3.8-flash") is None
    # Format mismatch must exit after 1 key attempt, not try all 3 keys
    assert len(seen_auths) == 1 and seen_auths[0][1] == "none"

    # 3. Per-minute 429 gives short cooldown (~25s), not rest-of-session (10**9)
    ns["_DOWN_UNTIL"].clear()
    ns["_COUNT_429"].clear()
    is_d, is_pm, ra = ns["_parse_429_info"]('{"error":{"message":"GenerateRequestsPerMinutePerProjectPerModel","details":[{"retryDelay":"25s"}]}}')
    assert is_d is False and is_pm is True and ra == 25.0
    ns["mark_429"]("gemini-3.1-flash-lite#k1", daily=is_d, retry_after=ra, per_minute=is_pm)
    rem = ns["_DOWN_UNTIL"]["gemini-3.1-flash-lite#k1"] - time.time()
    assert 15 <= rem <= 30

    # 4. Colab userdata.get() is cached per secret name (not called repeatedly)
    ud_calls = []
    fake_colab = types.ModuleType("google.colab")
    fake_ud = types.SimpleNamespace(get=lambda k: (ud_calls.append(k), "ud-key" if k == "GEMINI_API_KEY" else None)[1])
    fake_colab.userdata = fake_ud
    monkeypatch.setitem(sys.modules, "google", types.SimpleNamespace(colab=fake_colab))
    monkeypatch.setitem(sys.modules, "google.colab", fake_colab)
    monkeypatch.delenv("GEMINI_API_KEY_2", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY_3", raising=False)
    monkeypatch.delenv("GEMINI_API_KEYS", raising=False)

    ns["_COLAB_SECRET_CACHE"].clear()
    ns["_COLAB_USERDATA_UNAVAILABLE"] = False
    for _ in range(5):
        assert ns["_get_gemini_api_keys"]() == ["ud-key"]
    assert len(ud_calls) == 12

    # 5. Real split-clause shift-guard cases from Menikah-Lagi Ep7 & Tian Tianyi 2 Ep1
    assert detect_batch_alignment_shift(
        ["让人按照", "沈南乔的喜好", "把庄园重新收拾一遍"],
        ["Suruh orang menata ulang", "kediaman ini sesuai dengan", "selera Shen Nanqiao."],
        glossary_names={"沈南乔": "Shen Nanqiao"},
    ) is None
    assert detect_batch_alignment_shift(
        ["而且", "温栀除了一张脸好看", "还有什么"],
        ["Lagipula", "Selain wajahnya yang cantik", "Wen Zhi punya apa lagi?"],
        glossary_names={"温栀": "Wen Zhi"},
    ) is None


def test_render_episode_auto_invalidates_when_id_srt_newer(tmp_path):
    ns = _load_cfg_ns(tmp_path)
    ns["MAX_EPISODES"] = 0
    ns["OUTPUT_FORMAT"] = "hardsub"
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_07_render.py", ns)

    ep = Path(ns["EPISODES_DIR"]) / "ep1.mp4"
    ep.write_bytes(b"mp4")
    per_ep = Path(ns["PER_EP_DIR"])
    hard_dir = Path(ns["HARDSUB_EP_DIR"])
    per_ep.mkdir(parents=True, exist_ok=True)
    hard_dir.mkdir(parents=True, exist_ok=True)

    (per_ep / "ep1_ocr.json").write_text(json.dumps({
        "episode": "ep1",
        "segments": [{"start": 0.2, "end": 1.2, "text_zh": "你好", "text_id": "Halo", "track": "dialog"}],
    }), encoding="utf-8")
    srt_p = per_ep / "ep1_id.srt"
    srt_p.write_text("1\n00:00:00,200 --> 00:00:01,200\nHalo\n", encoding="utf-8")
    out_mp4 = hard_dir / "ep1_id_hardsub.mp4"
    out_mp4.write_bytes(b"old-render")

    # 1. Existing hardsub newer than id.srt -> skip
    import time as _time
    now = _time.time()
    os.utime(srt_p, (now - 10, now - 10))
    os.utime(out_mp4, (now, now))
    render_calls = []
    ns["probe"] = lambda _p: (2.0, 360, 640)
    ns["render_hardsub"] = lambda *a, **kw: render_calls.append(a[1]) or ("hevc_nvenc", 0.1)
    assert ns["render_episode"](str(ep), 1, 1) is None
    assert render_calls == []

    # 2. id.srt newer than hardsub (+5s) -> auto re-render
    os.utime(srt_p, (now + 5, now + 5))
    res = ns["render_episode"](str(ep), 1, 1)
    assert res == ("hevc_nvenc", 0.1)
    assert len(render_calls) == 1


def _make_av_clip(path, size="320x240", fps=24, sample_rate=44100, channels=2, dur=1):
    cl = "mono" if channels == 1 else "stereo"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"testsrc=size={size}:rate={fps}",
            "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate={sample_rate}",
            "-af", f"pan={cl}|c0=c0" if channels == 1 else f"anull",
            "-t", str(dur),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-profile:a", "aac_low",
            "-ar", str(sample_rate), "-ac", str(channels),
            "-shortest", str(path),
        ],
        check=True,
    )


def _assert_clean_audio_decode(path):
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr
    bad = [
        ln for ln in r.stderr.splitlines()
        if ln.strip() and "non monotonically increasing dts to muxer" not in ln
    ]
    assert bad == [], f"audio decode errors: {chr(10).join(bad)[:500]}"


def test_merge_vid_normalizes_mismatched_audio_cleanly(tmp_path):
    hard_dir = tmp_path / "hard"
    work_dir = tmp_path / "work"
    merged_dir = tmp_path / "merged"
    hard_dir.mkdir()
    work_dir.mkdir()
    merged_dir.mkdir()

    v1 = hard_dir / "001_id_hardsub.mp4"
    v2 = hard_dir / "002_id_hardsub.mp4"
    v3 = hard_dir / "003_id_hardsub.mp4"
    _make_av_clip(v1, sample_rate=44100, channels=2)
    _make_av_clip(v2, sample_rate=48000, channels=1)
    _make_av_clip(v3, sample_rate=44100, channels=2)

    m_logs = []
    ns = {
        "__name__": "__main__",
        "HARDSUB_EP_DIR": str(hard_dir),
        "WORK_DIR": str(work_dir),
        "MERGED_DIR": str(merged_dir),
        "MAX_EPISODES": 10,
        "dlog": m_logs.append,
    }
    _exec_cell("cell_09_merge_vid.py", ns)
    out_mp4 = merged_dir / "merged_all_episodes_id_hardsub.mp4"
    assert out_mp4.exists() and out_mp4.stat().st_size > 0
    assert (work_dir / "merge_norm" / "002_id_hardsub.mp4").exists()
    assert not (work_dir / "merge_norm" / "001_id_hardsub.mp4").exists()
    streams = ns["probe_streams"](str(out_mp4))
    a_out = next(s for s in streams if s.get("codec_type") == "audio")
    assert (a_out["codec_name"], a_out.get("profile"), a_out["sample_rate"], a_out["channels"]) == (
        "aac", "LC", "44100", 2
    ), a_out
    _assert_clean_audio_decode(out_mp4)


def test_render_hardsub_reencodes_audio_to_aac_lc_44100_stereo(tmp_path):
    src = tmp_path / "src_48k_mono.mp4"
    out_mp4 = tmp_path / "out_hardsub.mp4"
    _make_av_clip(src, sample_rate=48000, channels=1)

    ns = {
        "__name__": "__main__",
        "MAX_EPISODES": 0,
        "EPISODES_DIR": str(tmp_path),
        "PER_EP_DIR": str(tmp_path / "per_ep"),
        "HARDSUB_EP_DIR": str(tmp_path / "hard"),
        "WORK_DIR": str(tmp_path / "work"),
        "LOCAL_DIR": str(tmp_path / "local"),
        "BLUR_MODE": "none",
        "BLUR_RADIUS": 14,
        "BLUR_TIME_PAD": 0.4,
        "BLUR_PAD_X": 0.02,
        "BLUR_PAD_Y": 0.02,
        "ALWAYS_BLUR": True,
        "OUTPUT_720P": False,
        "FONT_NAME": "DejaVu Sans",
        "CRF": 26,
        "VIDEO_CODEC": "h264",
        "PROGRESS_PCT": 100,
    }
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_07_render.py", ns)
    segs = [{"start": 0.1, "end": 0.9, "text_zh": "你好", "text_id": "Halo", "bbox": [0.2, 0.7, 0.8, 0.8]}]
    ns["render_hardsub"](str(src), str(out_mp4), segs, 320, 240, mode="none", use_nvenc=False)
    assert out_mp4.exists() and out_mp4.stat().st_size > 0
    _exec_cell("cell_09_merge_vid.py", ns)
    streams = ns["probe_streams"](str(out_mp4))
    a_out = next(s for s in streams if s.get("codec_type") == "audio")
    assert (a_out["codec_name"], a_out.get("profile"), a_out["sample_rate"], a_out["channels"]) == (
        "aac", "LC", "44100", 2
    ), a_out
    _assert_clean_audio_decode(out_mp4)


def test_local_pipeline_merge_videos_normalizes_mismatched_audio(tmp_path, monkeypatch):
    import local_pipeline as lp

    hard_dir = tmp_path / "hardsub"
    work_dir = tmp_path / "work"
    merged_dir = tmp_path / "merged"
    hard_dir.mkdir()
    work_dir.mkdir()
    merged_dir.mkdir()

    _make_av_clip(hard_dir / "ep1_id_hardsub.mp4", sample_rate=44100, channels=2)
    _make_av_clip(hard_dir / "ep2_id_hardsub.mp4", sample_rate=48000, channels=1)
    _make_av_clip(hard_dir / "ep3_id_hardsub.mp4", sample_rate=44100, channels=2)

    monkeypatch.setattr(lp, "HARDSUB_DIR", str(hard_dir))
    monkeypatch.setattr(lp, "WORK_DIR", str(work_dir))
    monkeypatch.setattr(lp, "MERGED_DIR", str(merged_dir))
    lp.merge_videos()

    out_mp4 = merged_dir / "merged_all_episodes_id_hardsub.mp4"
    assert out_mp4.exists() and out_mp4.stat().st_size > 0
    streams = lp.probe_streams(str(out_mp4))
    a_out = next(s for s in streams if s.get("codec_type") == "audio")
    assert (a_out["codec_name"], a_out.get("profile"), a_out["sample_rate"], a_out["channels"]) == (
        "aac", "LC", "44100", 2
    ), a_out
    _assert_clean_audio_decode(out_mp4)


def test_auto_probe_roi_clamps_tall_outliers(tmp_path):
    vid = tmp_path / "ep01.mp4"
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    _make_av_clip(vid, size="360x640", fps=24, dur=2)

    # 8 tight dialog detections around y=0.72..0.77 + 3 high overlay outliers around y=0.10..0.25 inside wide_roi
    call_idx = {"n": 0}

    def _fake_engine():
        def _run(_arr):
            call_idx["n"] += 1
            if call_idx["n"] % 4 == 0:
                # High outlier text box near top of wide_roi
                return SimpleNamespace(
                    txts=["背景文字"],
                    scores=[0.95],
                    boxes=[[[40, 20], [280, 20], [280, 50], [40, 50]]],
                )
            # Dialog box near y=0.72..0.77 of 640px (inside wide_roi y=0.50..0.95 => local y=140..172)
            return SimpleNamespace(
                txts=["你好世界"],
                scores=[0.98],
                boxes=[[[40, 140], [280, 140], [280, 172], [40, 172]]],
            )
        return _run

    roi, _prev = auto_probe_roi([str(vid)], str(out_dir), _fake_engine, n_frames=16)
    roi_h = roi[3] - roi[1]
    assert roi_h <= 0.26, f"ROI too tall: {roi} (h={roi_h:.3f})"
    assert roi[1] <= 0.72 and roi[3] >= 0.77, roi


def test_funasr_one_pass_and_strict_hybrid_gap_filter():
    from shared.funasr_verify import transcribe_episode_funasr_full, verify_episode_funasr_with_asr

    segs_ocr = [
        {"start": 0.5, "end": 1.8, "text_zh": "你好", "conf": 0.50, "bbox": [0.2, 0.7, 0.8, 0.76], "track": "dialog"},
        {"start": 5.0, "end": 6.5, "text_zh": "我们走吧", "conf": 0.99, "bbox": [0.2, 0.7, 0.8, 0.76], "track": "dialog"},
    ]
    ocr_before = json.dumps(segs_ocr, ensure_ascii=False)
    fake_asr = [
        {"start": 0.5, "end": 1.8, "text": "你好吗"},      # verifies low-conf OCR
        {"start": 2.3, "end": 2.9, "text": "好的"},        # 2 CJK chars -> filtered in strict gap mode
        {"start": 3.0, "end": 4.2, "text": "你等我一下"},  # valid >=3 CJK gap -> kept in hybrid
    ]
    asr_full = transcribe_episode_funasr_full("dummy.mp4", dur=8.0, asr_fn=lambda vp, hotwords="": fake_asr)
    assert len(asr_full) == 3
    assert all(s["source"] == "funasr-asr" and s["bbox"] is None for s in asr_full)

    hyb, stats = verify_episode_funasr_with_asr(segs_ocr, 8.0, asr_full, strict_gaps=True)
    # Original OCR segments must NEVER be mutated
    assert json.dumps(segs_ocr, ensure_ascii=False) == ocr_before
    assert stats["verified"] == 1
    assert stats["filled_gaps"] == 1
    assert any(s["source"] == "funasr-verify" and s["text_zh"] == "你好吗" for s in hyb)
    assert any(s["source"] == "funasr-gap" and s["text_zh"] == "你等我一下" for s in hyb)
    assert not any(s["text_zh"] == "好的" for s in hyb)


def test_merge_vid_softsub_mkv_multitrack_chapters_and_audio_norm(tmp_path):
    ep_dir = tmp_path / "eps"
    per_ep_dir = tmp_path / "per_ep"
    hard_dir = tmp_path / "hard"
    work_dir = tmp_path / "work"
    merged_dir = tmp_path / "merged"
    for d in (ep_dir, per_ep_dir, hard_dir, work_dir, merged_dir):
        d.mkdir()

    # 2 clips with mismatched audio (44100Hz stereo vs 48000Hz mono)
    _make_av_clip(ep_dir / "001.mp4", size="360x640", fps=24, sample_rate=44100, channels=2, dur=2)
    _make_av_clip(ep_dir / "002.mp4", size="360x640", fps=24, sample_rate=48000, channels=1, dur=2)

    for stem, txt_ocr, txt_hyb, txt_asr in (
        ("001", "Halo OCR 1", "Halo Hybrid 1", "Halo ASR 1"),
        ("002", "Halo OCR 2", "Halo Hybrid 2", "Halo ASR 2"),
    ):
        (per_ep_dir / f"{stem}_ocr.json").write_text(
            json.dumps({
                "episode": stem,
                "duration": 2.0,
                "segments_ocr": [{"start": 0.2, "end": 1.2, "text_zh": "你好", "text_id": txt_ocr, "bbox": [0.2, 0.7, 0.8, 0.76], "track": "dialog"}],
                "segments_hybrid": [{"start": 0.2, "end": 1.2, "text_zh": "你好", "text_id": txt_hyb, "bbox": [0.2, 0.7, 0.8, 0.76], "track": "dialog"}],
                "segments_asr": [{"start": 0.2, "end": 1.2, "text_zh": "你好", "text_id": txt_asr, "bbox": None, "track": "dialog"}],
                "segments": [{"start": 0.2, "end": 1.2, "text_zh": "你好", "text_id": txt_ocr, "bbox": [0.2, 0.7, 0.8, 0.76], "track": "dialog"}],
            }, ensure_ascii=False),
            encoding="utf-8",
        )

    local_dir = tmp_path / "local"
    local_dir.mkdir()
    ns = {
        "__name__": "__main__",
        "OUTPUT_FORMAT": "softsub",
        "SOFTSUB_CODEC": "ass",
        "DRAMA_NAME": "TestDrama",
        "EPISODES_DIR": str(ep_dir),
        "PER_EP_DIR": str(per_ep_dir),
        "HARDSUB_EP_DIR": str(hard_dir),
        "WORK_DIR": str(work_dir),
        "LOCAL_DIR": str(local_dir),
        "MERGED_DIR": str(merged_dir),
        "MAX_EPISODES": 10,
        "FONT_NAME": "Noto Sans",
        "SUB_POS_MODE": "below_zh",
        "ROI": (0.04, 0.65, 0.96, 0.82),
    }
    _exec_cell("cell_09_merge_vid.py", ns)

    out_mkv = merged_dir / "TestDrama - Full ID Softsub.mkv"
    assert out_mkv.exists() and out_mkv.stat().st_size > 0
    # Temp merge_norm must NOT pollute WORK_DIR (which gets uploaded to Drive)
    assert not (work_dir / "merge_norm").exists()
    # Merged ASS uses clean bottom positioning (no \an8 or \pos) + Outline=3 + MarginV=9%
    ass_ocr_txt = (local_dir / "merge_sub" / "merged_ocr.ass").read_text(encoding="utf-8")
    assert "\\an8" not in ass_ocr_txt and "\\pos(" not in ass_ocr_txt
    assert ",1,3,1,2,30,30,57,1" in ass_ocr_txt, ass_ocr_txt[:600]

    probe_out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-show_chapters", "-of", "json", str(out_mkv)],
        text=True,
    )
    info = json.loads(probe_out)
    v_streams = [s for s in info["streams"] if s.get("codec_type") == "video"]
    a_streams = [s for s in info["streams"] if s.get("codec_type") == "audio"]
    s_streams = [s for s in info["streams"] if s.get("codec_type") == "subtitle"]
    assert len(v_streams) == 1
    assert len(a_streams) == 1
    assert (a_streams[0]["codec_name"], a_streams[0].get("profile"), a_streams[0]["sample_rate"], a_streams[0]["channels"]) == (
        "aac", "LC", "44100", 2
    ), a_streams[0]
    assert len(s_streams) == 3, s_streams
    assert all(s["codec_name"] == "ass" for s in s_streams), s_streams
    assert s_streams[0]["disposition"]["default"] == 1
    assert s_streams[1]["disposition"]["default"] == 0
    assert s_streams[2]["disposition"]["default"] == 0
    titles = [s.get("tags", {}).get("title") for s in s_streams]
    assert titles == ["Indonesian (OCR)", "Indonesian (OCR+ASR)", "Indonesian (ASR)"], titles

    chapters = info.get("chapters") or []
    assert len(chapters) == 2, chapters
    assert [c.get("tags", {}).get("title") for c in chapters] == ["Episode 001", "Episode 002"]

    _assert_clean_audio_decode(out_mkv)

    # Verify default omitted SOFTSUB_CODEC produces plain SRT (subrip) inside MKV
    ns_srt = {k: v for k, v in ns.items() if k != "SOFTSUB_CODEC"}
    ns_srt["FORCE_MERGE_VID"] = True
    _exec_cell("cell_09_merge_vid.py", ns_srt)
    probe_srt = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(out_mkv)],
        text=True,
    )
    srt_streams = [s for s in json.loads(probe_srt)["streams"] if s.get("codec_type") == "subtitle"]
    assert len(srt_streams) == 3, srt_streams
    assert all(s["codec_name"] == "subrip" for s in srt_streams), srt_streams
    assert srt_streams[0]["disposition"]["default"] == 1
    assert [s.get("tags", {}).get("title") for s in srt_streams] == [
        "Indonesian (OCR)", "Indonesian (OCR+ASR)", "Indonesian (ASR)"
    ]


def _assert_clean_video_and_monotonic_dts(mkv_path, seek_points=(0.5,)):
    r_full = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(mkv_path), "-f", "null", "-"],
        capture_output=True, text=True,
    )
    assert r_full.returncode == 0, r_full.stderr
    assert not (r_full.stderr or "").strip(), f"full decode errors: {r_full.stderr}"
    for sel, label in (("v:0", "video"), ("a:0", "audio")):
        lines = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", sel,
                "-show_entries", "packet=dts_time", "-of", "csv=p=0", str(mkv_path),
            ],
            text=True,
        ).splitlines()
        prev_dts = -1e9
        bad = 0
        for ln in lines:
            val = ln.split(",")[0].strip()
            if not val or val == "N/A":
                continue
            dts = float(val)
            if dts <= prev_dts:
                bad += 1
            prev_dts = dts
        assert bad == 0, f"{label} has {bad} non-monotonic DTS packets in {mkv_path}"
    for ss in seek_points:
        r_seek = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", str(ss), "-i", str(mkv_path), "-t", "1", "-f", "null", "-"],
            capture_output=True, text=True,
        )
        assert r_seek.returncode == 0, r_seek.stderr
        assert not (r_seek.stderr or "").strip(), f"seek {ss}s errors: {r_seek.stderr}"


def test_merge_vid_softsub_mkv_mixed_fps_vfr_zero_decode_errors_and_monotonic_dts(tmp_path):
    import inspect
    from shared import media as sm

    src_mux = inspect.getsource(sm.mux_softsub_mkv)
    assert "+genpts" not in src_mux
    assert "-reserve_index_space" in src_mux

    ep_dir = tmp_path / "eps"
    per_ep_dir = tmp_path / "per_ep"
    hard_dir = tmp_path / "hard"
    work_dir = tmp_path / "work"
    merged_dir = tmp_path / "merged"
    local_dir = tmp_path / "local"
    for d in (ep_dir, per_ep_dir, hard_dir, work_dir, merged_dir, local_dir):
        d.mkdir()

    # Mixed fps (30fps vs 25fps) + mixed audio (44100 stereo vs 48000 mono), matching codec/res/pix_fmt/b_frames/extradata
    for name, fps, sr, ch in (("001.mp4", 30, 44100, 2), ("002.mp4", 25, 48000, 1)):
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"testsrc=size=360x640:rate={fps}",
            "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate={sr}",
            "-t", "2",
            "-c:v", "libx264", "-preset", "ultrafast", "-bf", "2", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ac", str(ch), "-ar", str(sr),
            str(ep_dir / name),
        ], check=True)
        stem = name.split(".")[0]
        (per_ep_dir / f"{stem}_ocr.json").write_text(
            json.dumps({
                "episode": stem, "duration": 2.0,
                "segments_ocr": [{"start": 0.2, "end": 1.0, "text_zh": "你好", "text_id": f"Halo {stem}", "bbox": [0.2, 0.7, 0.8, 0.76], "track": "dialog"}],
            }),
            encoding="utf-8",
        )

    plan = sm.plan_softsub_merge([str(ep_dir / "001.mp4"), str(ep_dir / "002.mp4")])
    assert plan["need_mkv_units"] is True
    assert plan["reencode_all_video"] is False, plan["v_mkv_sigs"]

    ns = {
        "__name__": "__main__",
        "OUTPUT_FORMAT": "softsub",
        "DRAMA_NAME": "VfrDrama",
        "EPISODES_DIR": str(ep_dir),
        "PER_EP_DIR": str(per_ep_dir),
        "HARDSUB_EP_DIR": str(hard_dir),
        "WORK_DIR": str(work_dir),
        "LOCAL_DIR": str(local_dir),
        "MERGED_DIR": str(merged_dir),
        "MAX_EPISODES": 10,
    }
    _exec_cell("cell_09_merge_vid.py", ns)

    out_mkv = merged_dir / "VfrDrama - Full ID Softsub.mkv"
    assert out_mkv.exists() and out_mkv.stat().st_size > 0
    _assert_clean_video_and_monotonic_dts(out_mkv, seek_points=(0.5, 2.2, 3.0))


def test_merge_vid_softsub_mkv_incompatible_video_uniform_reencode(tmp_path):
    from shared import media as sm

    mock_streams = {
        "ep1.mp4": [
            {"codec_type": "video", "codec_name": "hevc", "width": 1080, "height": 1920,
             "pix_fmt": "yuv420p", "r_frame_rate": "30/1", "time_base": "1/15360",
             "level": 120, "has_b_frames": 2, "extradata_size": 131},
            {"codec_type": "audio", "codec_name": "aac", "profile": "LC", "sample_rate": "44100", "channels": 2},
        ],
        "ep2.mp4": [
            {"codec_type": "video", "codec_name": "hevc", "width": 1080, "height": 1920,
             "pix_fmt": "yuv420p", "r_frame_rate": "25/1", "time_base": "1/12800",
             "level": 186, "has_b_frames": 4, "extradata_size": 204},
            {"codec_type": "audio", "codec_name": "aac", "profile": "LC", "sample_rate": "44100", "channels": 2},
        ],
    }
    plan_mock = sm.plan_softsub_merge(["ep1.mp4", "ep2.mp4"], probe_fn=lambda p: mock_streams[p])
    assert plan_mock["reencode_all_video"] is True
    assert plan_mock["need_mkv_units"] is True

    ep_dir = tmp_path / "eps"
    per_ep_dir = tmp_path / "per_ep"
    hard_dir = tmp_path / "hard"
    work_dir = tmp_path / "work"
    merged_dir = tmp_path / "merged"
    local_dir = tmp_path / "local"
    for d in (ep_dir, per_ep_dir, hard_dir, work_dir, merged_dir, local_dir):
        d.mkdir()

    _make_av_clip(ep_dir / "001.mp4", size="360x640", fps=24, sample_rate=44100, channels=2, dur=2)
    _make_av_clip(ep_dir / "002.mp4", size="480x854", fps=24, sample_rate=44100, channels=2, dur=2)
    for stem in ("001", "002"):
        (per_ep_dir / f"{stem}_ocr.json").write_text(
            json.dumps({
                "episode": stem, "duration": 2.0,
                "segments_ocr": [{"start": 0.2, "end": 1.0, "text_zh": "你好", "text_id": f"Halo {stem}", "bbox": [0.2, 0.7, 0.8, 0.76], "track": "dialog"}],
            }),
            encoding="utf-8",
        )

    plan_real = sm.plan_softsub_merge([str(ep_dir / "001.mp4"), str(ep_dir / "002.mp4")])
    assert plan_real["reencode_all_video"] is True
    assert plan_real["need_mkv_units"] is True

    ns = {
        "__name__": "__main__",
        "OUTPUT_FORMAT": "softsub",
        "DRAMA_NAME": "MixedResDrama",
        "EPISODES_DIR": str(ep_dir),
        "PER_EP_DIR": str(per_ep_dir),
        "HARDSUB_EP_DIR": str(hard_dir),
        "WORK_DIR": str(work_dir),
        "LOCAL_DIR": str(local_dir),
        "MERGED_DIR": str(merged_dir),
        "MAX_EPISODES": 10,
    }
    _exec_cell("cell_09_merge_vid.py", ns)

    out_mkv = merged_dir / "MixedResDrama - Full ID Softsub.mkv"
    assert out_mkv.exists() and out_mkv.stat().st_size > 0
    _assert_clean_video_and_monotonic_dts(out_mkv, seek_points=(0.5, 2.5))


def test_plan_softsub_merge_sig_counts_and_adaptive_maxrate():
    from shared import media as sm

    def _make_mock(bitrates, levels=None):
        data = {}
        for idx, br in enumerate(bitrates):
            lv = levels[idx] if levels else 186
            data[f"ep{idx}.mp4"] = [
                {"codec_type": "video", "codec_name": "hevc", "width": 1080, "height": 1920,
                 "pix_fmt": "yuv420p", "r_frame_rate": "25/1", "time_base": "1/12800",
                 "level": lv, "has_b_frames": 4, "extradata_size": 204, "bit_rate": str(br)},
                {"codec_type": "audio", "codec_name": "aac", "profile": "LC",
                 "sample_rate": "44100", "channels": 2},
            ]
        return data

    low = _make_mock([500_000, 520_000, 480_000])
    assert sm.plan_softsub_merge(list(low), probe_fn=lambda p: low[p])["series_maxrate_k"] == 750

    mid = _make_mock([1_200_000, 1_100_000, 1_300_000])
    assert sm.plan_softsub_merge(list(mid), probe_fn=lambda p: mid[p])["series_maxrate_k"] == 1500

    high = _make_mock([5_000_000, 4_800_000])
    assert sm.plan_softsub_merge(list(high), probe_fn=lambda p: high[p])["series_maxrate_k"] == 2200

    mixed = _make_mock([600_000, 600_000, 600_000, 600_000], levels=[186, 186, 186, 120])
    plan = sm.plan_softsub_merge(list(mixed), probe_fn=lambda p: mixed[p])
    assert plan["reencode_all_video"] is True
    assert list(plan["v_mkv_sig_counts"].values()) == [3, 1]


def test_normalize_video_for_merge_cuda_zero_copy_fallback_and_skip_vf(tmp_path, monkeypatch):
    from shared import media as sm

    cmds = []

    def _fake_run(cmd, *a, **kw):
        cmds.append(list(cmd))
        out_p = cmd[-1]
        if "-hwaccel" in cmd:
            return subprocess.CompletedProcess(cmd, 1)
        Path(out_p).write_bytes(b"ok")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(sm.subprocess, "run", _fake_run)

    # A: matching w, h, pix_fmt, fps -> zero-copy CUDA decode + no -vf, fallback to CPU decode + hevc_nvenc
    dst_a = tmp_path / "a.mkv"
    src_sig_a = (("hevc", 1080, 1920, "yuv420p", "25/1"), ("aac", "LC", "44100", 2))
    tgt_sig_a = (("hevc", 1080, 1920, "yuv420p", "25/1"), ("aac", "LC", "44100", 2))
    ok_a = sm.normalize_video_for_merge(
        "src_a.mp4", str(dst_a), src_sig_a, tgt_sig_a,
        use_nvenc=True, copy_video=False, maxrate_k=900,
    )
    assert ok_a is True and len(cmds) == 2
    c0, c1 = cmds
    assert c0[c0.index("-hwaccel") + 1] == "cuda"
    assert c0[c0.index("-hwaccel_output_format") + 1] == "cuda"
    assert "-vf" not in c0
    assert c0[c0.index("-preset") + 1] == "p4"
    assert c0[c0.index("-cq") + 1] == "34"
    assert c0[c0.index("-maxrate") + 1] == "900k"
    assert c0[c0.index("-bufsize") + 1] == "1800k"
    assert "-movflags" not in c0
    assert "-hwaccel" not in c1 and "hevc_nvenc" in c1

    # B: mismatched resolution + fps -> CPU -vf present, CUDA decode WITHOUT hwaccel_output_format
    cmds.clear()
    dst_b = tmp_path / "b.mkv"
    src_sig_b = (("hevc", 720, 1280, "yuv420p", "30/1"), ("aac", "LC", "44100", 2))
    ok_b = sm.normalize_video_for_merge(
        "src_b.mp4", str(dst_b), src_sig_b, tgt_sig_a,
        use_nvenc=True, copy_video=False, maxrate_k=900,
    )
    assert ok_b is True and len(cmds) == 2
    b0 = cmds[0]
    assert "-hwaccel" in b0 and "-hwaccel_output_format" not in b0
    vf_val = b0[b0.index("-vf") + 1]
    assert "scale=" in vf_val and "fps=25/1" in vf_val


def test_funasr_lazy_skips_model_load_when_all_episodes_applied(tmp_path):
    from shared.funasr_verify import FUNASR_VERSION

    ep_dir = tmp_path / "eps"
    per_ep = tmp_path / "per_ep"
    ep_dir.mkdir()
    per_ep.mkdir()
    vids = []
    for idx in (1, 2):
        vp = ep_dir / f"{idx:03d}.mp4"
        vp.write_bytes(b"mp4")
        vids.append(str(vp))
        (per_ep / f"{idx:03d}_ocr.json").write_text(
            json.dumps({
                "duration": 2.0,
                "funasr_applied": True,
                "funasr_version": FUNASR_VERSION,
                "segments": [{"start": 0.1, "end": 1.0, "text_zh": "你好"}],
            }),
            encoding="utf-8",
        )

    def _boom():
        raise AssertionError("FunASR model should not load when all episodes are already applied")

    ns_fa = {
        "__name__": "__main__",
        "EPISODES_DIR": str(ep_dir),
        "PER_EP_DIR": str(per_ep),
        "MAX_EPISODES": 10,
        "WHISPER_ENABLED": False,
        "ENABLE_FUNASR_VERIFY": True,
        "FUNASR_VERSION": FUNASR_VERSION,
        "STAGE_TIMES": {},
        "list_episode_videos": lambda *_a, **_kw: vids,
        "_get_funasr_model": _boom,
    }
    _exec_cell("cell_05_whisper.py", ns_fa)
    assert ns_fa["STAGE_TIMES"].get("whisper", 0.0) >= 0.0


def test_render_softsub_skips_unused_ass_in_srt_mode_and_preserves_mtime_in_ass_mode(tmp_path):
    import time as _time

    ep_dir = tmp_path / "eps"
    per_ep = tmp_path / "per_ep"
    hard_dir = tmp_path / "hard"
    for d in (ep_dir, per_ep, hard_dir):
        d.mkdir()
    vid = ep_dir / "001.mp4"
    _make_av_clip(vid, size="360x640", fps=24, sample_rate=44100, channels=2, dur=2)
    (per_ep / "001_ocr.json").write_text(
        json.dumps({
            "episode": "001", "duration": 2.0, "width": 360, "height": 640,
            "segments_ocr": [{"start": 0.2, "end": 1.0, "text_zh": "你好", "text_id": "Halo", "bbox": [0.2, 0.7, 0.8, 0.76], "track": "dialog"}],
        }),
        encoding="utf-8",
    )
    (per_ep / "001_id.srt").write_text("1\n00:00:00,200 --> 00:00:01,000\nHalo\n", encoding="utf-8")

    # 1. Default SRT mode without KEEP_PER_EPISODE_MKV -> skips completely, no .ass created
    ns_srt = {
        "__name__": "__main__",
        "OUTPUT_FORMAT": "softsub",
        "SOFTSUB_CODEC": "srt",
        "KEEP_PER_EPISODE_MKV": False,
        "EPISODES_DIR": str(ep_dir),
        "PER_EP_DIR": str(per_ep),
        "HARDSUB_EP_DIR": str(hard_dir),
        "MAX_EPISODES": 0,
        "FONT_NAME": "Noto Sans",
        "ROI": (0.04, 0.65, 0.96, 0.82),
        "BLUR_PAD_X": 0.02,
        "BLUR_PAD_Y": 0.01,
        "normalize_segments": lambda segs: (list(segs), {}),
        "assert_valid_segments": lambda segs, *a, **kw: None,
    }
    _exec_cell("cell_07_render.py", ns_srt)
    assert ns_srt["render_softsub_episode"](str(vid), i=1, total=1) is None
    assert not (per_ep / "001_id.ass").exists()

    # 2. ASS mode -> first run writes .ass; second identical run skips and keeps mtime intact
    ns_ass = dict(ns_srt, SOFTSUB_CODEC="ass")
    _exec_cell("cell_07_render.py", ns_ass)
    res1 = ns_ass["render_softsub_episode"](str(vid), i=1, total=1)
    assert res1 == ("softsub-ass", 0.0)
    ass_p = per_ep / "001_id.ass"
    assert ass_p.exists()
    mt1 = ass_p.stat().st_mtime_ns
    _time.sleep(0.05)
    res2 = ns_ass["render_softsub_episode"](str(vid), i=1, total=1)
    assert res2 is None
    assert ass_p.stat().st_mtime_ns == mt1


def test_funasr_wav_prefetch_runs_and_cleans_up(tmp_path):
    from shared.funasr_verify import FUNASR_VERSION

    ep_dir = tmp_path / "eps"
    per_ep = tmp_path / "per_ep"
    audio_dir = tmp_path / "audio"
    for d in (ep_dir, per_ep, audio_dir):
        d.mkdir()
    vids = []
    for idx in (1, 2):
        vp = ep_dir / f"{idx:03d}.mp4"
        vp.write_bytes(b"mp4")
        vids.append(str(vp))
        (per_ep / f"{idx:03d}_ocr.json").write_text(
            json.dumps({
                "duration": 2.0,
                "segments": [{"start": 0.1, "end": 1.0, "text_zh": "你好"}],
            }),
            encoding="utf-8",
        )

    extracted = []
    seen_prefetched = []

    def _fake_extract(src_p, dst_w):
        extracted.append(os.path.basename(dst_w))
        Path(dst_w).write_bytes(b"RIFF0000WAVE")
        return dst_w

    def _fake_transcribe(vid_p, dur=0.0, drama_context=None, wav_dir=None, log_fn=None):
        stem = os.path.splitext(os.path.basename(vid_p))[0]
        assert wav_dir == str(audio_dir)
        expected = Path(wav_dir) / f"{stem}_funasr.wav"
        seen_prefetched.append(expected.exists())
        return [{"start": 0.1, "end": 1.0, "text_zh": "你好"}]

    import time as _time
    ns_fa = {
        "__name__": "__main__",
        "os": os,
        "json": json,
        "time": _time,
        "tqdm": lambda it, **_kw: it,
        "dlog": lambda _m: None,
        "probe": lambda _p: (2.0, 360, 640),
        "resolve_video_path": lambda p: p,
        "write_json_atomic": lambda p, data: Path(p).write_text(json.dumps(data), encoding="utf-8"),
        "write_srt": lambda segs, p, key: Path(p).write_text("", encoding="utf-8"),
        "EPISODES_DIR": str(ep_dir),
        "PER_EP_DIR": str(per_ep),
        "MAX_EPISODES": 10,
        "WHISPER_ENABLED": False,
        "ENABLE_FUNASR_VERIFY": True,
        "FUNASR_VERSION": FUNASR_VERSION,
        "STAGE_TIMES": {},
        "videos": vids,
        "scratch_dir": lambda name: str(audio_dir) if name == "audio" else str(tmp_path / name),
        "_get_funasr_model": lambda: object(),
        "_extract_wav_16k": _fake_extract,
        "transcribe_episode_funasr_full": _fake_transcribe,
        "verify_episode_funasr_with_asr": lambda s_ocr, d, a_s, **kw: (list(s_ocr), {"verified": 1, "filled_gaps": 0}),
    }
    raw_src = Path(ROOT, "notebook", "src", "cell_05_whisper.py").read_text(encoding="utf-8")
    marker = 'elif globals().get("ENABLE_FUNASR_VERIFY", False):'
    snippet = "if False:\n    pass\n" + raw_src[raw_src.index(marker):]
    exec(compile(snippet, "cell_05_whisper_funasr_branch", "exec"), ns_fa)
    assert sorted(extracted) == ["001_funasr.wav", "002_funasr.wav"]
    assert seen_prefetched == [True, True]
    assert list(audio_dir.glob("*.wav")) == []


def test_hybrid_reuses_ocr_translations_episode_mode(tmp_path, monkeypatch):
    ns = _load_cfg_ns(tmp_path)
    ns["MAX_EPISODES"] = 0
    ns["TRANSLATE_MODE"] = "episode"
    ns["GLOSSARY_HASH"] = "gh-test"
    _exec_cell("cell_01b_validate.py", ns)
    _exec_cell("cell_06_translate.py", ns)

    per_ep = Path(ns["PER_EP_DIR"])
    per_ep.mkdir(parents=True, exist_ok=True)
    ep_vid = Path(ns["EPISODES_DIR"]) / "ep01.mp4"
    ep_vid.write_bytes(b"mp4")
    (per_ep / "ep01_ocr.json").write_text(
        json.dumps({
            "segments_ocr": [
                {"start": 0.0, "end": 1.0, "text_zh": "你好", "text_id": "Halo", "track": "dialog"},
                {"start": 1.5, "end": 2.5, "text_zh": "谢谢", "text_id": "Terima kasih", "track": "dialog"},
                {"start": 3.0, "end": 4.0, "text_zh": "22 能C正", "text_id": "", "drop": True, "track": "dialog"},
            ],
            "segments_hybrid": [
                {"start": 0.0, "end": 1.0, "text_zh": "你好", "track": "dialog"},
                {"start": 1.5, "end": 2.3, "text_zh": "谢谢", "track": "dialog"},
                {"start": 2.4, "end": 2.9, "text_zh": "快走", "track": "dialog", "source": "funasr-gap"},
                {"start": 3.0, "end": 4.0, "text_zh": "22 能C正", "track": "dialog"},
            ],
            "glossary_hash": "gh-test",
        }, ensure_ascii=False),
        encoding="utf-8",
    )
    (per_ep / "ep01_id.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nHalo\n\n", encoding="utf-8")

    monkeypatch.setenv("GEMINI_API_KEY", "gem-tok")
    calls = []

    def _fake_gemini(lines, model, context_lines=None):
        calls.append(list(lines))
        return ["Cepat pergi" for _ in lines]

    ns["gemini_translate"] = _fake_gemini
    ns["cf_translate"] = lambda *a, **kw: None
    ns["tiprouter_translate"] = lambda *a, **kw: None

    assert ns["translate_episode"](str(ep_vid), 1, 1) is True
    assert calls == [["[ASR] 快走"]]
    saved = json.loads((per_ep / "ep01_ocr.json").read_text(encoding="utf-8"))
    hyb_out = saved["segments_hybrid"]
    by_zh = {s["text_zh"]: s for s in hyb_out}
    assert by_zh["你好"]["text_id"] == "Halo"
    assert by_zh["谢谢"]["text_id"] == "Terima kasih"
    assert by_zh["快走"]["text_id"] == "Cepat pergi"
    assert "22 能C正" not in by_zh


def test_name_shift_relaxed_clause_reorders_and_strict_clusters():
    # Real ep 009 3-line split from Cinta yang Tak Terelakkan
    assert detect_batch_alignment_shift(
        ["您对朗晟集团", "未来的计划", "是什么样子的"],
        ["Bagaimana rencana Anda", "untuk masa depan", "Grup Lang Sheng?"],
        glossary_names={"朗晟": "Lang Sheng"},
    ) is None

    # Two distant benign splits in a larger batch should be allowed
    zh_batch = [
        "就是陆寒舟的", "亡妻了吧", "真可怜",
        "今天天气不错", "我们去吃饭吧", "好主意",
        "今天是我和心蕊", "新幼儿园的家长班会", "走吧",
    ]
    id_batch = [
        "Itu milik", "mendiang istri Lu Hanzhou, kan?", "Kasihan sekali",
        "Cuaca hari ini bagus", "Ayo pergi makan", "Ide bagus",
        "Hari ini adalah", "rapat orang tua TK baru aku dan Xin Rui", "Ayo pergi",
    ]
    assert detect_batch_alignment_shift(
        zh_batch, id_batch, glossary_names={"陆寒舟": "Lu Hanzhou", "心蕊": "Xin Rui"}
    ) is None

    # Clustered same-direction shift (<=3 lines apart) must still be rejected
    assert detect_batch_alignment_shift(
        ["就是陆寒舟的", "沈南乔的", "新衣服", "真好看"],
        ["Itu milik", "baju baru Lu Hanzhou", "milik Shen Nanqiao", "bagus sekali"],
        glossary_names={"陆寒舟": "Lu Hanzhou", "沈南乔": "Shen Nanqiao"},
    ) is not None

    # Punctuated / backward shift must still be rejected
    assert detect_batch_alignment_shift(
        ["沈南乔来了。", "快点走吧", "陆寒舟呢"],
        ["Cepat pergi", "Shen Nanqiao datang", "Mana Lu Hanzhou"],
        glossary_names={"沈南乔": "Shen Nanqiao"},
    ) is not None
    assert detect_batch_alignment_shift(
        ["快点走吧", "沈南乔来了", "陆寒舟呢"],
        ["Shen Nanqiao datang", "Cepat pergi", "Mana Lu Hanzhou"],
        glossary_names={"沈南乔": "Shen Nanqiao"},
    ) is not None


def test_merge_auto_glossary_swaps_inverted_cjk_and_drops_non_cjk(tmp_path):
    ctx_path = tmp_path / "drama_context.yaml"
    ctx_path.write_text("locked: false\nnames:\n  苏泠: Su Ling\nterms: {}\n", encoding="utf-8")
    updated, changed = merge_auto_glossary(
        str(ctx_path),
        {
            "names": {
                "Qing Mei": "青湄",
                "Shen Yuan": "沈鸢",
                "No Cjk Name": "Just Latin",
            },
            "terms": {
                "Yun Shui Xiao Yuan": "Penginapan Yunshui",
                "Penginapan Yunshui": "云水小院",
            },
        },
    )
    assert changed is True
    assert updated["names"]["青湄"] == "Qing Mei"
    assert updated["names"]["沈鸢"] == "Shen Yuan"
    assert "Qing Mei" not in updated["names"]
    assert "No Cjk Name" not in updated["names"]
    assert "Yun Shui Xiao Yuan" not in updated["terms"]
    assert updated["terms"]["云水小院"] == "Penginapan Yunshui"





