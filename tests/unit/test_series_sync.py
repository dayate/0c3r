import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
NB_DIR = ROOT / "notebook"
SRC = NB_DIR / "src"
SHARED = SRC / "shared"

for p in (str(ROOT), str(NB_DIR), str(SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_colab_nb import expand_includes
from shared.series_sync import (
    SERIES_PLACEHOLDER,
    discover_series,
    filter_series_entries,
    inspect_series_progress,
    promote_series_to_on_progress,
    sync_series_buckets,
)


def _touch_vid(path, data=b"vid"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _make_ep_complete(out_dir, stem, incomplete_tr=False, with_review=False, with_render=True):
    per_ep = out_dir / "per_episode"
    hard = out_dir / "episodes_hardsub_id"
    per_ep.mkdir(parents=True, exist_ok=True)
    hard.mkdir(parents=True, exist_ok=True)
    seg = {"start": 0.0, "end": 1.0, "text_zh": "你好", "text_id": "" if incomplete_tr else "Halo"}
    (per_ep / f"{stem}_ocr.json").write_text(json.dumps({"episode": stem, "segments": [seg]}), encoding="utf-8")
    (per_ep / f"{stem}_id.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nHalo\n\n", encoding="utf-8")
    if with_review:
        (per_ep / f"{stem}_review.json").write_text("{}", encoding="utf-8")
    if with_render:
        (hard / f"{stem}_id_hardsub.mp4").write_bytes(b"mp4data")


def _load_colab_cfg(tmp_path, extra_replace=None):
    cfg = expand_includes((SRC / "cell_01_config.py").read_text(encoding="utf-8"), SHARED)
    with open(ROOT / "profiles.yaml", encoding="utf-8") as f:
        import yaml
        profs = yaml.safe_load(f)["profiles"]
    duanju = tmp_path / "duanju"
    duanju.mkdir(parents=True, exist_ok=True)
    profs["colab"]["episodes_dir"] = str(duanju / "input")
    profs["colab"]["base_out_dir"] = str(duanju / "output")
    cfg = cfg.replace("PROFILES = {}  # __PROFILES_JSON__", f"PROFILES = {repr(profs)}")
    cfg = cfg.replace('DUANJU_ROOT = "/content/drive/MyDrive/duanju"', f'DUANJU_ROOT = r"{duanju}"')
    if extra_replace:
        for old, new in extra_replace:
            cfg = cfg.replace(old, new)
    return cfg, duanju


def test_inspect_series_progress_waiting_onprogress_done(tmp_path):
    in_dir = tmp_path / "in" / "DramaA"
    out_dir = tmp_path / "out" / "DramaA"
    _touch_vid(in_dir / "ep01.mp4")
    _touch_vid(in_dir / "ep02.mp4")
    _touch_vid(in_dir / "ep03.mp4")

    # 1. No output folder -> WAITING
    p0 = inspect_series_progress(str(in_dir), str(out_dir))
    assert p0["status"] == "WAITING" and p0["total_eps"] == 3 and p0["has_artifacts"] is False

    # 2. Empty output folder + empty log-colab.txt -> still WAITING
    (out_dir / "per_episode").mkdir(parents=True)
    (out_dir / "log-colab.txt").write_text("hello", encoding="utf-8")
    assert inspect_series_progress(str(in_dir), str(out_dir))["status"] == "WAITING"

    # 3. Partial / 1 episode complete -> ON-PROGRESS (always evaluated against all 3 input videos)
    _make_ep_complete(out_dir, "ep01")
    p1 = inspect_series_progress(str(in_dir), str(out_dir))
    assert p1["status"] == "ON-PROGRESS" and p1["ocr_done"] == 1 and p1["render_done"] == 1

    # 4. All 3 episodes rendered + merged_all_id.srt, but missing merged_all_episodes_id_hardsub.mp4 -> ON-PROGRESS
    _make_ep_complete(out_dir, "ep02")
    _make_ep_complete(out_dir, "ep03")
    merged = out_dir / "merged"
    merged.mkdir(parents=True, exist_ok=True)
    (merged / "merged_all_id.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nHalo\n\n", encoding="utf-8")
    p2 = inspect_series_progress(str(in_dir), str(out_dir))
    assert p2["status"] == "ON-PROGRESS" and p2["merged_srt"] is True and p2["merged_video"] is False

    # 5. Any *_review.json blocks DONE
    _make_ep_complete(out_dir, "ep03", with_review=True)
    (merged / "merged_all_episodes_id_hardsub.mp4").write_bytes(b"fullmp4")
    assert inspect_series_progress(str(in_dir), str(out_dir))["status"] == "ON-PROGRESS"

    # 6. Clean all 3 + both merged files > 0 -> DONE
    (out_dir / "per_episode" / "ep03_review.json").unlink()
    p3 = inspect_series_progress(str(in_dir), str(out_dir))
    assert p3["status"] == "DONE" and p3["ocr_done"] == 3 and p3["tr_done"] == 3 and p3["render_done"] == 3


def test_discover_filter_and_sync_buckets_colab_and_kaggle(tmp_path):
    in_root = tmp_path / "input"
    out_root = tmp_path / "output"
    in_root.mkdir()
    out_root.mkdir()

    # Series A: new in root input -> WAITING (no output folder created)
    _touch_vid(in_root / "SeriesZ" / "ep01.mp4")

    # Series B: in root input with partial output -> ON-PROGRESS
    _touch_vid(in_root / "SeriesA" / "ep01.mp4")
    _touch_vid(in_root / "SeriesA" / "ep02.mp4")
    _make_ep_complete(out_root / "SeriesA", "ep01")

    # Series C: 100% done in legacy root -> DONE
    _touch_vid(in_root / "SeriesB" / "ep01.mp4")
    _make_ep_complete(out_root / "SeriesB", "ep01")
    (out_root / "SeriesB" / "merged").mkdir(parents=True, exist_ok=True)
    (out_root / "SeriesB" / "merged" / "merged_all_id.srt").write_text("srt", encoding="utf-8")
    (out_root / "SeriesB" / "merged" / "merged_all_episodes_id_hardsub.mp4").write_bytes(b"mp4")

    # Empty folder without videos must be ignored
    (in_root / "EmptyFolder").mkdir()

    res = sync_series_buckets(str(in_root), str(out_root), kaggle_mode=False)
    assert not res["conflicts"]
    assert (in_root / "WAITING" / "SeriesZ").is_dir()
    assert (in_root / "ON-PROGRESS" / "SeriesA").is_dir()
    assert (in_root / "DONE" / "SeriesB").is_dir()
    assert not (out_root / "WAITING").exists()
    assert (out_root / "ON-PROGRESS" / "SeriesA").is_dir()
    assert (out_root / "DONE" / "SeriesB").is_dir()

    # Order: ON-PROGRESS -> WAITING -> DONE
    entries = res["entries"]
    assert [(e["name"], e["status"]) for e in entries] == [
        ("SeriesA", "ON-PROGRESS"),
        ("SeriesZ", "WAITING"),
        ("SeriesB", "DONE"),
    ]
    assert len(filter_series_entries(entries, "Aktif (ON-PROGRESS + WAITING)")) == 2
    assert [e["name"] for e in filter_series_entries(entries, "DONE")] == ["SeriesB"]

    # Conflict protection: duplicate series in 2 input buckets must not overwrite
    _touch_vid(in_root / "DONE" / "SeriesA" / "ep01.mp4")
    res_conf = sync_series_buckets(str(in_root), str(out_root), kaggle_mode=False)
    assert "SeriesA" in res_conf["conflicts"]
    assert (in_root / "ON-PROGRESS" / "SeriesA" / "ep01.mp4").exists()
    assert (in_root / "DONE" / "SeriesA" / "ep01.mp4").exists()

    # Kaggle mode: 1-2 level read-only input, only output moves
    k_in = tmp_path / "k_in"
    k_out = tmp_path / "k_out"
    _touch_vid(k_in / "slug-a" / "DramaOne" / "ep01.mp4")
    _touch_vid(k_in / "slug-b" / "DramaOne" / "ep01.mp4")
    _touch_vid(k_in / "slug-direct" / "ep01.mp4")
    _make_ep_complete(k_out / "slug-direct", "ep01")
    k_res = sync_series_buckets(str(k_in), str(k_out), kaggle_mode=True, move_input=False, move_output=True)
    assert (k_in / "slug-a" / "DramaOne" / "ep01.mp4").exists()
    assert (k_out / "ON-PROGRESS" / "slug-direct").is_dir()
    assert not (k_out / "WAITING").exists()
    k_names = {e["name"] for e in k_res["entries"]}
    assert k_names == {"slug-a/DramaOne", "slug-b/DramaOne", "slug-direct"}


def test_cell_config_dropdown_guard_and_lifecycle_transitions(tmp_path):
    cfg, duanju = _load_colab_cfg(tmp_path)
    in_root = duanju / "input"
    out_root = duanju / "output"
    _touch_vid(in_root / "BetaDrama" / "ep01.mp4")

    # 1. DRAMA_NAME="" -> auto-sync puts BetaDrama in WAITING, no output folder yet, placeholder blocks Cell 3-9
    ns = {"__name__": "__main__"}
    exec(compile(cfg, "cfg", "exec"), ns)
    assert (in_root / "WAITING" / "BetaDrama").is_dir()
    assert not (out_root / "WAITING").exists()
    assert not (out_root / "ON-PROGRESS" / "BetaDrama").exists()
    assert ns["_SERIES_NEEDS_SELECTION"] is True
    with pytest.raises(RuntimeError, match="Series belum dipilih"):
        ns["require_series_selected"]("kalibrasi")

    # 2. Selecting WAITING series updates paths without creating empty output folder yet
    hit = ns["select_series"]("BetaDrama")
    assert hit["status"] == "WAITING"
    assert ns["_SERIES_NEEDS_SELECTION"] is False
    assert ns["DRAMA_NAME"] == "BetaDrama"
    assert not (out_root / "ON-PROGRESS" / "BetaDrama").exists()

    # 3. Selecting placeholder again re-arms guard
    ns["select_series"](SERIES_PLACEHOLDER)
    assert ns["_SERIES_NEEDS_SELECTION"] is True
    ns["select_series"]("BetaDrama")

    # 4. Promoting on Cell 3/4 moves input WAITING -> ON-PROGRESS and creates output/ON-PROGRESS/BetaDrama
    moved = ns["ensure_series_on_progress"]("kalibrasi")
    assert moved is True
    assert (in_root / "ON-PROGRESS" / "BetaDrama").is_dir()
    assert (out_root / "ON-PROGRESS" / "BetaDrama" / "per_episode").is_dir()
    assert ns["EPISODES_DIR"].endswith(os.path.join("ON-PROGRESS", "BetaDrama"))
    assert ns["BASE_OUT_DIR"].endswith(os.path.join("ON-PROGRESS", "BetaDrama"))

    # 5. Completing all outputs + merge video and running sync_active_series_done moves both to DONE
    _make_ep_complete(Path(ns["BASE_OUT_DIR"]), "ep01")
    (Path(ns["MERGED_DIR"]) / "merged_all_id.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nHalo\n\n", encoding="utf-8")
    (Path(ns["MERGED_DIR"]) / "merged_all_episodes_id_hardsub.mp4").write_bytes(b"mp4")
    ns["sync_active_series_done"]("merge_vid")
    assert (in_root / "DONE" / "BetaDrama").is_dir()
    assert (out_root / "DONE" / "BetaDrama").is_dir()
    assert ns["BASE_OUT_DIR"].endswith(os.path.join("DONE", "BetaDrama"))

    # 6. Manual DRAMA_NAME skips placeholder
    cfg_manual, _ = _load_colab_cfg(tmp_path, extra_replace=[('DRAMA_NAME = ""', 'DRAMA_NAME = "BetaDrama"')])
    ns_m = {"__name__": "__main__"}
    exec(compile(cfg_manual, "cfg_manual", "exec"), ns_m)
    assert ns_m["_SERIES_NEEDS_SELECTION"] is False
    assert ns_m["DRAMA_NAME"] == "BetaDrama"
    assert ns_m["EPISODES_DIR"].endswith(os.path.join("DONE", "BetaDrama"))


def test_series_sync_single_json_read_fast_done_and_skip_second_discover(tmp_path, monkeypatch):
    import shared.series_sync as ss

    in_dir = tmp_path / "in" / "DONE" / "DramaDone"
    out_dir = tmp_path / "out" / "DONE" / "DramaDone"
    _touch_vid(in_dir / "ep01.mp4")
    _touch_vid(in_dir / "ep02.mp4")
    _make_ep_complete(out_dir, "ep01")
    _make_ep_complete(out_dir, "ep02")
    (out_dir / "merged").mkdir(parents=True, exist_ok=True)
    (out_dir / "merged" / "merged_all_id.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nHalo\n\n", encoding="utf-8")
    (out_dir / "merged" / "merged_all_episodes_id_hardsub.mp4").write_bytes(b"mp4")

    load_calls = {"n": 0}
    orig_load = json.load

    def _counting_load(*a, **kw):
        load_calls["n"] += 1
        return orig_load(*a, **kw)

    monkeypatch.setattr(json, "load", _counting_load)

    # 1. Normal inspect_series_progress parses each _ocr.json at most once (2 episodes -> 2 loads, not 4)
    p_norm = inspect_series_progress(str(in_dir), str(out_dir), fast_done=False)
    assert p_norm["status"] == "DONE" and load_calls["n"] == 2

    # 2. fast_done=True skips json.load completely when all DONE artifacts exist
    load_calls["n"] = 0
    p_fast = inspect_series_progress(str(in_dir), str(out_dir), fast_done=True)
    assert p_fast["status"] == "DONE" and p_fast["tr_done"] == 2 and load_calls["n"] == 0

    # 3. sync_series_buckets skips 2nd discover_series when nothing moved
    discover_calls = {"n": 0}
    orig_discover = ss.discover_series

    def _counting_discover(*a, **kw):
        discover_calls["n"] += 1
        return orig_discover(*a, **kw)

    monkeypatch.setattr(ss, "discover_series", _counting_discover)
    res = ss.sync_series_buckets(str(tmp_path / "in"), str(tmp_path / "out"), kaggle_mode=False)
    assert not res["moved_input"] and not res["moved_output"]
    assert discover_calls["n"] == 1

    # 4. sync_active_series_done preserves unrelated entries in _SERIES_ENTRIES
    cfg, duanju = _load_colab_cfg(tmp_path / "cfg_preserve")
    _touch_vid(duanju / "input" / "WAITING" / "OtherSeries" / "ep01.mp4")
    _touch_vid(duanju / "input" / "ON-PROGRESS" / "TargetSeries" / "ep01.mp4")
    _make_ep_complete(duanju / "output" / "ON-PROGRESS" / "TargetSeries", "ep01")
    (duanju / "output" / "ON-PROGRESS" / "TargetSeries" / "merged").mkdir(parents=True, exist_ok=True)
    (duanju / "output" / "ON-PROGRESS" / "TargetSeries" / "merged" / "merged_all_id.srt").write_text("srt", encoding="utf-8")
    (duanju / "output" / "ON-PROGRESS" / "TargetSeries" / "merged" / "merged_all_episodes_id_hardsub.mp4").write_bytes(b"mp4")

    ns = {"__name__": "__main__"}
    exec(compile(cfg, "cfg_preserve", "exec"), ns)
    ns["select_series"]("TargetSeries")
    assert len(ns["_SERIES_ENTRIES"]) == 2
    ns["sync_active_series_done"]("merge_vid")
    names = {e["name"] for e in ns["_SERIES_ENTRIES"]}
    assert names == {"OtherSeries", "TargetSeries"}


def test_inspect_series_progress_softsub_mkv_done_without_per_ep_mp4(tmp_path):
    in_dir = tmp_path / "in" / "SoftDrama"
    out_dir = tmp_path / "out" / "SoftDrama"
    in_dir.mkdir(parents=True)
    (out_dir / "per_episode").mkdir(parents=True)
    (out_dir / "episodes_hardsub_id").mkdir(parents=True)
    (out_dir / "merged").mkdir(parents=True)

    for idx in (1, 2):
        stem = f"{idx:03d}"
        (in_dir / f"{stem}.mp4").write_bytes(b"mp4")
        (out_dir / "per_episode" / f"{stem}_ocr.json").write_text(
            json.dumps({"episode": stem, "segments": [{"start": 0.1, "end": 1.0, "text_zh": "你好", "text_id": "Halo"}]}),
            encoding="utf-8",
        )
        (out_dir / "per_episode" / f"{stem}_id.srt").write_text("1\n00:00:00,100 --> 00:00:01,000\nHalo\n", encoding="utf-8")

    (out_dir / "merged" / "SoftDrama - Full ID.srt").write_text("srt", encoding="utf-8")
    (out_dir / "merged" / "SoftDrama - Full ID Softsub.mkv").write_bytes(b"mkv")

    info = inspect_series_progress(str(in_dir), str(out_dir), fast_done=True)
    assert info["status"] == "DONE"
    assert info["merged_srt"] is True
    assert info["merged_video"] is True
    assert info["render_done"] == 2


def test_inspect_series_progress_softsub_mkv_done_without_merged_srt(tmp_path):
    in_dir = tmp_path / "in" / "SoftOnly"
    out_dir = tmp_path / "out" / "SoftOnly"
    in_dir.mkdir(parents=True)
    (out_dir / "per_episode").mkdir(parents=True)
    (out_dir / "episodes_hardsub_id").mkdir(parents=True)
    (out_dir / "merged").mkdir(parents=True)

    for idx in (1, 2):
        stem = f"{idx:03d}"
        (in_dir / f"{stem}.mp4").write_bytes(b"mp4")
        (out_dir / "per_episode" / f"{stem}_ocr.json").write_text(
            json.dumps({"episode": stem, "segments": [{"start": 0.1, "end": 1.0, "text_zh": "你好", "text_id": "Halo"}]}),
            encoding="utf-8",
        )
        (out_dir / "per_episode" / f"{stem}_id.srt").write_text("1\n00:00:00,100 --> 00:00:01,000\nHalo\n", encoding="utf-8")

    # Softsub MKV alone (no Full ID.srt) is self-contained -> DONE
    mkv = out_dir / "merged" / "SoftOnly - Full ID Softsub.mkv"
    mkv.write_bytes(b"mkv")
    for fast in (False, True):
        info = inspect_series_progress(str(in_dir), str(out_dir), fast_done=fast)
        assert info["status"] == "DONE"
        assert info["merged_video"] is True
        assert info["merged_srt"] is False
        assert info["render_done"] == 2

    # Hardsub MP4 without Full ID.srt stays ON-PROGRESS
    mkv.unlink()
    (out_dir / "merged" / "SoftOnly - Full ID Hardsub.mp4").write_bytes(b"mp4")
    for idx in (1, 2):
        (out_dir / "episodes_hardsub_id" / f"{idx:03d}_id_hardsub.mp4").write_bytes(b"mp4")
    info_hs = inspect_series_progress(str(in_dir), str(out_dir), fast_done=True)
    assert info_hs["status"] == "ON-PROGRESS"
    assert info_hs["merged_video"] is True
    assert info_hs["merged_srt"] is False

