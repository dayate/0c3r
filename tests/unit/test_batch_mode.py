import json
import os
import sys

import pytest

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(BASE, "notebook", "src")
SHARED = os.path.join(SRC, "shared")
for p in (SRC, SHARED):
    if p not in sys.path:
        sys.path.insert(0, p)

import batch_runner  # noqa: E402
from batch_runner import (  # noqa: E402
    check_series_completeness,
    normalize_batch_stages,
    resolve_batch_queue,
    run_batch_pipeline,
)
from media import cleanup_local_episodes, local_episodes_dir, series_local_slug  # noqa: E402
from multisub import is_latin_ocr_noise  # noqa: E402
import nb_runtime  # noqa: E402


def _read_expanded(cell_name):
    from build_colab_nb import expand_includes
    with open(os.path.join(SRC, cell_name), encoding="utf-8") as f:
        return expand_includes(f.read(), SHARED)


def test_local_episode_isolation_and_cleanup(tmp_path):
    assert series_local_slug("") == ""
    assert series_local_slug("Seri A") != series_local_slug("Seri-A")

    flat = local_episodes_dir(str(tmp_path / "local"), "")
    assert flat == os.path.join(str(tmp_path / "local"), "episodes")

    dir_a = local_episodes_dir(str(tmp_path / "local"), "Seri A")
    dir_b = local_episodes_dir(str(tmp_path / "local"), "Seri-A")
    assert dir_a != dir_b
    assert os.path.dirname(dir_a) == flat

    os.makedirs(dir_a, exist_ok=True)
    os.makedirs(dir_b, exist_ok=True)
    ep_a = os.path.join(dir_a, "001.mp4")
    ep_b = os.path.join(dir_b, "001.mp4")
    open(ep_a, "wb").write(b"123456")
    open(ep_b, "wb").write(b"abcdef")

    ok_empty, freed_empty = cleanup_local_episodes(str(tmp_path / "local"), "")
    assert ok_empty is False and freed_empty == 0
    assert os.path.exists(ep_a) and os.path.exists(ep_b)

    ok_a, freed_a = cleanup_local_episodes(str(tmp_path / "local"), "Seri A")
    assert ok_a is True and freed_a == 6
    assert not os.path.exists(dir_a)
    assert os.path.exists(ep_b)


def test_lazy_debug_log_no_empty_blocks(tmp_path):
    cfg_src = _read_expanded("cell_01_config.py")
    dbg_src = _read_expanded("cell_01c_debug_log.py")

    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    out_c = tmp_path / "out_c"
    out_a.mkdir()
    out_b.mkdir()
    out_c.mkdir()

    ns = {"__name__": "__main__", "MAX_EPISODES": 0, "BASE_OUT_DIR": str(out_a)}
    exec(compile(cfg_src, "cfg", "exec"), ns)
    ns["BASE_OUT_DIR"] = str(out_a)

    orig_out, orig_err = sys.stdout, sys.stderr
    try:
        exec(compile(dbg_src, "dbg", "exec"), ns)
        assert (out_a / "log-colab.txt").exists()

        # Rotate to out_b without writing anything -> no file created
        ns["BASE_OUT_DIR"] = str(out_b)
        ns["_sync_debug_log_dir"]()
        assert not (out_b / "log-colab.txt").exists()

        # Pause & resume on out_b without writing -> still no file created
        was = ns["_pause_debug_log"]()
        assert was is True
        ns["_resume_debug_log"](was)
        assert not (out_b / "log-colab.txt").exists()

        # Rotate to out_c and write via dlog -> file opens lazily & records message
        ns["BASE_OUT_DIR"] = str(out_c)
        ns["_sync_debug_log_dir"]()
        assert not (out_c / "log-colab.txt").exists()
        ns["dlog"]("[batch] baris nyata pertama")
        assert (out_c / "log-colab.txt").exists()
        ns["stop_debug_log"](quiet=True)
    finally:
        sys.stdout, sys.stderr = orig_out, orig_err

    assert not (out_b / "log-colab.txt").exists()
    txt_c = (out_c / "log-colab.txt").read_text(encoding="utf-8")
    assert "[batch] baris nyata pertama" in txt_c
    assert "debug-log berhenti" in txt_c


def test_tightened_latin_ocr_noise():
    for noisy in ("4 Go 7 PQRD 8", "8 ruv 0", "pqrdx", "bcdfg"):
        assert is_latin_ocr_noise(noisy) is True, noisy
    for valid in ("2 to 3", "1 vs 2", "100 USD", "2025 01", "ALSURR 120.", "Hello world", "Perfect", "restaurant"):
        assert is_latin_ocr_noise(valid) is False, valid


def test_batch_queue_and_stage_normalization():
    entries = [
        {"key": "Seri1", "name": "Seri1", "status": "ON-PROGRESS", "conflict": False},
        {"key": "Seri2", "name": "Seri2", "status": "WAITING", "conflict": False},
        {"key": "Seri3", "name": "Seri3", "status": "DONE", "conflict": False},
        {"key": "SeriBad", "name": "SeriBad", "status": "ON-PROGRESS", "conflict": True},
    ]

    q_active, w1 = resolve_batch_queue(entries, "ALL_ACTIVE")
    assert [e["key"] for e in q_active] == ["Seri1", "Seri2"]
    assert any("SeriBad" in w for w in w1)

    q_waiting, w_wait = resolve_batch_queue(entries, "ALL_WAITING")
    assert [e["key"] for e in q_waiting] == ["Seri2"]
    assert any("SeriBad" in w for w in w_wait)

    q_all, _ = resolve_batch_queue(entries, "ALL")
    assert [e["key"] for e in q_all] == ["Seri1", "Seri2", "Seri3"]

    q_pick, w2 = resolve_batch_queue(entries, ["Seri3", "Seri1", "TidakAda", "SeriBad"])
    assert [e["key"] for e in q_pick] == ["Seri3", "Seri1"]
    assert len(w2) == 2

    assert normalize_batch_stages(None) == ["calibrate", "ocr", "translate", "render", "merge_srt", "merge_vid"]
    assert normalize_batch_stages(["merge_vid", "ocr", "ocr"]) == ["ocr", "merge_vid"]
    with pytest.raises(ValueError):
        normalize_batch_stages(["ocr", "unknown_stage"])


def _setup_mock_series_env(tmp_path, names=("S1", "S2"), ep_count=1):
    in_root = tmp_path / "input"
    out_root = tmp_path / "output"
    local_root = tmp_path / "local"
    entries = []
    for nm in names:
        ep_dir = in_root / "WAITING" / nm
        ep_dir.mkdir(parents=True, exist_ok=True)
        for i in range(1, ep_count + 1):
            (ep_dir / f"ep{i:02d}.mp4").write_bytes(b"mp4")
        entries.append({
            "key": nm,
            "name": nm,
            "status": "WAITING",
            "conflict": False,
            "input_dir": str(ep_dir),
            "output_dir": str(out_root / "ON-PROGRESS" / nm),
        })

    ns = {
        "MAX_EPISODES": 200,
        "LOCAL_DIR": str(local_root),
        "_SERIES_ENTRIES": entries,
        "_SHAPE_CACHE": {"stale": (1, 1)},
        "STAGE_TIMES": {"ocr": 99.0},
        "DROPPED": {"ep": 1},
        "LINES": {"ep": 1},
        "FAILED_EPISODES": ["old"],
        "_get_series_roots": lambda: (str(in_root), str(out_root), False),
    }
    by_key = {e["key"]: e for e in entries}

    def select_series(key):
        e = by_key[key]
        out_dir = e["output_dir"]
        ns["DRAMA_NAME"] = e["name"]
        ns["EPISODES_DIR"] = e["input_dir"]
        ns["BASE_OUT_DIR"] = out_dir
        ns["PER_EP_DIR"] = os.path.join(out_dir, "per_episode")
        ns["HARDSUB_EP_DIR"] = os.path.join(out_dir, "episodes_hardsub_id")
        ns["MERGED_DIR"] = os.path.join(out_dir, "merged")
        ns["WORK_DIR"] = os.path.join(out_dir, "work")
        for d in (ns["PER_EP_DIR"], ns["HARDSUB_EP_DIR"], ns["MERGED_DIR"], ns["WORK_DIR"]):
            os.makedirs(d, exist_ok=True)
        return e

    ns["select_series"] = select_series
    return ns, entries, out_root, local_root


def _write_complete_artifacts(ns, ep_stem="ep01", include_render=True):
    with open(os.path.join(ns["PER_EP_DIR"], f"{ep_stem}_ocr.json"), "w", encoding="utf-8") as f:
        json.dump({"segments": [{"start": 0.0, "end": 1.0, "text_zh": "你好", "text_id": "Halo"}]}, f)
    with open(os.path.join(ns["PER_EP_DIR"], f"{ep_stem}_id.srt"), "w", encoding="utf-8") as f:
        f.write("1\n00:00:00,000 --> 00:00:01,000\nHalo\n")
    if include_render:
        with open(os.path.join(ns["HARDSUB_EP_DIR"], f"{ep_stem}_id_hardsub.mp4"), "wb") as f:
            f.write(b"hardsub")


def test_run_batch_pipeline_orders_retry_and_error_handling(tmp_path):
    # 1. series_first + local cleanup + summary
    ns, _entries, out_root, local_root = _setup_mock_series_env(tmp_path / "sf", names=("S1", "S2"))
    calls = []

    def runner_sf(target_ns, stg):
        calls.append((target_ns["DRAMA_NAME"], stg))
        assert target_ns["_BATCH_NON_INTERACTIVE"] is True
        if stg == "extract" or stg == "ocr":
            loc = local_episodes_dir(target_ns["LOCAL_DIR"], target_ns["DRAMA_NAME"])
            os.makedirs(loc, exist_ok=True)
            open(os.path.join(loc, "ep01.mp4"), "wb").write(b"cached")
        if stg == "render":
            _write_complete_artifacts(target_ns, include_render=True)

    summary = run_batch_pipeline(
        ns,
        selection="ALL_ACTIVE",
        order="series_first",
        stage_runner=runner_sf,
    )
    assert ns.get("_BATCH_NON_INTERACTIVE") is False
    assert [r["status"] for r in summary["series"]] == ["DONE", "DONE"]
    assert calls[:6] == [("S1", s) for s in ("calibrate", "ocr", "translate", "render", "merge_srt", "merge_vid")]
    assert calls[6:] == [("S2", s) for s in ("calibrate", "ocr", "translate", "render", "merge_srt", "merge_vid")]
    assert not os.path.exists(local_episodes_dir(str(local_root), "S1"))
    assert not os.path.exists(local_episodes_dir(str(local_root), "S2"))
    assert (out_root / "batch_summary.json").exists()

    # 2. stage_first
    ns2, _, _, _ = _setup_mock_series_env(tmp_path / "stf", names=("S1", "S2"))
    calls2 = []

    def runner_stf(target_ns, stg):
        calls2.append((target_ns["DRAMA_NAME"], stg))
        if stg == "render":
            _write_complete_artifacts(target_ns, include_render=True)

    summary2 = run_batch_pipeline(
        ns2,
        selection="ALL_ACTIVE",
        order="stage_first",
        stage_runner=runner_stf,
    )
    assert [r["status"] for r in summary2["series"]] == ["DONE", "DONE"]
    assert calls2[:4] == [("S1", "calibrate"), ("S2", "calibrate"), ("S1", "ocr"), ("S2", "ocr")]

    # 3. auto-retry 1x recovers S1, while S2 stays INCOMPLETE and skips merge_vid
    ns3, _, _, _ = _setup_mock_series_env(tmp_path / "ret", names=("S1", "S2"))
    calls3 = []

    def runner_ret(target_ns, stg):
        dn = target_ns["DRAMA_NAME"]
        calls3.append((dn, stg))
        if stg == "render":
            _write_complete_artifacts(target_ns, include_render=False)
        elif stg == "retry" and dn == "S1":
            _write_complete_artifacts(target_ns, include_render=True)

    summary3 = run_batch_pipeline(
        ns3,
        selection="ALL_ACTIVE",
        order="series_first",
        stage_runner=runner_ret,
    )
    rec_s1, rec_s2 = summary3["series"]
    assert rec_s1["status"] == "DONE" and rec_s1["retry_ran"] is True
    assert ("S1", "retry") in calls3 and ("S1", "merge_vid") in calls3
    assert rec_s2["status"] == "INCOMPLETE" and rec_s2["retry_ran"] is True
    assert ("S2", "retry") in calls3 and ("S2", "merge_vid") not in calls3

    # 4. continue-on-error: S1 raises -> ERROR, S2 still runs -> DONE
    ns4, _, _, _ = _setup_mock_series_env(tmp_path / "err", names=("S1", "S2"))

    def runner_err(target_ns, stg):
        if target_ns["DRAMA_NAME"] == "S1" and stg == "ocr":
            raise RuntimeError("boom S1")
        if stg == "render":
            _write_complete_artifacts(target_ns, include_render=True)

    summary4 = run_batch_pipeline(
        ns4,
        selection="ALL_ACTIVE",
        order="series_first",
        stage_runner=runner_err,
    )
    assert summary4["series"][0]["status"] == "ERROR"
    assert "boom S1" in summary4["series"][0]["error"]
    assert summary4["series"][1]["status"] == "DONE"


def test_nb_runtime_run_batch_non_interactive():
    ns = {"__name__": "__main__", "BATCH_SERIES": []}
    nb_runtime.run_batch(ns)
    assert callable(ns["run_batch_pipeline"])
    assert callable(ns["build_batch_ui"])


def test_batch_tqdm_proxy_and_postfix_refresh_false(tmp_path):
    import ast
    import contextlib
    import io
    import tqdm as tqdm_mod

    # 1. Every set_postfix_str(...) call in stage cells uses refresh=False
    for fname in (
        "cell_03_extract.py",
        "cell_04_ocr.py",
        "cell_05_whisper.py",
        "cell_06_translate.py",
        "cell_07_render.py",
    ):
        tree = ast.parse(open(os.path.join(SRC, fname), encoding="utf-8").read(), filename=fname)
        calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "set_postfix_str"
        ]
        assert calls, f"no set_postfix_str in {fname}"
        for call in calls:
            kw_map = {kw.arg: kw.value for kw in call.keywords}
            assert "refresh" in kw_map and isinstance(kw_map["refresh"], ast.Constant) and kw_map["refresh"].value is False, (
                f"{fname}:{call.lineno} missing refresh=False"
            )

    # 2. _BatchTqdm captures events without writing \r to stderr and restores tqdm.tqdm
    ns, _, _, _ = _setup_mock_series_env(tmp_path, names=("S1",))
    orig_tqdm = tqdm_mod.tqdm
    prog_events = []
    status_events = []
    err_buf = io.StringIO()

    def runner_tqdm(target_ns, stg):
        if stg == "ocr":
            for ep in tqdm_mod.tqdm(["ep1", "ep2", "ep3"], desc="[ocr]", total=3, mininterval=0.0):
                pass
            bar = tqdm_mod.tqdm(total=2, desc="[tr]", mininterval=0.0)
            bar.set_postfix_str("ep1 OK", refresh=False)
            bar.update(1)
            bar.set_postfix_str("ep2 OK", refresh=False)
            bar.update(1)
            bar.close()
        if stg == "render":
            _write_complete_artifacts(target_ns, include_render=True)

    with contextlib.redirect_stderr(err_buf):
        summary = run_batch_pipeline(
            ns,
            selection="ALL_ACTIVE",
            order="series_first",
            stages=["ocr", "render"],
            stage_runner=runner_tqdm,
            progress_cb=prog_events.append,
            status_cb=status_events.append,
        )

    assert tqdm_mod.tqdm is orig_tqdm
    assert summary["series"][0]["status"] == "DONE"
    assert err_buf.getvalue() == ""
    assert any(ev["desc"] == "[ocr]" and ev["n"] == 3 and ev["done"] is True for ev in prog_events)
    assert any(ev["desc"] == "[tr]" and ev["n"] == 2 and ev["postfix"] == "ep2 OK" and ev["done"] is True for ev in prog_events)
    assert [s["stage"] for s in status_events] == ["ocr", "render", "done"]


def test_ensure_series_updates_entries_and_select_series_resolves_done(tmp_path):
    duanju = tmp_path / "duanju"
    wait_ep = duanju / "input" / "WAITING" / "DramaX"
    wait_ep.mkdir(parents=True)
    (wait_ep / "001.mp4").write_bytes(b"mp4")
    (duanju / "output").mkdir(parents=True)

    cfg_src = _read_expanded("cell_01_config.py")
    ns = {
        "__name__": "__main__",
        "MAX_EPISODES": 0,
        "DUANJU_ROOT": str(duanju),
        "EPISODES_DIR": str(wait_ep),
        "BASE_OUT_DIR": str(duanju / "output" / "ON-PROGRESS" / "DramaX"),
    }
    exec(compile(cfg_src, "cfg_sync", "exec"), ns)
    ns["DUANJU_ROOT"] = str(duanju)
    ns["_get_series_roots"] = lambda plat=None: (str(duanju / "input"), str(duanju / "output"), False)
    ns["sync_all_series"](quiet=True)
    ns["select_series"]("DramaX")
    assert ns["_SERIES_ENTRIES"][0]["status"] == "WAITING"

    ns["ensure_series_on_progress"]("calibrate")
    entry = ns["_SERIES_ENTRIES"][0]
    assert entry["status"] == "ON-PROGRESS"
    assert entry["input_dir"].endswith(os.path.join("ON-PROGRESS", "DramaX"))
    assert entry["output_dir"].endswith(os.path.join("ON-PROGRESS", "DramaX"))

    # Simulate another session moving DramaX to DONE while _SERIES_ENTRIES still holds old ON-PROGRESS paths
    done_in = duanju / "input" / "DONE" / "DramaX"
    done_out = duanju / "output" / "DONE" / "DramaX"
    done_in.parent.mkdir(parents=True, exist_ok=True)
    done_out.parent.mkdir(parents=True, exist_ok=True)
    os.replace(entry["input_dir"], done_in)
    os.replace(entry["output_dir"], done_out)

    hit = ns["select_series"]("DramaX")
    assert hit["status"] == "DONE"
    assert os.path.abspath(ns["EPISODES_DIR"]) == os.path.abspath(done_in)
    assert os.path.abspath(ns["BASE_OUT_DIR"]) == os.path.abspath(done_out)
    assert not (duanju / "output" / "ON-PROGRESS" / "DramaX").exists()


def test_merge_vid_skips_when_already_merged(tmp_path, monkeypatch):
    import subprocess
    cfg_src = _read_expanded("cell_01_config.py")
    merge_src = _read_expanded("cell_09_merge_vid.py")

    out_dir = tmp_path / "out"
    hard_dir = out_dir / "episodes_hardsub_id"
    merged_dir = out_dir / "merged"
    work_dir = out_dir / "work"
    hard_dir.mkdir(parents=True)
    merged_dir.mkdir(parents=True)
    work_dir.mkdir(parents=True)

    ep_mp4 = hard_dir / "ep01_id_hardsub.mp4"
    ep_mp4.write_bytes(b"ep")
    merged_mp4 = merged_dir / "merged_all_episodes_id_hardsub.mp4"
    merged_mp4.write_bytes(b"merged-ok")
    os.utime(ep_mp4, (1000, 1000))
    os.utime(merged_mp4, (2000, 2000))

    ns = {"__name__": "__main__", "MAX_EPISODES": 0}
    exec(compile(cfg_src, "cfg_m", "exec"), ns)
    ns["MAX_EPISODES"] = 200
    ns["HARDSUB_EP_DIR"] = str(hard_dir)
    ns["MERGED_DIR"] = str(merged_dir)
    ns["WORK_DIR"] = str(work_dir)
    ns["_SERIES_NEEDS_SELECTION"] = False

    ran = []
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: ran.append(a))
    exec(compile(merge_src, "merge_skip", "exec"), ns)
    assert ran == []
    assert not (work_dir / "hardsub_concat.txt").exists()


def test_extract_fast_skip_avoids_probe(tmp_path):
    cfg_src = _read_expanded("cell_01_config.py")
    ext_src = _read_expanded("cell_03_extract.py")

    eps = tmp_path / "eps"
    out = tmp_path / "out"
    eps.mkdir()
    (out / "per_episode").mkdir(parents=True)
    vid = eps / "ep01.mp4"
    vid.write_bytes(b"video")

    ns = {"__name__": "__main__", "MAX_EPISODES": 0, "EPISODES_DIR": str(eps), "BASE_OUT_DIR": str(out)}
    exec(compile(cfg_src, "cfg_e", "exec"), ns)
    ns["PER_EP_DIR"] = str(out / "per_episode")
    exec(compile(ext_src, "ext_skip", "exec"), ns)

    with open(out / "per_episode" / "ep01_ocr.json", "w", encoding="utf-8") as f:
        json.dump({"fingerprint": ns["ocr_fingerprint"](), "duration": 42.5, "width": 1080, "height": 1920, "segments": []}, f)

    ns["probe"] = lambda _p: (_ for _ in ()).throw(AssertionError("probe should not be called on fast skip"))
    lv, dur, vw, vh = ns["extract_episode"](str(vid), 1, 1)
    assert lv == str(vid) and dur == 42.5 and (vw, vh) == (1080, 1920)


def test_batch_stops_debug_log_and_writes_incremental_summary(tmp_path):
    ns, _, out_root, _ = _setup_mock_series_env(tmp_path, names=("S1", "S2"))
    stop_calls = []
    mid_snapshots = []

    ns["stop_debug_log"] = lambda quiet=False: stop_calls.append(quiet)

    def runner_inc(target_ns, stg):
        if target_ns["DRAMA_NAME"] == "S2" and stg == "ocr":
            snap = json.loads((out_root / "batch_summary.json").read_text(encoding="utf-8"))
            mid_snapshots.append(snap)
        if stg == "render":
            _write_complete_artifacts(target_ns, include_render=True)

    summary = run_batch_pipeline(
        ns,
        selection="ALL_ACTIVE",
        order="series_first",
        stages=["ocr", "render", "merge_srt", "merge_vid"],
        stage_runner=runner_inc,
    )
    assert len(stop_calls) >= 3
    assert mid_snapshots and mid_snapshots[0]["in_progress"] is True
    assert mid_snapshots[0]["series"][0]["status"] == "DONE"
    final_disk = json.loads((out_root / "batch_summary.json").read_text(encoding="utf-8"))
    assert final_disk["in_progress"] is False
    assert summary["in_progress"] is False




def test_tqdm_patch_uses_class_not_function():
    # huggingface_hub mengevaluasi `base_tqdm | None` saat import; pengganti
    # fungsi membuat import itu meledak, pengganti kelas aman.
    import tqdm as tqdm_mod

    orig = tqdm_mod.tqdm
    events = []
    ns = {}
    with batch_runner._patch_tqdm_for_batch(ns, events.append):
        assert isinstance(tqdm_mod.tqdm, type)
        _ = tqdm_mod.tqdm | None  # anotasi ala huggingface_hub
        bar = tqdm_mod.tqdm(total=2, desc="[uji]")
        bar.update(2)
        bar.close()
    assert tqdm_mod.tqdm is orig
    assert events and events[-1]["done"] is True


def test_patch_tqdm_filters_third_party_and_dedups_done():
    import tqdm as tqdm_mod

    events = []
    ns = {}
    with batch_runner._patch_tqdm_for_batch(ns, events.append):
        hf_bar = tqdm_mod.tqdm(total=10, desc="Fetching 10 files")
        hf_bar.update(10)
        hf_bar.close()
        assert events == []

        ocr_bar = tqdm_mod.tqdm(total=2, desc="[ocr]")
        ocr_bar.update(2)
        ocr_bar.close()
        ocr_bar.close()
    assert [e["done"] for e in events] == [False, True]
    assert events[-1]["n"] == 2 and events[-1]["total"] == 2


def test_run_batch_pipeline_offset_and_suppressed_summary(tmp_path, capsys):
    ns, _entries, _out_root, _local_root = _setup_mock_series_env(tmp_path / "off", names=("S1",))

    def runner_ok(target_ns, stg):
        if stg == "render":
            _write_complete_artifacts(target_ns, include_render=True)

    run_batch_pipeline(
        ns,
        selection="ALL_ACTIVE",
        order="series_first",
        stages=["ocr", "render"],
        stage_runner=runner_ok,
        print_summary=False,
        emit_done=False,
        series_index_offset=1,
        series_total_override=5,
    )
    out = capsys.readouterr().out
    assert "[2/5] Series: S1" in out
    assert "RINGKASAN BATCH MODE" not in out


def test_check_series_completeness_softsub_srt_does_not_require_ass(tmp_path):
    ep_dir = tmp_path / "eps"
    per_ep = tmp_path / "per_ep"
    hard_dir = tmp_path / "hard"
    for d in (ep_dir, per_ep, hard_dir):
        d.mkdir()
    for idx in (1, 2):
        stem = f"{idx:03d}"
        (ep_dir / f"{stem}.mp4").write_bytes(b"mp4")
        (per_ep / f"{stem}_ocr.json").write_text(
            json.dumps({"episode": stem, "segments": [{"start": 0.1, "end": 1.0, "text_zh": "你好", "text_id": "Halo"}]}),
            encoding="utf-8",
        )
        (per_ep / f"{stem}_id.srt").write_text("1\n00:00:00,100 --> 00:00:01,000\nHalo\n", encoding="utf-8")

    # Default SRT mode (explicit or omitted SOFTSUB_CODEC) passes without .ass or .mp4
    for extra in ({"SOFTSUB_CODEC": "srt"}, {}):
        ns_srt = {
            "EPISODES_DIR": str(ep_dir),
            "PER_EP_DIR": str(per_ep),
            "HARDSUB_EP_DIR": str(hard_dir),
            "MAX_EPISODES": 10,
            "OUTPUT_FORMAT": "softsub",
            "KEEP_PER_EPISODE_MKV": False,
            **extra,
        }
        comp = check_series_completeness(ns_srt, require_ocr=True, require_translate=True, require_render=True)
        assert comp["ok"] is True
        assert comp["missing_render"] == []

    # ASS mode still requires *_id.ass
    ns_ass = {
        "EPISODES_DIR": str(ep_dir),
        "PER_EP_DIR": str(per_ep),
        "HARDSUB_EP_DIR": str(hard_dir),
        "MAX_EPISODES": 10,
        "OUTPUT_FORMAT": "softsub",
        "SOFTSUB_CODEC": "ass",
        "KEEP_PER_EPISODE_MKV": False,
    }
    comp_ass = check_series_completeness(ns_ass, require_ocr=True, require_translate=True, require_render=True)
    assert comp_ass["ok"] is False
    assert len(comp_ass["missing_render"]) == 2
    for idx in (1, 2):
        (per_ep / f"{idx:03d}_id.ass").write_text("[Script Info]\n", encoding="utf-8")
    comp_ass_ok = check_series_completeness(ns_ass, require_ocr=True, require_translate=True, require_render=True)
    assert comp_ass_ok["ok"] is True
    assert comp_ass_ok["missing_render"] == []
