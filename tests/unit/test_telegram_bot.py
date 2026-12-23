import os
import sys
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPTS = os.path.join(ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import telegram_bot as tb  # noqa: E402


def test_parse_log_file_merge_norm_done_and_incomplete(tmp_path):
    log_p = tmp_path / "run-20261223-094604.log"
    log_p.write_text(
        "\n".join([
            "[cli] [1/2] Suara Pasang Bertemu Angin Senja | stage=merge_vid",
            "[merge-norm] 40/70 (57%) | elapsed 377s | ETA 283s",
            "  [drive] upload Suara Pasang Bertemu Angin Senja - Full ID Softsub.mkv: 100% (682.6 MB)",
            "  [drive] push Suara Pasang Bertemu Angin Senja -> in=DONE, out=DONE (2 file, 46.1s)",
            "[cli] [2/2] Sulitnya Menggapai Cabang Ibu Kota | stage=render",
            "[batch] Sulitnya Menggapai Cabang Ibu Kota: masih belum lengkap setelah retry — lewati merge_vid dan pertahankan di ON-PROGRESS",
            "[cli] Batch selesai.",
            "[colab] Session terminated.",
        ]),
        encoding="utf-8",
    )
    info = tb.parse_log_file(str(log_p), tail_n=10)
    assert info["batch_done"] is True
    assert info["session_stopped"] is True
    assert info["has_incomplete"] is True
    by_name = {r["name"]: r for r in info["series_outcomes"]}
    assert by_name["Suara Pasang Bertemu Angin Senja"]["status"] == "DONE"
    assert by_name["Suara Pasang Bertemu Angin Senja"]["size"] == "682.6 MB"
    assert by_name["Sulitnya Menggapai Cabang Ibu Kota"]["status"] == "INCOMPLETE"
    assert by_name["Sulitnya Menggapai Cabang Ibu Kota"]["note"] == "lewati merge_vid"

    # Verify [merge-norm] progress bar + ETA 283s formatting
    log_m = tmp_path / "run-20261223-100000.log"
    log_m.write_text(
        "[cli] [1/1] Drama Uji | stage=merge_vid\n"
        "[merge-norm] 40/70 (57%) | elapsed 377s | ETA 283s\n",
        encoding="utf-8",
    )
    im = tb.parse_log_file(str(log_m))
    assert im["progress_label"] == "merge-norm"
    assert im["progress_frac"] == "40/70"
    assert im["progress_pct"] == "57%"
    assert "ETA 4m 43d" in tb._compact_progress_detail(im["progress_detail"])


def test_parse_run_args_all_v3_options(monkeypatch):
    bot = tb.SubaTelegramBot("dummy", [1])
    calls = {"n": 0}

    def _fake_list(force=False):
        calls["n"] += 1
        if not force:
            return "1 | ON-PROGRESS | Drama Satu |\n", {"1": "Drama Satu"}
        return (
            "1 | ON-PROGRESS | Drama Satu |\n2 | DONE | Drama Dua |\n",
            {"1": "Drama Satu", "2": "Drama Dua"},
        )

    monkeypatch.setattr(bot, "get_series_list", _fake_list)
    cmd = bot._parse_run_args([
        "series=1,2", "done", "stages=merge_vid", "hardsub", "source=hybrid",
        "perep", "noasr", "720p", "keep", "max=5",
    ])
    assert calls["n"] == 2  # auto-refreshed when #2 missing from cache
    assert "--series" in cmd and "Drama Satu" in cmd and "Drama Dua" in cmd
    assert "--include-done" in cmd
    assert "--stages" in cmd and "merge_vid" in cmd
    assert "--hardsub" in cmd
    assert "--hardsub-source" in cmd and "hybrid" in cmd
    assert "--per-episode-mkv" in cmd
    assert "--no-asr" in cmd
    assert "--720p" in cmd
    assert "--keep" in cmd
    assert "--max-episodes" in cmd and "5" in cmd

    cmd_ass = bot._parse_run_args(["all", "ass"])
    assert cmd_ass == [tb.SUBA_BIN, "run", "--series", "ALL_ACTIVE", "--softsub-codec", "ass"]

    with pytest.raises(ValueError):
        bot._parse_run_args(["source=bad"])
    with pytest.raises(ValueError):
        bot._parse_run_args(["unknownflag"])


def test_run_wizard_draft_to_cmd_and_callbacks(monkeypatch):
    smap = {"1": "Drama A", "2": "Drama B"}
    d = tb.default_run_draft()
    assert tb.build_cmd_from_draft(d, smap) == [tb.SUBA_BIN, "run", "--series", "ALL_ACTIVE"]

    d2 = tb.default_run_draft(stage_preset="merge_vid", series_nums=["2"], include_done=True)
    d2["output_fmt"] = "ass"
    d2["no_asr"] = True
    assert tb.build_cmd_from_draft(d2, smap) == [
        tb.SUBA_BIN, "run", "--series", "Drama B", "--include-done",
        "--stages", "merge_vid", "--softsub-codec", "ass", "--no-asr",
    ]

    d3 = tb.default_run_draft()
    d3["output_fmt"] = "hardsub_asr"
    d3["res_720p"] = True
    d3["per_ep_mkv"] = True
    d3["keep_gpu"] = True
    assert tb.build_cmd_from_draft(d3, smap) == [
        tb.SUBA_BIN, "run", "--series", "ALL_ACTIVE",
        "--hardsub", "--hardsub-source", "asr",
        "--720p", "--per-episode-mkv", "--keep",
    ]

    bot = tb.SubaTelegramBot("dummy", [42])
    sent, edited = [], []
    monkeypatch.setattr(bot, "answer_cb", lambda *a, **kw: None)
    monkeypatch.setattr(bot, "send", lambda cid, txt, **kw: sent.append((cid, txt, kw)) or 99)
    monkeypatch.setattr(bot, "edit", lambda cid, mid, txt, **kw: edited.append((cid, mid, txt, kw)) or (True, 0))
    monkeypatch.setattr(
        bot, "get_series_list",
        lambda force=False: ("1 | ON-PROGRESS | Drama A |\n2 | DONE | Drama B |\n", smap),
    )

    def _cb(data):
        bot.handle_callback({"id": "cb1", "data": data, "message": {"chat": {"id": 42}, "message_id": 10}})

    _cb("cb:rw:open")
    assert sent and "SUBA RUN WIZARD" in sent[-1][1]
    _cb("cb:rw:fmt:ass")
    assert bot._run_drafts[42]["output_fmt"] == "ass"
    _cb("cb:rw:stg:merge_vid")
    assert bot._run_drafts[42]["stage_preset"] == "merge_vid"
    _cb("cb:rw:opt:asr")
    assert bot._run_drafts[42]["no_asr"] is True
    _cb("cb:rw:tog:2")
    assert "2" in bot._run_drafts[42]["series_nums"]
    assert bot._run_drafts[42]["include_done"] is True
    _cb("cb:rw:cancel")
    assert 42 not in bot._run_drafts

    bot._set_confirm(42, "stop")
    _cb("cb:confirm:cancel")
    assert (42, "stop") not in bot._pending_confirms


def test_log_by_index_and_mask_secrets(tmp_path, monkeypatch):
    old_p = tmp_path / "run-20261223-090000.log"
    new_p = tmp_path / "run-20261223-100000.log"
    old_p.write_text("OLD_LOG_MARKER\n", encoding="utf-8")
    new_p.write_text("NEW_LOG_MARKER\n", encoding="utf-8")
    now = time.time()
    os.utime(old_p, (now - 120, now - 120))
    os.utime(new_p, (now, now))

    monkeypatch.setattr(tb, "LOG_DIR", str(tmp_path))
    logs = tb.list_run_logs(log_dir=str(tmp_path), limit=5)
    assert [x[1] for x in logs] == ["run-20261223-100000.log", "run-20261223-090000.log"]

    bot = tb.SubaTelegramBot("123456:SECRET_TOK_1234567890", [1])
    h2 = bot.build_log_html(n=10, log_idx=2)
    assert "LOG #2" in h2 and "OLD_LOG_MARKER" in h2

    masked = tb.mask_secrets("Bearer abcdefghijklmnop AIzaSyABCDEFGHIJKLMNOPQRSTUV hf_abcdefghijklmno")
    assert "abcdefghijklmnop" not in masked
    assert "AIzaSy" not in masked
    assert "hf_abcdefghijklmno" not in masked
