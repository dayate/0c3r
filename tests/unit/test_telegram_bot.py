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
    assert "--include-done" not in cmd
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

    cmd_wait = bot._parse_run_args(["waiting", "720p"])
    assert cmd_wait == [tb.SUBA_BIN, "run", "--series", "ALL_WAITING", "--720p"]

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
        tb.SUBA_BIN, "run", "--series", "Drama B",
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
    assert sent and "MULAI BATCH" in sent[-1][1]
    assert "/usr/local/bin/suba" not in sent[-1][1]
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


def test_clean_ui_helpers_and_stuck_guard():
    assert tb._short_series_name("7460844304173386814_月染爱人") == "月染爱人"
    assert tb._short_series_name("Angin Laut") == "Angin Laut"
    assert "exit 124" not in tb._compact_colab_sessions(124, "")
    assert "sedang mengecek" in tb._compact_colab_sessions(124, "")
    assert "exit 124" not in tb._compact_colab_usage(124, "")

    kb_s_idle = tb.kb_status(auto_on=False, is_running=False)
    kb_s_run = tb.kb_status(auto_on=True, is_running=True)
    assert len(kb_s_idle["inline_keyboard"]) == 2
    assert len(kb_s_run["inline_keyboard"]) == 2
    assert len(tb.kb_list()["inline_keyboard"]) == 1

    now = time.time()
    # Finished old log while new batch just started -> must NOT alert stuck
    old_done = {"batch_done": True, "session_stopped": True, "mtime": now - 10000, "idle_sec": 10000, "start_ts": now - 11000}
    pids_new = [(1234, now - 30, "cmd")]
    assert tb._should_alert_stuck(old_done, pids_new, 900) is False

    # Old unfinished log predating new PID -> must NOT alert stuck
    old_unfinished = {"batch_done": False, "session_stopped": False, "mtime": now - 5000, "idle_sec": 5000, "start_ts": now - 6000}
    assert tb._should_alert_stuck(old_unfinished, pids_new, 900) is False

    # Live batch running long enough AND log genuinely idle -> SHOULD alert stuck
    pids_old = [(1234, now - 1800, "cmd")]
    live_stuck = {"batch_done": False, "session_stopped": False, "mtime": now - 1000, "idle_sec": 1000, "start_ts": now - 1800}
    assert tb._should_alert_stuck(live_stuck, pids_old, 900) is True

    # Live batch active & updating -> must NOT alert stuck
    live_ok = {"batch_done": False, "session_stopped": False, "mtime": now - 10, "idle_sec": 10, "start_ts": now - 1800}
    assert tb._should_alert_stuck(live_ok, pids_old, 900) is False


def test_parse_drive_url_and_batch_done_notification(tmp_path):
    log_p = tmp_path / "run-20261224-090000.log"
    log_p.write_text(
        "\n".join([
            "[cli] [1/2] Drama Satu | stage=merge_vid",
            "  [drive] upload Drama Satu - Full ID Softsub.mkv: 100% (512.0 MB)",
            "  [drive] push Drama Satu -> in=DONE, out=DONE (2 file, 18.0s)",
            "  [drive] url Drama Satu | Drama Satu - Full ID Hardsub.mp4 -> https://drive.google.com/file/d/mp4id/view",
            "  [drive] url Drama Satu | Drama Satu - Full ID Softsub.mkv -> https://drive.google.com/file/d/mkvid/view",
            "  [drive] url Drama Satu | Drama Satu - Full ID Hardsub.mp4 -> https://drive.google.com/file/d/mp4id2/view",
            "[cli] [2/2] Drama Dua | stage=render",
            "  [drive] url Drama Dua | Drama Dua - Full ID Softsub.mkv -> https://drive.google.com/file/d/incid/view",
            "[batch] Drama Dua: masih belum lengkap setelah retry — lewati merge_vid dan pertahankan di ON-PROGRESS",
            "[cli] Batch selesai.",
            "[colab] Session terminated.",
        ]),
        encoding="utf-8",
    )
    info = tb.parse_log_file(str(log_p), tail_n=10)
    by_name = {r["name"]: r for r in info["series_outcomes"]}
    assert by_name["Drama Satu"]["status"] == "DONE"
    assert by_name["Drama Satu"]["url"] == "https://drive.google.com/file/d/mkvid/view"
    assert by_name["Drama Satu"]["url_name"] == "Drama Satu - Full ID Softsub.mkv"
    assert by_name["Drama Dua"]["status"] == "INCOMPLETE"

    msg_html, kb = tb.build_batch_done_notification(info, 0, "[colab] No active sessions found on server.")
    assert 'href="https://drive.google.com/file/d/mkvid/view"' in msg_html
    assert "MKV:" in msg_html
    assert 'href="https://drive.google.com/file/d/incid/view"' not in msg_html
    first_btn = kb["inline_keyboard"][0][0]
    assert first_btn["text"] == "Buka MKV di Drive"
    assert first_btn["url"] == "https://drive.google.com/file/d/mkvid/view"


def test_parse_rename_dedup_and_drive_recovery(tmp_path):
    log_p = tmp_path / "run-20261224-102310.log"
    log_p.write_text(
        "\n".join([
            "[cli] [1/1] 7510151965645474878_裴先生的小撩精 | stage=calibrate",
            "[rename] Folder series otomatis diubah: '7510151965645474878_裴先生的小撩精' -> 'Goda-godaan Kecil Tuan Pei'",
            "[cli] [1/1] Goda-godaan Kecil Tuan Pei | stage=ocr",
            "[cli] [ocr] 78/84 (93%) | 11.7s/ep | ETA 01:10",
            "[drive-api] Tidak ada series cocok untuk selection=['7510151965645474878_裴先生的小撩精'].",
            "[colab] Stopping session 'suba-batch'...",
            "[colab] Session terminated.",
        ]),
        encoding="utf-8",
    )
    info = tb.parse_log_file(str(log_p), tail_n=10)
    assert len(info["series_outcomes"]) == 1
    assert info["series_outcomes"][0]["name"] == "Goda-godaan Kecil Tuan Pei"
    assert info["batch_done"] is False

    seen = []

    def _fake_lookup(names):
        seen.extend(names)
        return {
            "Goda-godaan Kecil Tuan Pei": {
                "url": "https://drive.google.com/file/d/1hIgeay8s0KVtJTf-foxLfLv-jiYRjlh4/view",
                "url_name": "Goda-godaan Kecil Tuan Pei - Full ID Softsub.mkv",
                "size": "602.7 MB",
            }
        }

    tb.enrich_outcomes_with_drive_urls(info, lookup_fn=_fake_lookup)
    assert seen == ["Goda-godaan Kecil Tuan Pei"]
    assert info["batch_done"] is True
    assert info["recovered_via_drive"] is True
    rec = info["series_outcomes"][0]
    assert rec["status"] == "DONE"
    assert rec["size"] == "602.7 MB"
    assert rec["url"] == "https://drive.google.com/file/d/1hIgeay8s0KVtJTf-foxLfLv-jiYRjlh4/view"

    msg_html, kb = tb.build_batch_done_notification(info, 0, "[colab] No active sessions found on server.")
    assert "<b>BATCH SUBA SELESAI</b>" in msg_html
    assert "Terverifikasi selesai di Google Drive" in msg_html
    assert 'href="https://drive.google.com/file/d/1hIgeay8s0KVtJTf-foxLfLv-jiYRjlh4/view"' in msg_html
    assert kb["inline_keyboard"][0][0]["text"] == "Buka MKV di Drive"


def test_launch_batch_cmd_refuses_when_detached_colab_gpu_active(monkeypatch):
    bot = tb.SubaTelegramBot("dummy", [42])
    sent = []
    monkeypatch.setattr(tb, "find_active_batch_pids", lambda: [])
    monkeypatch.setattr(
        bot, "get_colab_sessions",
        lambda force=False: (0, "[suba-batch] abc123 | Hardware: T4 | Shape: Standard | Variant: GPU"),
    )
    monkeypatch.setattr(bot, "send", lambda cid, txt, **kw: sent.append((cid, txt, kw)) or 1)
    monkeypatch.setattr(tb, "run_cmd", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not launch tmux")))

    ok = bot._launch_batch_cmd(42, [tb.SUBA_BIN, "run", "--series", "ALL_ACTIVE"])
    assert ok is False
    assert sent and "GPU Colab masih aktif di cloud" in sent[-1][1]
    assert sent[-1][2]["reply_markup"]["inline_keyboard"][0][0]["text"] == "Kill GPU Sekarang"


def test_build_status_html_clean_idle_vs_active_and_error(tmp_path, monkeypatch):
    bot = tb.SubaTelegramBot("dummy", [42])
    monkeypatch.setattr(tb, "parse_free_quota_from_colab_log", lambda *a, **kw: None)
    monkeypatch.setattr(bot, "get_colab_usage", lambda force=False: (0, "Current balance: 0.00 compute units"))

    done_info = {
        "name": "run-done.log",
        "path": str(tmp_path / "run-done.log"),
        "mtime": time.time(),
        "mtime_str": "11:30:00 WIB",
        "start_ts": time.time() - 60,
        "series_idx": "1/1",
        "series_name": "Goda-godaan Kecil Tuan Pei",
        "stage": "merge_vid",
        "progress_frac": "84/84",
        "progress_pct": "100%",
        "progress_detail": "",
        "last_drive": "",
        "batch_done": True,
        "session_stopped": True,
        "has_incomplete": False,
        "series_outcomes": [{"name": "Goda-godaan Kecil Tuan Pei", "status": "DONE", "size": "602.7 MB", "url": "https://drive.google.com/file/d/abc/view", "url_name": "x.mkv"}],
        "recent_errors": [],
    }
    monkeypatch.setattr(tb, "parse_latest_log", lambda tail_n=10: dict(done_info))
    monkeypatch.setattr(tb, "find_active_batch_pids", lambda: [])
    monkeypatch.setattr(bot, "get_colab_sessions", lambda force=False: (0, "[colab] No active sessions found on server."))

    idle_html = bot.build_status_html()
    assert "<b>SUBA</b> • <b>IDLE</b>" in idle_html
    assert "Tidak ada batch berjalan." in idle_html
    assert "Goda-godaan Kecil Tuan Pei" not in idle_html
    assert "merge_vid" not in idle_html
    assert "100%" not in idle_html
    assert "Update " not in idle_html
    assert "<b>GPU:</b>" in idle_html

    # Active batch shows progress details
    active_info = dict(done_info, batch_done=False, session_stopped=False, progress_frac="40/84", progress_pct="48%")
    monkeypatch.setattr(tb, "parse_latest_log", lambda tail_n=10: dict(active_info))
    monkeypatch.setattr(tb, "find_active_batch_pids", lambda: [(999, time.time() - 120, "colab_batch.py run")])
    act_html = bot.build_status_html()
    assert "<b>AKTIF</b>" in act_html
    assert "Goda-godaan Kecil Tuan Pei" in act_html
    assert "merge_vid" in act_html
    assert "48%" in act_html

    # Detached GPU in cloud shows series + hint
    monkeypatch.setattr(tb, "find_active_batch_pids", lambda: [])
    monkeypatch.setattr(bot, "get_colab_sessions", lambda force=False: (0, "[suba-batch] abc123 | Hardware: T4 | Shape: Standard | Variant: GPU"))
    det_html = bot.build_status_html()
    assert "Goda-godaan Kecil Tuan Pei" in det_html
    assert "GPU Colab masih aktif di cloud" in det_html

    # Abnormal stop with no GPU still surfaces error
    err_info = dict(done_info, batch_done=False, session_stopped=False, recent_errors=["ERROR: boom"])
    monkeypatch.setattr(tb, "parse_latest_log", lambda tail_n=10: dict(err_info))
    monkeypatch.setattr(bot, "get_colab_sessions", lambda force=False: (0, "[colab] No active sessions found on server."))
    err_html = bot.build_status_html()
    assert "<b>Error:</b>" in err_html
    assert "ERROR: boom" in err_html


def test_run_wizard_waiting_mode_and_command(monkeypatch):
    smap = {"1": "Drama OnProg", "2": "Drama Wait", "3": "Drama Done"}
    rows = [("1", "ON-PROGRESS", "Drama OnProg"), ("2", "WAITING", "Drama Wait"), ("3", "DONE", "Drama Done")]

    d_wait = tb.default_run_draft(target_mode="waiting")
    assert tb.build_cmd_from_draft(d_wait, smap) == [tb.SUBA_BIN, "run", "--series", "ALL_WAITING"]

    html_wait = tb.build_run_wizard_html(d_wait, rows, smap)
    assert "Semua Waiting (1)" in html_wait

    kb_main = tb.kb_run_wizard(d_wait, rows)
    main_btns = [b for row in kb_main["inline_keyboard"] for b in row]
    assert any(b["callback_data"] == "cb:rw:waiting" and b["text"] == "• Semua Waiting" for b in main_btns)

    d_series = tb.default_run_draft(target_mode="waiting", view="series")
    kb_series = tb.kb_run_wizard(d_series, rows)
    series_btns = [b for row in kb_series["inline_keyboard"] for b in row]
    assert any(b["callback_data"] == "cb:rw:waiting" and b["text"] == "• Semua Waiting" for b in series_btns)

    bot = tb.SubaTelegramBot("dummy", [42])
    sent, edited, launched = [], [], []
    monkeypatch.setattr(bot, "answer_cb", lambda *a, **kw: None)
    monkeypatch.setattr(bot, "send", lambda cid, txt, **kw: sent.append((cid, txt, kw)) or 99)
    monkeypatch.setattr(bot, "edit", lambda cid, mid, txt, **kw: edited.append((cid, mid, txt, kw)) or (True, 0))
    monkeypatch.setattr(
        bot, "_launch_batch_cmd",
        lambda cid, cmd, edit_mid=None, summary_html=None: launched.append((cid, cmd, summary_html)) or True,
    )
    monkeypatch.setattr(
        bot, "get_series_list",
        lambda force=False: (
            "1 | ON-PROGRESS | Drama OnProg |\n2 | WAITING | Drama Wait |\n3 | DONE | Drama Done |\n",
            smap,
        ),
    )

    def _cb(data):
        bot.handle_callback({"id": "cbw", "data": data, "message": {"chat": {"id": 42}, "message_id": 12}})

    _cb("cb:rw:open")
    _cb("cb:rw:waiting")
    assert bot._run_drafts[42]["target_mode"] == "waiting"
    assert bot._run_drafts[42]["series_nums"] == []
    assert bot._run_drafts[42]["include_done"] is False

    _cb("cb:rw:opt:done")
    assert bot._run_drafts[42]["include_done"] is True
    assert bot._run_drafts[42]["target_mode"] == "active"

    _cb("cb:rw:waiting")
    assert bot._run_drafts[42]["target_mode"] == "waiting"
    assert bot._run_drafts[42]["include_done"] is False

    _cb("cb:rw:start")
    assert len(launched) == 1
    assert launched[0][1] == [tb.SUBA_BIN, "run", "--series", "ALL_WAITING"]
    assert "Semua Waiting" in launched[0][2]

    sent.clear()
    bot.handle_command(42, "/runwaiting")
    assert bot._run_drafts[42]["target_mode"] == "waiting"
    assert sent and "Semua Waiting (1)" in sent[-1][1]



