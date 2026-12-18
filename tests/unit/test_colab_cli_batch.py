import json
import os
import sys
import types

import pytest

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NB = os.path.join(BASE, "notebook")
SRC = os.path.join(NB, "src")
SHARED = os.path.join(SRC, "shared")
for p in (BASE, NB, SRC, SHARED):
    if p not in sys.path:
        sys.path.insert(0, p)

import colab_batch  # noqa: E402
import colab_cli_runner  # noqa: E402


def test_env_loading_secrets_and_drive_mode(tmp_path, monkeypatch):
    for k in colab_batch.API_SECRET_KEYS:
        monkeypatch.delenv(k, raising=False)
    env_p = tmp_path / ".env.colab"
    env_p.write_text(
        "# comment\n"
        "GEMINI_API_KEY='gem-1'\n"
        'GEMINI_API_KEY_2="gem-2"\n'
        "CF_ACCOUNT_ID=acc-1\n"
        "CF_API_TOKEN=cf-tok\n"
        "RCLONE_REMOTE=gdrive\n"
        "UNRELATED_SECRET=ignore-me\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("GEMINI_API_KEY_3", "gem-3")
    merged = colab_batch.load_merged_env(str(env_p))
    secrets = colab_batch.extract_api_secrets(merged)
    assert secrets == {
        "GEMINI_API_KEY": "gem-1",
        "GEMINI_API_KEY_2": "gem-2",
        "GEMINI_API_KEY_3": "gem-3",
        "CF_ACCOUNT_ID": "acc-1",
        "CF_API_TOKEN": "cf-tok",
    }
    assert "RCLONE_REMOTE" not in secrets
    assert "UNRELATED_SECRET" not in secrets

    rc_conf = tmp_path / "rclone.conf"
    rc_conf.write_text("[other]\ntype = s3\n", encoding="utf-8")
    assert colab_batch.resolve_drive_mode("auto", str(rc_conf), "gdrive") == "drivemount"
    with pytest.raises(RuntimeError, match="setup-rclone"):
        colab_batch.resolve_drive_mode("rclone", str(rc_conf), "gdrive")

    rc_conf.write_text("[gdrive]\ntype = drive\n", encoding="utf-8")
    assert colab_batch.resolve_drive_mode("auto", str(rc_conf), "gdrive") == "rclone"
    assert colab_batch.resolve_drive_mode("drivemount", str(rc_conf), "gdrive") == "drivemount"


def test_load_and_delete_secrets_file_and_get_secret_guard(tmp_path, monkeypatch):
    sec_file = tmp_path / ".suba_secrets.env"
    sec_file.write_text('GEMINI_API_KEY="secret-val"\nCF_API_TOKEN=cf-val\n', encoding="utf-8")
    target_env = {}
    loaded = colab_cli_runner.load_and_delete_secrets_file(str(sec_file), environ=target_env)
    assert loaded == ["GEMINI_API_KEY", "CF_API_TOKEN"]
    assert target_env["GEMINI_API_KEY"] == "secret-val"
    assert target_env["CF_API_TOKEN"] == "cf-val"
    assert target_env["SUBA_DISABLE_COLAB_USERDATA"] == "1"
    assert not sec_file.exists()

    # Verify _get_secret in cell_01_config.py skips google.colab.userdata when SUBA_DISABLE_COLAB_USERDATA=1
    from build_colab_nb import expand_includes
    cfg_src = expand_includes(open(os.path.join(SRC, "cell_01_config.py"), encoding="utf-8").read(), SHARED)
    ns = {"__name__": "__main__", "MAX_EPISODES": 0}
    exec(compile(cfg_src, "cfg_sec", "exec"), ns)

    ud_calls = []
    fake_colab = types.ModuleType("google.colab")
    fake_colab.userdata = types.SimpleNamespace(get=lambda k: (ud_calls.append(k), "from-userdata")[1])
    monkeypatch.setitem(sys.modules, "google", types.SimpleNamespace(colab=fake_colab))
    monkeypatch.setitem(sys.modules, "google.colab", fake_colab)
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    monkeypatch.setenv("SUBA_DISABLE_COLAB_USERDATA", "1")
    ns["_COLAB_SECRET_CACHE"].clear()
    ns["_COLAB_USERDATA_UNAVAILABLE"] = False

    assert ns["_get_secret"]("GEMINI_API_KEY") == "from-env"
    assert ud_calls == []


def test_make_cli_progress_printer_clean_single_line(capsys):
    prog_cb, stat_cb = colab_cli_runner.make_cli_progress_printer(interval_s=0.0)
    stat_cb({"series_idx": 1, "series_total": 2, "series": "Angin Laut", "stage": "ocr"})
    prog_cb({"desc": "[ocr]", "n": 1, "total": 2, "postfix": "ep01.mp4", "rate": 0.5, "eta": 2.0, "done": False})
    prog_cb({"desc": "[ocr]", "n": 2, "total": 2, "postfix": "ep02.mp4", "rate": 0.5, "eta": 0.0, "done": True})
    stat_cb({"stage": "done"})
    out = capsys.readouterr().out
    assert "\r" not in out
    assert "[cli] [1/2] Angin Laut | stage=ocr" in out
    assert "[cli] [ocr] 2/2 (100%)" in out
    assert "[cli] Batch selesai." in out


def test_colab_batch_orchestration_mocked_cli(tmp_path, capsys, monkeypatch):
    for k in colab_batch.API_SECRET_KEYS:
        monkeypatch.delenv(k, raising=False)
    env_p = tmp_path / ".env.colab"
    env_p.write_text("GEMINI_API_KEY=super-secret-gemini\nCF_ACCOUNT_ID=acc1\nCF_API_TOKEN=super-secret-cf\n", encoding="utf-8")
    rc_conf = tmp_path / "rclone.conf"
    rc_conf.write_text("[gdrive]\ntype = drive\n", encoding="utf-8")
    env_p.write_text(
        env_p.read_text(encoding="utf-8") + f"RCLONE_CONFIG_PATH={rc_conf}\n",
        encoding="utf-8",
    )

    class _FakeCli:
        def __init__(self, active=False):
            self.active = active
            self.calls = []
            self.uploaded_secrets = ""

        def ensure_session(self, session_name, gpu="T4", high_mem=False):
            self.calls.append(("ensure_session", session_name, gpu, high_mem, self.active))
            return not self.active

        def upload(self, session_name, local_path, remote_path):
            content = open(local_path, encoding="utf-8").read()
            if remote_path == colab_batch.DEFAULT_REMOTE_SECRETS:
                self.uploaded_secrets = content
            self.calls.append(("upload", session_name, remote_path, os.path.basename(local_path)))

        def exec_code(self, session_name, code, timeout=0, capture=False):
            self.calls.append(("exec_code", session_name, timeout, code))

        def drivemount(self, session_name, path="/content/drive"):
            self.calls.append(("drivemount", session_name, path))

        def stop(self, session_name):
            self.calls.append(("stop", session_name))

    # 1. dry-run never touches CLI and never leaks secret values
    rc_dry = colab_batch.main(["run", "--env-file", str(env_p), "--dry-run"])
    assert rc_dry == 0
    dry_out = capsys.readouterr().out
    assert "super-secret-gemini" not in dry_out
    assert "super-secret-cf" not in dry_out
    plan = json.loads(dry_out)
    assert plan["gpu"] == "T4"
    assert plan["drive_mode"] == "rclone"
    assert set(plan["secret_keys_loaded"]) == {"CF_ACCOUNT_ID", "CF_API_TOKEN", "GEMINI_API_KEY"}

    # 2. full mocked run: uploads secrets file (no secrets in exec_code), mounts rclone, auto-stops
    fake = _FakeCli(active=False)
    args = colab_batch.build_parser().parse_args(["run", "--env-file", str(env_p)])
    rc = colab_batch.cmd_run(args, cli=fake)
    assert rc == 0
    assert "GEMINI_API_KEY=super-secret-gemini" in fake.uploaded_secrets
    exec_payloads = [c[3] for c in fake.calls if c[0] == "exec_code"]
    assert all("super-secret-gemini" not in p and "super-secret-cf" not in p for p in exec_payloads)
    assert any(c[0] == "ensure_session" and c[2] == "T4" for c in fake.calls)
    assert any(c[0] == "upload" and c[2] == colab_batch.DEFAULT_REMOTE_RCLONE for c in fake.calls)
    assert any("ensure_rclone_installed" in p for p in exec_payloads)
    assert any("cleanup_rclone_conf" in p for p in exec_payloads)
    assert fake.calls[-1] == ("stop", "suba-batch")

    # 3. --keep skips stop
    fake_keep = _FakeCli(active=True)
    args_keep = colab_batch.build_parser().parse_args(["run", "--env-file", str(env_p), "--keep"])
    assert colab_batch.cmd_run(args_keep, cli=fake_keep) == 0
    assert not any(c[0] == "stop" for c in fake_keep.calls)


def test_colab_batch_list_reads_local_duanju(tmp_path, capsys):
    duanju = tmp_path / "duanju"
    (duanju / "input" / "WAITING" / "DramaCLI").mkdir(parents=True)
    (duanju / "input" / "WAITING" / "DramaCLI" / "001.mp4").write_bytes(b"mp4")
    (duanju / "output").mkdir(parents=True)

    rc = colab_batch.main(["list", "--duanju-root", str(duanju)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "DramaCLI" in out and "WAITING" in out


def test_discover_local_series_without_src_dir_on_sys_path(tmp_path, monkeypatch):
    duanju = tmp_path / "duanju"
    (duanju / "input" / "WAITING" / "DramaPath").mkdir(parents=True)
    (duanju / "input" / "WAITING" / "DramaPath" / "001.mp4").write_bytes(b"mp4")
    (duanju / "output").mkdir(parents=True)

    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != colab_batch.SRC_DIR and p != colab_batch.SHARED_DIR])
    for mod_name in list(sys.modules):
        if mod_name in ("series_sync", "shared") or mod_name.startswith("shared."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)

    entries = colab_batch._discover_local_series(str(duanju))
    assert any(e["name"] == "DramaPath" for e in entries)


def test_build_remote_run_code_is_pure_ascii_for_unicode_series():
    target = "7717693394352360472_偷藏一颗星星糖"
    code = colab_batch._build_remote_run_code({"selection": [target]})
    assert code.isascii()
    assert "\\u5077" in code
    ns = {}
    import json as _json
    line = next(l for l in code.splitlines() if l.startswith("_cfg = "))
    cfg = eval(line.split("= ", 1)[1], {"json": _json}, ns)
    assert cfg["selection"] == [target]


def test_rclone_discover_select_and_push_with_rename(tmp_path, monkeypatch):
    calls = []

    def _fake_run(cmd, capture_output=False, text=False, check=False):
        calls.append(list(cmd))
        if cmd[:2] == ["rclone", "lsd"]:
            remote_dir = cmd[-1]
            if remote_dir.endswith("/input/WAITING"):
                return types.SimpleNamespace(returncode=0, stdout=" 0 2026-12-18 03:56:25 -1 7717693394352360472_偷藏一颗星星糖\n", stderr="")
            if remote_dir.endswith("/input/ON-PROGRESS"):
                return types.SimpleNamespace(returncode=0, stdout=" 0 2026-12-18 03:50:00 -1 Angin Laut\n", stderr="")
            if remote_dir.endswith("/output/ON-PROGRESS"):
                return types.SimpleNamespace(returncode=0, stdout=" 0 2026-12-18 03:50:00 -1 Angin Laut\n", stderr="")
            return types.SimpleNamespace(returncode=1, stdout="", stderr="directory not found")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(colab_cli_runner.subprocess, "run", _fake_run)
    entries = colab_cli_runner._rclone_discover_remote_series("/tmp/.suba_rclone.conf", "gdrive:duanju")
    assert [e["name"] for e in entries] == ["Angin Laut", "7717693394352360472_偷藏一颗星星糖"]

    picked = colab_cli_runner._rclone_select_targets(entries, ["7717693394352360472_偷藏一颗星星糖"])
    assert len(picked) == 1 and picked[0]["in_status"] == "WAITING"

    # Simulate local staging after calibrate + auto-rename to Permen Bintang Tersembunyi
    local_root = tmp_path / "duanju"
    (local_root / "input" / "ON-PROGRESS" / "Permen Bintang Tersembunyi").mkdir(parents=True)
    out_dir = local_root / "output" / "ON-PROGRESS" / "Permen Bintang Tersembunyi"
    out_dir.mkdir(parents=True)
    (out_dir / "drama_context.yaml").write_text('source_folder_name: "7717693394352360472_偷藏一颗星星糖"\n', encoding="utf-8")

    state_rec = {
        "orig_name": "7717693394352360472_偷藏一颗星星糖",
        "remote_in": ("WAITING", "7717693394352360472_偷藏一颗星星糖"),
        "remote_out": None,
    }
    colab_cli_runner._rclone_push_series_state("/tmp/.suba_rclone.conf", "gdrive:duanju", state_rec, str(local_root))

    assert state_rec["remote_in"] == ("ON-PROGRESS", "Permen Bintang Tersembunyi")
    assert state_rec["remote_out"] == ("ON-PROGRESS", "Permen Bintang Tersembunyi")
    assert any(
        c[:2] == ["rclone", "moveto"]
        and c[-2] == "gdrive:duanju/input/WAITING/7717693394352360472_偷藏一颗星星糖"
        and c[-1] == "gdrive:duanju/input/ON-PROGRESS/Permen Bintang Tersembunyi"
        for c in calls
    )
    assert any(
        c[:2] == ["rclone", "copy"]
        and c[-1] == "gdrive:duanju/output/ON-PROGRESS/Permen Bintang Tersembunyi"
        for c in calls
    )

