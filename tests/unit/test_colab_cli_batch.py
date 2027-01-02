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
    rc_conf.write_text(
        "[gdrive]\n"
        "type = drive\n"
        "client_id = cid-123\n"
        "client_secret = csec-456\n"
        'token = {"access_token":"at","refresh_token":"rtok-789","expiry":"2026-12-18T00:00:00Z"}\n',
        encoding="utf-8",
    )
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
    assert "GDRIVE_CLIENT_ID=cid-123" in fake.uploaded_secrets
    assert "GDRIVE_CLIENT_SECRET=csec-456" in fake.uploaded_secrets
    assert "GDRIVE_REFRESH_TOKEN=rtok-789" in fake.uploaded_secrets
    exec_payloads = [c[3] for c in fake.calls if c[0] == "exec_code"]
    assert all("super-secret-gemini" not in p and "super-secret-cf" not in p and "rtok-789" not in p for p in exec_payloads)
    assert any(c[0] == "ensure_session" and c[2] == "T4" for c in fake.calls)
    assert not any(c[0] == "upload" and c[2] == colab_batch.DEFAULT_REMOTE_RCLONE for c in fake.calls)
    assert all("ensure_rclone_installed" not in p and "mount_drive_rclone" not in p and "cleanup_rclone_conf" not in p for p in exec_payloads)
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


def test_gdrive_client_operations_and_resumable_upload(tmp_path):
    from shared import gdrive_api

    class _FakeResp:
        def __init__(self, status_code=200, json_data=None, content=b"", headers=None):
            self.status_code = status_code
            self._json = json_data
            self.content = content
            self.headers = headers or {}

        def json(self):
            return self._json

        def iter_content(self, chunk_size=1024):
            yield self.content

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    class _FakeSession:
        def __init__(self):
            self.calls = []
            self.put_calls = []

        def post(self, url, data=None, timeout=30):
            self.calls.append(("POST_TOKEN", url, data))
            return _FakeResp(200, {"access_token": "tok-1", "expires_in": 3600})

        def request(self, method, url, headers=None, params=None, json=None, data=None, stream=False, timeout=60):
            self.calls.append((method, url, params, json))
            if method == "GET" and url == gdrive_api.DRIVE_FILES_URL:
                q = (params or {}).get("q", "")
                if "name = 'sub'" in q:
                    return _FakeResp(200, {"files": []})
                return _FakeResp(200, {"files": [{"id": "f1", "name": "a.txt", "mimeType": "text/plain", "size": "5", "md5Checksum": "5d41402abc4b2a76b9719d911017c592"}]})
            if method == "POST" and url == gdrive_api.DRIVE_FILES_URL:
                return _FakeResp(200, {"id": "folder-new", "name": json["name"]})
            if method == "PATCH" and url.startswith(gdrive_api.DRIVE_FILES_URL + "/"):
                return _FakeResp(200, {"id": "moved-1", "name": json["name"]})
            if method == "GET" and params and params.get("alt") == "media":
                return _FakeResp(200, content=b"hello")
            if url.startswith(gdrive_api.DRIVE_UPLOAD_URL) and (params or {}).get("uploadType") == "resumable":
                return _FakeResp(200, headers={"Location": "https://upload.example/sess1"})
            if url.startswith(gdrive_api.DRIVE_UPLOAD_URL):
                return _FakeResp(200, {"id": "up-small"})
            raise AssertionError(f"Unexpected {method} {url}")

        def put(self, url, headers=None, data=None, timeout=180):
            self.put_calls.append((url, headers, len(data)))
            if len(self.put_calls) == 1:
                return _FakeResp(308)
            return _FakeResp(200, {"id": "up-large"})

    sess = _FakeSession()
    client = gdrive_api.GDriveClient("cid", "csec", "rtok", session=sess, max_workers=1)

    # 1. list & ensure_folder & move_rename_folder
    assert len(client.list_children("root")) == 1
    assert client.ensure_folder("root", "sub") == "folder-new"
    client.move_rename_folder("f-src", "p-old", "p-new", "NewName")
    assert any(c[0] == "PATCH" and c[2].get("addParents") == "p-new" and c[2].get("removeParents") == "p-old" for c in sess.calls)

    # 2. download_tree + skip if size matches
    dl_dir = tmp_path / "dl"
    assert client.download_tree("root", str(dl_dir)) == 1
    assert (dl_dir / "a.txt").read_bytes() == b"hello"
    assert client.download_tree("root", str(dl_dir)) == 0

    # 3. resumable upload (> 5MB) handles 308 -> 200
    old_limit = gdrive_api.SIMPLE_UPLOAD_LIMIT
    old_chunk = gdrive_api.RESUMABLE_CHUNK_SIZE
    try:
        gdrive_api.SIMPLE_UPLOAD_LIMIT = 4
        gdrive_api.RESUMABLE_CHUNK_SIZE = 4
        big = tmp_path / "big.bin"
        big.write_bytes(b"123456")
        assert client.upload_file(str(big), "parent-1", existing_file={"id": "old-id", "md5Checksum": "diff"}) == "up-large"
        assert len(sess.put_calls) == 2
        assert sess.put_calls[0][1]["Content-Range"] == "bytes 0-3/6"
        assert sess.put_calls[1][1]["Content-Range"] == "bytes 4-5/6"
    finally:
        gdrive_api.SIMPLE_UPLOAD_LIMIT = old_limit
        gdrive_api.RESUMABLE_CHUNK_SIZE = old_chunk


def test_drive_api_discover_select_and_push_with_rename(tmp_path):
    class _FakeClient:
        def __init__(self):
            self.moved = []
            self.uploaded = []

        def find_child(self, parent_id, name, folders_only=False):
            mapping = {
                ("base", "input"): {"id": "in-root", "name": "input"},
                ("base", "output"): {"id": "out-root", "name": "output"},
                ("in-root", "ON-PROGRESS"): {"id": "in-onprog", "name": "ON-PROGRESS"},
                ("in-root", "WAITING"): {"id": "in-wait", "name": "WAITING"},
                ("out-root", "ON-PROGRESS"): {"id": "out-onprog", "name": "ON-PROGRESS"},
            }
            return mapping.get((parent_id, name))

        def list_children(self, parent_id, folders_only=False):
            if parent_id == "in-onprog":
                return [{"id": "s-angin", "name": "Angin Laut"}]
            if parent_id == "in-wait":
                return [{"id": "s-star", "name": "7717693394352360472_偷藏一颗星星糖"}]
            if parent_id == "out-onprog":
                return [{"id": "o-angin", "name": "Angin Laut"}]
            return []

        def ensure_folder(self, parent_id, name):
            return f"{parent_id}/{name}"

        def move_rename_folder(self, folder_id, old_parent_id, new_parent_id, new_name):
            self.moved.append((folder_id, old_parent_id, new_parent_id, new_name))

        def upload_tree(self, local_dir, parent_id):
            self.uploaded.append((local_dir, parent_id))
            return 2

    fc = _FakeClient()
    entries = colab_cli_runner._drive_discover_remote_series(fc, "base")
    assert [e["name"] for e in entries] == ["Angin Laut", "7717693394352360472_偷藏一颗星星糖"]

    picked = colab_cli_runner._drive_select_targets(entries, ["7717693394352360472_偷藏一颗星星糖"])
    assert len(picked) == 1 and picked[0]["in_status"] == "WAITING"

    local_root = tmp_path / "duanju"
    (local_root / "input" / "ON-PROGRESS" / "Menyembunyikan Permen Bintang").mkdir(parents=True)
    out_dir = local_root / "output" / "ON-PROGRESS" / "Menyembunyikan Permen Bintang"
    out_dir.mkdir(parents=True)
    (out_dir / "drama_context.yaml").write_text('source_folder_name: "7717693394352360472_偷藏一颗星星糖"\n', encoding="utf-8")

    state_rec = {
        "orig_name": "7717693394352360472_偷藏一颗星星糖",
        "remote_in": ("WAITING", "7717693394352360472_偷藏一颗星星糖"),
        "in_id": "s-star",
        "in_parent_id": "in-wait",
        "remote_out": None,
        "out_id": None,
        "out_parent_id": None,
    }
    colab_cli_runner._drive_push_series_state(fc, "base", state_rec, str(local_root))
    assert state_rec["remote_in"] == ("ON-PROGRESS", "Menyembunyikan Permen Bintang")
    assert fc.moved == [("s-star", "in-wait", "base/input/ON-PROGRESS", "Menyembunyikan Permen Bintang")]
    assert len(fc.uploaded) == 1


def test_merge_vid_seragam_ignores_profile_and_stream_order(tmp_path, monkeypatch):
    from build_colab_nb import expand_includes
    with open(os.path.join(SRC, "cell_09_merge_vid.py"), encoding="utf-8") as f:
        src_text = expand_includes(f.read())
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    ns = {"__name__": "__main__", "HARDSUB_EP_DIR": str(empty_dir), "MAX_EPISODES": 10}
    exec(compile(src_text, "cell_09_merge_vid.py", "exec"), ns)

    streams_by_path = {
        "ep1.mp4": [
            {"codec_type": "video", "codec_name": "hevc", "width": 1080, "height": 1920, "pix_fmt": "yuv420p", "r_frame_rate": "30/1", "profile": "Main"},
            {"codec_type": "audio", "codec_name": "aac", "sample_rate": "44100", "channels": 2},
        ],
        "ep2.mp4": [
            {"codec_type": "audio", "codec_name": "aac", "sample_rate": "44100", "channels": 2},
            {"codec_type": "video", "codec_name": "hevc", "width": 1080, "height": 1920, "pix_fmt": "yuv420p", "r_frame_rate": "30/1", "profile": "Main 10"},
        ],
    }
    monkeypatch.setitem(ns, "probe_streams", lambda p: streams_by_path[p])
    assert ns["seragam"](["ep1.mp4", "ep2.mp4"]) is True


def test_merge_vid_seragam_detects_audio_profile_mismatch_and_targets_lc(tmp_path, monkeypatch):
    from build_colab_nb import expand_includes
    with open(os.path.join(SRC, "cell_09_merge_vid.py"), encoding="utf-8") as f:
        src_text = expand_includes(f.read())
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    ns = {"__name__": "__main__", "HARDSUB_EP_DIR": str(empty_dir), "MAX_EPISODES": 10}
    exec(compile(src_text, "cell_09_merge_vid.py", "exec"), ns)

    def _mk_ep(aud_profile):
        return [
            {"codec_type": "video", "codec_name": "hevc", "width": 1080, "height": 1920,
             "pix_fmt": "yuv420p", "r_frame_rate": "30/1", "profile": "Main"},
            {"codec_type": "audio", "codec_name": "aac", "profile": aud_profile,
             "sample_rate": "44100", "channels": 2},
        ]

    mixed = {
        "ep1.mp4": _mk_ep("HE-AACv2"),
        "ep2.mp4": _mk_ep("HE-AACv2"),
        "ep3.mp4": _mk_ep("LC"),
    }
    monkeypatch.setitem(ns, "probe_streams", lambda p: mixed[p])
    assert ns["seragam"](["ep1.mp4", "ep2.mp4", "ep3.mp4"]) is False
    tgt, _sigs, _streams = ns["_pick_majority_sig"](["ep1.mp4", "ep2.mp4", "ep3.mp4"])
    assert tgt[1] == ("aac", "LC", "44100", 2), tgt

    all_he = {"ep1.mp4": _mk_ep("HE-AACv2"), "ep2.mp4": _mk_ep("HE-AACv2")}
    monkeypatch.setitem(ns, "probe_streams", lambda p: all_he[p])
    assert ns["seragam"](["ep1.mp4", "ep2.mp4"]) is True
    tgt_he, _sigs_he, _streams_he = ns["_pick_majority_sig"](["ep1.mp4", "ep2.mp4"])
    assert tgt_he[1] == ("aac", "HE-AACv2", "44100", 2), tgt_he


def test_linux_remote_list_and_pick_fallback(tmp_path, capsys, monkeypatch):
    rc_conf = tmp_path / "rclone.conf"
    rc_conf.write_text(
        "[gdrive]\ntype = drive\nclient_id = c\nclient_secret = s\n"
        'token = {"refresh_token":"r"}\n',
        encoding="utf-8",
    )
    env_p = tmp_path / ".env.colab"
    env_p.write_text(f"RCLONE_CONFIG_PATH={rc_conf}\n", encoding="utf-8")

    fake_entries = [
        {"key": "Drama Satu", "name": "Drama Satu", "status": "WAITING", "total_eps": "-", "ocr_done": "-", "tr_done": "-", "render_done": "-", "merged_srt": None, "merged_video": None, "conflict": False, "remote": True},
        {"key": "Drama Dua", "name": "Drama Dua", "status": "DONE", "total_eps": "-", "ocr_done": "-", "tr_done": "-", "render_done": "-", "merged_srt": None, "merged_video": None, "conflict": False, "remote": True},
    ]
    monkeypatch.setattr(colab_batch, "_discover_remote_series_via_drive_api", lambda c, r, s: fake_entries)

    missing_root = str(tmp_path / "no_local_drive")
    rc = colab_batch.main(["list", "--duanju-root", missing_root, "--env-file", str(env_p)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Google Drive (gdrive:duanju)" in out
    assert "Drama Satu" in out

    monkeypatch.setattr("builtins.input", lambda _prompt="": "1")
    picked = colab_batch.pick_series_interactive(missing_root, env_map={"RCLONE_CONFIG_PATH": str(rc_conf)})
    assert picked == ["Drama Satu"]


def test_colab_batch_no_asr_flag_in_dry_run(tmp_path, capsys, monkeypatch):
    env_p = tmp_path / ".env.colab"
    env_p.write_text("GEMINI_API_KEY=k1\n", encoding="utf-8")
    rc_dry_default = colab_batch.main(["run", "--env-file", str(env_p), "--drive-mode", "drivemount", "--dry-run"])
    assert rc_dry_default == 0
    assert json.loads(capsys.readouterr().out)["enable_asr"] is True

    rc_dry_no_asr = colab_batch.main(["run", "--env-file", str(env_p), "--drive-mode", "drivemount", "--no-asr", "--dry-run"])
    assert rc_dry_no_asr == 0
    assert json.loads(capsys.readouterr().out)["enable_asr"] is False






def test_init_colab_ns_preserves_funasr_override(tmp_path):
    for enabled in (True, False):
        cfg = {
            "ENABLE_FUNASR_VERIFY": enabled,
            "DUANJU_ROOT": str(tmp_path),
            "EPISODES_DIR": str(tmp_path / "input"),
            "BASE_OUT_DIR": str(tmp_path / "output"),
        }
        ns = colab_cli_runner._init_colab_ns(cfg, BASE, SRC)
        assert ns["ENABLE_FUNASR_VERIFY"] is enabled


def test_cli_retry_md5_cache_skip_filters_and_uv_setup(tmp_path, monkeypatch):
    from shared import gdrive_api
    import types

    # 1. GDriveClient._cached_md5 avoids re-hashing unchanged files & invalidates on change
    f1 = tmp_path / "a.txt"
    f1.write_text("hello", encoding="utf-8")
    gd = gdrive_api.GDriveClient("cid", "csec", "rtok")
    hash_calls = []
    orig_md5 = gdrive_api._file_md5

    def _counting_md5(p):
        hash_calls.append(p)
        return orig_md5(p)

    monkeypatch.setattr(gdrive_api, "_file_md5", _counting_md5)
    h1 = gd._cached_md5(str(f1))
    h2 = gd._cached_md5(str(f1))
    assert h1 == h2 and len(hash_calls) == 1
    f1.write_text("hello world!", encoding="utf-8")
    h3 = gd._cached_md5(str(f1))
    assert h3 != h1 and len(hash_calls) == 2

    # 2. upload_tree skips .tmp/.part/.wav/__pycache__ and download_tree skips skip_dirs
    up_dir = tmp_path / "up"
    (up_dir / "__pycache__").mkdir(parents=True)
    (up_dir / "__pycache__" / "x.pyc").write_bytes(b"1")
    (up_dir / "keep.json").write_text("{}", encoding="utf-8")
    (up_dir / "temp.wav").write_bytes(b"0")
    (up_dir / "dl.part").write_bytes(b"0")
    uploaded_names = []
    monkeypatch.setattr(gd, "list_children", lambda fid, folders_only=False: [])
    monkeypatch.setattr(gd, "upload_file", lambda lp, pid, remote_name=None, existing_file=None: uploaded_names.append(remote_name or os.path.basename(lp)) or "id1")
    assert gd.upload_tree(str(up_dir), "root-up") == 1
    assert uploaded_names == ["keep.json"]

    monkeypatch.setattr(
        gd,
        "list_children",
        lambda fid, folders_only=False: [
            {"id": "d_hard", "name": "episodes_hardsub_id", "mimeType": gdrive_api.FOLDER_MIME},
            {"id": "f_ctx", "name": "drama_context.yaml", "mimeType": "text/yaml", "size": "2", "md5Checksum": "xx"},
        ] if fid == "root-dl" else [],
    )
    dl_ids = []
    monkeypatch.setattr(gd, "download_file", lambda fid, dst, expected_size=None, expected_md5=None: dl_ids.append(fid) or True)
    assert gd.download_tree("root-dl", str(tmp_path / "dl"), skip_dirs={"episodes_hardsub_id"}) == 1
    assert dl_ids == ["f_ctx"]

    # 3. ColabCli.upload retries transient errors and succeeds
    cli = colab_batch.ColabCli(exe="colab")
    attempts = []
    monkeypatch.setattr(colab_batch.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        cli,
        "_run",
        lambda args, **_kw: attempts.append(args) or (
            (_ for _ in ()).throw(RuntimeError("Read timed out")) if len(attempts) < 2 else types.SimpleNamespace(returncode=0)
        ),
    )
    cli.upload("suba-batch", "a", "/tmp/a", retries=3)
    assert len(attempts) == 2

    # 4. ensure_runtime_deps uses uv when present, omits modelscope, and runs apt async
    cmds = []
    popen_cmds = []
    monkeypatch.setattr(colab_cli_runner.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None)
    monkeypatch.setattr(colab_cli_runner, "_has_cuda_ep", lambda: True)
    monkeypatch.setattr(colab_cli_runner.importlib.util, "find_spec", lambda name: None if name == "funasr" else object())
    monkeypatch.setattr(colab_cli_runner.os.path, "isdir", lambda p: False if "noto" in p else os.path.exists(p))
    monkeypatch.setattr(
        colab_cli_runner.subprocess,
        "check_output",
        lambda cmd, **_kw: "abc1234",
    )
    monkeypatch.setattr(
        colab_cli_runner.subprocess,
        "run",
        lambda cmd, **_kw: cmds.append(cmd) or types.SimpleNamespace(returncode=0),
    )
    monkeypatch.setattr(
        colab_cli_runner.subprocess,
        "Popen",
        lambda cmd, **_kw: popen_cmds.append(cmd) or types.SimpleNamespace(wait=lambda: 0),
    )
    colab_cli_runner.ensure_runtime_deps(repo_dir=BASE, branch="main", enable_asr=True)
    assert any(c[0] == "/usr/bin/uv" and "funasr" in c and "modelscope" not in c for c in cmds)
    assert popen_cmds and "fonts-noto-core" in popen_cmds[0]


def test_cli_stream_renderer_live_tty_and_banner_filter():
    import io

    # 1. TTY mode: live ticks overwrite with \r, cleared on normal line & PROG_CLEAR, banner suppressed
    buf_tty = io.StringIO()
    r_tty = colab_batch._CliStreamRenderer(stream=buf_tty, is_tty=True, verbose=False)
    r_tty.feed_line("A new version of Colab CLI is available (0.2.0 -> 0.3.0)")
    r_tty.feed_line("Run `uv tool upgrade google-colab-cli` to upgrade.")
    r_tty.feed_line("")
    r_tty.feed_line("[colab] Run 'colab update' to update.")
    r_tty.feed_line('[colab] To silence this check, set "enable_update_check": false in ~/.config/colab-cli/settings.json')
    r_tty.feed_line("")
    r_tty.feed_line("@@SUBA_PROG@@  [ocr]      [####----------------]  20%  16/80")
    r_tty.feed_line("@@SUBA_PROG@@  [ocr]      [########------------]  40%  32/80")
    r_tty.feed_line("@@SUBA_PROG_CLEAR@@")
    r_tty.feed_line("[ocr] selesai: 80 diproses")
    r_tty.finish()
    out_tty = buf_tty.getvalue()
    assert "A new version of Colab CLI" not in out_tty
    assert "uv tool upgrade" not in out_tty
    assert "Run 'colab update'" not in out_tty
    assert "enable_update_check" not in out_tty
    assert "\r  [ocr]" in out_tty
    assert "[ocr] selesai: 80 diproses\n" in out_tty

    # 2. verbose=True preserves Colab CLI update banner
    buf_v = io.StringIO()
    r_v = colab_batch._CliStreamRenderer(stream=buf_v, is_tty=False, verbose=True)
    r_v.feed_line("A new version of Colab CLI is available (0.2.0 -> 0.3.0)")
    r_v.feed_line("[colab] Run 'colab update' to update.")
    assert "A new version of Colab CLI" in buf_v.getvalue()
    assert "Run 'colab update'" in buf_v.getvalue()


def test_make_cli_progress_printer_live_mode_skips_log_file(tmp_path, capsys):
    from build_colab_nb import expand_includes

    log_dir = tmp_path / "out_live"
    log_dir.mkdir()
    dbg_src = expand_includes(open(os.path.join(SRC, "cell_01c_debug_log.py"), encoding="utf-8").read(), SHARED)
    ns_dbg = {"__name__": "__main__", "BASE_OUT_DIR": str(log_dir)}
    orig_out, orig_err = sys.stdout, sys.stderr
    try:
        exec(compile(dbg_src, "dbg_live", "exec"), ns_dbg)
        prog_cb, stat_cb = colab_cli_runner.make_cli_progress_printer(interval_s=0.0, live_progress=True)
        stat_cb({"series_idx": 1, "series_total": 2, "series": "S1", "stage": "ocr"})
        prog_cb({"desc": "[ocr]", "n": 1, "total": 2, "postfix": "ep01.mp4", "rate": 1.0, "eta": 1.0, "done": False})
        prog_cb({"desc": "[ocr]", "n": 2, "total": 2, "postfix": "ep02.mp4", "rate": 1.0, "eta": 0.0, "done": True})
        ns_dbg["stop_debug_log"](quiet=True)
    finally:
        sys.stdout, sys.stderr = orig_out, orig_err

    out = capsys.readouterr().out
    assert "@@SUBA_PROG@@" in out
    assert "@@SUBA_PROG_CLEAR@@" in out
    assert "-> stage: ocr" in out
    log_txt = (log_dir / "log-colab.txt").read_text(encoding="utf-8")
    assert "@@SUBA_PROG@@" not in log_txt
    assert "-> stage: ocr" in log_txt


def test_cli_quiet_mode_suppresses_config_and_debug_log_banners(tmp_path, capsys, monkeypatch):
    from build_colab_nb import expand_includes

    cfg_src = expand_includes(open(os.path.join(SRC, "cell_01_config.py"), encoding="utf-8").read(), SHARED)
    dbg_src = expand_includes(open(os.path.join(SRC, "cell_01c_debug_log.py"), encoding="utf-8").read(), SHARED)
    out_dir = tmp_path / "out_q"
    out_dir.mkdir()

    monkeypatch.setenv("SUBA_CLI_MODE", "1")
    monkeypatch.setenv("SUBA_VERBOSE", "0")
    ns = {"__name__": "__main__", "MAX_EPISODES": 0, "BASE_OUT_DIR": str(out_dir)}
    orig_out, orig_err = sys.stdout, sys.stderr
    try:
        exec(compile(cfg_src, "cfg_q", "exec"), ns)
        ns["BASE_OUT_DIR"] = str(out_dir)
        exec(compile(dbg_src, "dbg_q", "exec"), ns)
        ns["stop_debug_log"](quiet=True)
    finally:
        sys.stdout, sys.stderr = orig_out, orig_err
    out = capsys.readouterr().out
    assert "Profil:" not in out
    assert "[debug-log] aktif" not in out
    assert ns.get("_picker_ui_cfg") is None


def test_colab_cli_forces_utf8_env_and_suppresses_bootstrap_repr(monkeypatch):
    seen_envs = []

    class _FakeProc:
        returncode = 0
        stdin = None
        stdout = iter(["ok\n"])

        def wait(self):
            return 0

    def _fake_popen(cmd, **kwargs):
        seen_envs.append(kwargs.get("env") or {})
        return _FakeProc()

    monkeypatch.setattr(colab_batch.subprocess, "Popen", _fake_popen)
    cli = colab_batch.ColabCli(exe="colab")
    cli._run(["sessions"], capture=False)
    assert seen_envs and seen_envs[0]["PYTHONUTF8"] == "1"
    assert seen_envs[0]["PYTHONIOENCODING"] == "utf-8:replace"

    boot = colab_batch._build_bootstrap_code("main", "rclone", "gdrive", "duanju")
    assert "_ = colab_cli_runner.ensure_runtime_deps(" in boot


def test_colab_batch_dry_run_verbose_flag(tmp_path, capsys):
    env_p = tmp_path / ".env.colab"
    env_p.write_text("GEMINI_API_KEY=k1\n", encoding="utf-8")
    rc = colab_batch.main(["run", "--env-file", str(env_p), "--drive-mode", "drivemount", "--verbose", "--dry-run"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["verbose"] is True


def test_preload_cuda_libs_excludes_nvblas(tmp_path, monkeypatch):
    import ctypes
    import glob as _glob
    from build_colab_nb import expand_includes

    ocr_src = open(os.path.join(SRC, "cell_04_ocr.py"), encoding="utf-8").read()
    ns = {"__name__": "__main__"}
    exec(compile(ocr_src.split("def get_engine", 1)[0], "cell_04_ocr_preload", "exec"), ns)

    fake_libs = [
        "/usr/local/lib/python3.13/dist-packages/nvidia/cu13/lib/libcublas.so.13",
        "/usr/local/lib/python3.13/dist-packages/nvidia/cu13/lib/libnvblas.so.13",
        "/usr/local/lib/python3.13/dist-packages/nvidia/cublas/lib/libnvblas.so.12",
        "/usr/local/lib/python3.13/dist-packages/nvidia/cudnn/lib/libcudnn.so.9",
    ]
    loaded = []
    monkeypatch.setattr(_glob, "glob", lambda _pat: fake_libs)
    monkeypatch.setattr(ctypes, "CDLL", lambda path, mode=None: loaded.append(os.path.basename(path)))

    ns["_preload_cuda_libs"]()
    assert loaded == ["libcublas.so.13", "libcudnn.so.9"]
    assert not any("nvblas" in name for name in loaded)

    cal_src = open(os.path.join(SRC, "cell_02c_calibrate.py"), encoding="utf-8").read()
    assert "nvblas" in cal_src and "_allow" in cal_src


def test_cli_stream_renderer_rich_and_plain_log_file_bridge(tmp_path):
    import io

    log_p = tmp_path / "run-test.log"
    import io as _io
    buf = _io.StringIO()
    r = colab_batch._CliStreamRenderer(
        stream=buf,
        is_tty=True,
        verbose=False,
        use_rich=True,
        log_file=str(log_p),
        log_milestone_interval_s=0.0,
    )
    r.feed_line("[1/2] Series: Drama Rich")
    r.feed_line("[kalibrasi] Judul: Drama Rich ID | Tokoh: 2 nama")
    r.feed_line("  -> stage: ocr")
    r.feed_line("@@SUBA_PROG@@  [ocr]      [####----------------]  20%  16/80 | 11.2s/ep | ETA 11:56")
    r.feed_line("@@SUBA_PROG@@  [ocr]      [####################] 100%  80/80 | 10.5s/ep")
    r.feed_line("@@SUBA_PROG_CLEAR@@")
    r.feed_line("[ocr] selesai: 80 episode, 1200 segmen, 840.0 dtk")
    r.feed_line("[cli] Batch selesai.")
    r.finish()

    log_txt = log_p.read_text(encoding="utf-8")
    assert "\x1b[" not in log_txt
    assert "@@SUBA_PROG@@" not in log_txt
    assert "[cli] [1/2] Drama Rich ID | stage=ocr" in log_txt
    assert "[cli] [ocr] 16/80 (20%) | 11.2s/ep | ETA 11:56" in log_txt
    assert "[cli] [ocr] 80/80 (100%)" in log_txt
    assert "[cli] Batch selesai." in log_txt
    assert "Drama Rich" in buf.getvalue()


def test_print_series_table_rich_tty_branch(tmp_path, monkeypatch, capsys):
    duanju = tmp_path / "duanju"
    (duanju / "input" / "WAITING" / "DramaOne").mkdir(parents=True)
    (duanju / "input" / "WAITING" / "DramaOne" / "001.mp4").write_bytes(b"mp4")
    (duanju / "output").mkdir(parents=True)

    # Non-TTY keeps plain ASCII table
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
    colab_batch.print_series_table(str(duanju))
    plain_out = capsys.readouterr().out
    assert "---+-" in plain_out
    assert "DramaOne" in plain_out

    # TTY renders via Rich Table without error
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    colab_batch.print_series_table(str(duanju))
    rich_out = capsys.readouterr().out
    assert "DramaOne" in rich_out
    assert "WAITING" in rich_out


def test_colab_batch_parser_log_file_and_no_rich_flags():
    args = colab_batch.build_parser().parse_args(
        ["run", "--log-file", "/tmp/x.log", "--no-rich", "--dry-run"]
    )
    assert args.log_file == "/tmp/x.log"
    assert args.no_rich is True
    assert args.dry_run is True


def test_drive_push_series_state_emits_mkv_url_preferring_mkv_over_mp4(tmp_path, capsys):
    src_dir = tmp_path / "duanju"
    local_merged = src_dir / "output" / "DONE" / "DramaX" / "merged"
    local_merged.mkdir(parents=True)
    (local_merged / "DramaX - Full ID Softsub.mkv").write_bytes(b"mkv")
    (src_dir / "input" / "DONE" / "DramaX").mkdir(parents=True)

    class _FakeClient:
        def ensure_folder(self, parent_id, name):
            return f"{parent_id}/{name}"

        def move_rename_folder(self, *a, **kw):
            pass

        def upload_tree(self, local_dir, out_id):
            return 1

        def find_child(self, parent_id, name, folders_only=False):
            if parent_id == "out-123" and name == "merged":
                return {"id": "merged-456", "name": "merged", "mimeType": "application/vnd.google-apps.folder"}
            return None

        def list_children(self, parent_id, folders_only=False):
            if parent_id == "merged-456":
                return [
                    {"id": "mp4-id", "name": "DramaX - Full ID Hardsub.mp4", "mimeType": "video/mp4"},
                    {"id": "mkv-id", "name": "DramaX - Full ID Softsub.mkv", "mimeType": "video/x-matroska"},
                    {"id": "srt-id", "name": "DramaX - Full ID.srt", "mimeType": "text/plain"},
                ]
            return []

    import colab_cli_runner as runner
    state_rec = {
        "orig_name": "DramaX",
        "in_id": "in-123",
        "in_parent_id": "in-done",
        "out_id": "out-123",
        "out_parent_id": "out-done",
        "remote_in": ("DONE", "DramaX"),
        "remote_out": ("DONE", "DramaX"),
        "last_out_snap": None,
    }
    runner._drive_push_series_state(_FakeClient(), "base-id", state_rec, str(src_dir), checkpoint=False)
    out = capsys.readouterr().out
    assert "[drive] url DramaX | DramaX - Full ID Softsub.mkv -> https://drive.google.com/file/d/mkv-id/view" in out



def test_gdrive_resumable_upload_live_progress_has_sys(tmp_path, monkeypatch):
    from shared.gdrive_api import GDriveClient, RESUMABLE_CHUNK_SIZE

    big_file = tmp_path / "big_softsub.mkv"
    big_file.write_bytes(b"0" * (RESUMABLE_CHUNK_SIZE + 1024))

    class _FakeResp:
        def __init__(self, status_code, headers=None, json_data=None):
            self.status_code = status_code
            self.headers = headers or {}
            self._json = json_data or {}

        def json(self):
            return self._json

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    class _FakeSession:
        def __init__(self):
            self.put_calls = 0

        def request(self, method, url, **kw):
            if method == "GET":
                return _FakeResp(200, json_data={"files": []})
            if method == "POST":
                return self.post(url, **kw)
            return self.put(url, **kw)

        def post(self, url, **kw):
            if "oauth2" in url:
                return _FakeResp(200, json_data={"access_token": "tok", "expires_in": 3600})
            return _FakeResp(200, headers={"Location": "https://upload.test/session"})

        def put(self, url, **kw):
            self.put_calls += 1
            if self.put_calls == 1:
                return _FakeResp(308)
            return _FakeResp(200, json_data={"id": "file-123"})

    import io as _io
    buf = _io.StringIO()
    monkeypatch.setenv("SUBA_LIVE_PROGRESS", "1")
    monkeypatch.setattr(sys, "stdout", buf)
    client = GDriveClient("cid", "csec", "rtok", session=_FakeSession())
    fid = client.upload_file(str(big_file), "parent-id", remote_name="big_softsub.mkv")
    assert fid == "file-123"
    out = buf.getvalue()
    assert "@@SUBA_PROG_CLEAR@@" in out
    assert "big_softsub.mkv: 100%" in out


def test_colab_batch_parser_softsub_and_hardsub_flags():
    p = colab_batch.build_parser()
    a_def = p.parse_args(["run", "--dry-run"])
    assert a_def.hardsub is False
    assert a_def.softsub_codec == "srt"
    assert a_def.hardsub_source == "ocr"
    assert a_def.per_episode_mkv is False

    a_hs = p.parse_args(["run", "--hardsub", "--softsub-codec", "ass", "--hardsub-source", "asr", "--per-episode-mkv", "--dry-run"])
    assert a_hs.hardsub is True
    assert a_hs.softsub_codec == "ass"
    assert a_hs.hardsub_source == "asr"
    assert a_hs.per_episode_mkv is True


def test_drive_push_preserves_done_when_remote_merged_video_exists(tmp_path):
    class _FakeClient:
        def __init__(self):
            self.moved = []
            self.uploaded = []

        def find_child(self, parent_id, name, folders_only=False):
            if (parent_id, name) == ("o-hyl", "merged"):
                return {"id": "m-hyl", "name": "merged"}
            return None

        def list_children(self, parent_id, folders_only=False):
            if parent_id == "m-hyl":
                return [{"id": "f1", "name": "Hati yang Liar - Full ID Softsub.mkv", "size": "500000000"}]
            return []

        def ensure_folder(self, parent_id, name):
            return f"{parent_id}/{name}"

        def move_rename_folder(self, folder_id, old_parent_id, new_parent_id, new_name):
            self.moved.append((folder_id, old_parent_id, new_parent_id, new_name))

        def upload_tree(self, local_dir, parent_id):
            self.uploaded.append((local_dir, parent_id))
            return 1

    local_root = tmp_path / "duanju"
    (local_root / "input" / "ON-PROGRESS" / "Hati yang Liar").mkdir(parents=True)
    out_dir = local_root / "output" / "ON-PROGRESS" / "Hati yang Liar"
    (out_dir / "per_episode").mkdir(parents=True)

    fc = _FakeClient()
    state_rec = {
        "orig_name": "Hati yang Liar",
        "remote_in": ("DONE", "Hati yang Liar"),
        "in_id": "i-hyl",
        "in_parent_id": "in-done",
        "remote_out": ("DONE", "Hati yang Liar"),
        "out_id": "o-hyl",
        "out_parent_id": "out-done",
    }
    in_p, out_p = colab_cli_runner._drive_push_series_state(fc, "base", state_rec, str(local_root))
    assert fc.moved == []
    assert state_rec["remote_in"] == ("DONE", "Hati yang Liar")
    assert state_rec["remote_out"] == ("DONE", "Hati yang Liar")
    assert fc.uploaded == [(str(out_dir), "o-hyl")]
    assert (in_p, out_p) == (("ON-PROGRESS", "Hati yang Liar"), ("ON-PROGRESS", "Hati yang Liar"))

    # If a local _review.json exists, demotion to ON-PROGRESS must proceed
    (out_dir / "per_episode" / "001_review.json").write_text("{}", encoding="utf-8")
    colab_cli_runner._drive_push_series_state(fc, "base", state_rec, str(local_root))
    assert state_rec["remote_in"] == ("ON-PROGRESS", "Hati yang Liar")
    assert state_rec["remote_out"] == ("ON-PROGRESS", "Hati yang Liar")
    assert len(fc.moved) == 2


def test_drive_push_checkpoint_skips_noop_and_log_only_changes(tmp_path):
    class _FakeClient:
        def __init__(self):
            self.moved = []
            self.uploaded = []

        def ensure_folder(self, parent_id, name):
            return f"{parent_id}/{name}"

        def move_rename_folder(self, folder_id, old_parent_id, new_parent_id, new_name):
            self.moved.append((folder_id, old_parent_id, new_parent_id, new_name))

        def upload_tree(self, local_dir, parent_id):
            self.uploaded.append((local_dir, parent_id))
            return 1

    local_root = tmp_path / "duanju"
    (local_root / "input" / "ON-PROGRESS" / "Demo").mkdir(parents=True)
    out_dir = local_root / "output" / "ON-PROGRESS" / "Demo"
    (out_dir / "per_episode").mkdir(parents=True)
    (out_dir / "work").mkdir(parents=True)
    (out_dir / "work" / "log-colab.txt").write_text("line1\n", encoding="utf-8")

    fc = _FakeClient()
    state_rec = {
        "orig_name": "Demo",
        "remote_in": ("ON-PROGRESS", "Demo"),
        "in_id": "i-demo",
        "in_parent_id": "in-op",
        "remote_out": ("ON-PROGRESS", "Demo"),
        "out_id": "o-demo",
        "out_parent_id": "out-op",
        "last_out_snap": colab_cli_runner._snapshot_local_tree(str(out_dir), ignore_logs=True),
    }

    # Log-only change (both work/log-colab.txt and root log-colab.txt) -> checkpoint push skips upload_tree
    (out_dir / "work" / "log-colab.txt").write_text("line1\nline2\n", encoding="utf-8")
    (out_dir / "log-colab.txt").write_text("root log\n", encoding="utf-8")
    colab_cli_runner._drive_push_series_state(fc, "base", state_rec, str(local_root), checkpoint=True)
    assert fc.uploaded == []

    # Final push (checkpoint=False) always uploads (including log-colab.txt)
    colab_cli_runner._drive_push_series_state(fc, "base", state_rec, str(local_root), checkpoint=False)
    assert len(fc.uploaded) == 1

    # Real artifact change -> checkpoint push DOES upload
    (out_dir / "per_episode" / "001_id.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nHalo\n", encoding="utf-8")
    colab_cli_runner._drive_push_series_state(fc, "base", state_rec, str(local_root), checkpoint=True)
    assert len(fc.uploaded) == 2


def test_gdrive_client_pool_skips_chunks_and_retries_403_ratelimit(tmp_path, monkeypatch):
    from shared import gdrive_api

    gd = gdrive_api.GDriveClient("cid", "csec", "rtok")
    assert gd.max_workers == 6
    adapter = gd._session.get_adapter("https://")
    assert adapter._pool_maxsize >= 16

    # upload_tree skips work/chunks/*.json and _snapshot_local_tree ignores chunks/
    up_dir = tmp_path / "up"
    (up_dir / "work" / "chunks").mkdir(parents=True)
    (up_dir / "work" / "chunks" / "001.json").write_text("{}", encoding="utf-8")
    (up_dir / "per_episode").mkdir(parents=True)
    (up_dir / "per_episode" / "001_id.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")
    assert "work/chunks/001.json" not in colab_cli_runner._snapshot_local_tree(str(up_dir), ignore_logs=True)

    uploaded_names = []
    monkeypatch.setattr(gd, "list_children", lambda fid, folders_only=False: [])
    monkeypatch.setattr(gd, "ensure_folder", lambda fid, nm: f"{fid}/{nm}")
    monkeypatch.setattr(gd, "upload_file", lambda lp, fid, rn=None, ex=None: uploaded_names.append(rn) or "id")
    assert gd.upload_tree(str(up_dir), "root") == 1
    assert uploaded_names == ["001_id.srt"]

    # download_tree skips 'chunks' folders automatically
    walked = []
    def _fake_list(fid, folders_only=False):
        walked.append(fid)
        if fid == "root":
            return [
                {"id": "c-id", "name": "chunks", "mimeType": gdrive_api.FOLDER_MIME},
                {"id": "p-id", "name": "per_episode", "mimeType": gdrive_api.FOLDER_MIME},
            ]
        return []
    monkeypatch.setattr(gd, "list_children", _fake_list)
    gd.download_tree("root", str(tmp_path / "dl"))
    assert "c-id" not in walked and "p-id" in walked

    # _req retries on HTTP 403 userRateLimitExceeded and succeeds on attempt 2
    calls = {"n": 0}
    class _FakeResp:
        def __init__(self, status_code, text=""):
            self.status_code = status_code
            self.text = text
        def json(self):
            return {"access_token": "tok", "expires_in": 3600}
        def raise_for_status(self):
            pass

    class _FakeSess:
        def post(self, *a, **kw):
            return _FakeResp(200)
        def request(self, *a, **kw):
            calls["n"] += 1
            if calls["n"] == 1:
                return _FakeResp(403, '{"error":{"errors":[{"reason":"userRateLimitExceeded"}]}}')
            return _FakeResp(200, "ok")

    monkeypatch.setattr(gdrive_api.time, "sleep", lambda _s: None)
    gd_r = gdrive_api.GDriveClient("cid", "csec", "rtok", session=_FakeSess())
    resp = gd_r._req("GET", "https://example.com")
    assert resp.status_code == 200 and calls["n"] == 2


def test_write_temp_secrets_file_preserves_comma_for_multiline_gemini_keys():
    tmp_path = colab_batch._write_temp_secrets_file(
        {"GEMINI_API_KEYS": "AIza1\nAIza2\r\nAIza3, AIza2", "GEMINI_API_KEY": "AIza1\n"}
    )
    try:
        with open(tmp_path, encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
    finally:
        os.remove(tmp_path)
    assert lines == ["GEMINI_API_KEYS=AIza1,AIza2,AIza3", "GEMINI_API_KEY=AIza1"]


def test_is_transient_err_and_fatal_colab_hang_detection():
    assert colab_batch.ColabCli._is_transient_err("RuntimeError: Connection was lost.")
    assert colab_batch._is_fatal_colab_hang("RuntimeError: Connection was lost.")
    assert colab_batch._is_fatal_colab_hang("RuntimeError: Kernel dead before the code finished.")
    assert not colab_batch._is_fatal_colab_hang("[cli] normal output")


def test_exec_code_kills_hung_child_and_retries_after_connection_lost(tmp_path):
    counter_file = tmp_path / "attempt.txt"
    fake_cli = tmp_path / "fake_colab.py"
    fake_cli.write_text(
        "import sys, time\n"
        f"p = {str(counter_file)!r}\n"
        "try:\n"
        "    n = int(open(p).read())\n"
        "except FileNotFoundError:\n"
        "    n = 0\n"
        "n += 1\n"
        "open(p, 'w').write(str(n))\n"
        "if n == 1:\n"
        "    print('RuntimeError: Connection was lost.', flush=True)\n"
        "    time.sleep(30)\n"
        "print('OK attempt 2', flush=True)\n",
        encoding="utf-8",
    )
    if os.name == "nt":
        # Avoid cmd.exe wrapper keeping grand-child stdout pipe open after terminate()
        cli = colab_batch.ColabCli(exe=sys.executable, use_rich=False, hang_grace_sec=0.3)
        orig_run = cli._run

        def _patched_run(args, **kw):
            return orig_run([str(fake_cli)] + list(args), **kw)

        cli._run = _patched_run
    else:
        wrapper = tmp_path / "fake_colab.sh"
        wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{fake_cli}" "$@"\n', encoding="utf-8")
        os.chmod(wrapper, 0o755)
        cli = colab_batch.ColabCli(exe=str(wrapper), use_rich=False, hang_grace_sec=0.3)

    res = cli.exec_code("suba-batch", "print('hi')", timeout=0, retries=3)
    assert res.returncode == 0
    assert int(counter_file.read_text(encoding="utf-8")) == 2


def test_gdrive_client_shared_drive_scope_and_resolve_path():
    from shared import gdrive_api

    captured = []

    class _Resp:
        status_code = 200

        def __init__(self, data):
            self._data = data

        def json(self):
            return self._data

        def raise_for_status(self):
            pass

    class _Sess:
        def post(self, url, data=None, timeout=30):
            return _Resp({"access_token": "at", "expires_in": 3600})

        def request(self, method, url, headers=None, params=None, **kw):
            captured.append((method, params or {}))
            if "name = 'Archive'" in (params or {}).get("q", ""):
                return _Resp({"files": [{"id": "arch-1", "name": "Archive", "mimeType": gdrive_api.FOLDER_MIME}]})
            return _Resp({"files": []})

    client = gdrive_api.GDriveClient("cid", "csec", "rtok", session=_Sess(), drive_id="0A-shared")
    resolved = client.resolve_path("Archive", create=False)
    assert resolved == "arch-1"
    assert captured, "expected Drive API calls"
    first_params = captured[0][1]
    assert first_params.get("corpora") == "drive"
    assert first_params.get("driveId") == "0A-shared"
    assert "'0A-shared' in parents" in first_params.get("q", "")

    client.list_children("arch-1", folders_only=True)
    second_params = captured[1][1]
    assert second_params.get("corpora") == "drive"
    assert second_params.get("driveId") == "0A-shared"


def test_colab_batch_isolated_mode_and_community_preset(tmp_path, capsys, monkeypatch):
    iso_dir = tmp_path / "iso_job"
    iso_dir.mkdir()
    fake_env = tmp_path / ".env.colab"
    fake_env.write_text("GEMINI_API_KEY=host-secret-must-not-load\n", encoding="utf-8")
    for k in colab_batch.API_SECRET_KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.delenv("RCLONE_CONFIG_PATH", raising=False)
    monkeypatch.delenv("RCLONE_CONFIG", raising=False)

    # Without rclone.conf inside iso_dir, find_rclone_config MUST return "" (no host fallback)
    assert colab_batch.find_rclone_config({}, isolated_home=str(iso_dir)) == ""

    # load_merged_env with no_env_file=True ignores .env.colab completely
    merged = colab_batch.load_merged_env(str(fake_env), no_env_file=True)
    assert "GEMINI_API_KEY" not in merged

    rc = colab_batch.main([
        "run",
        "--env-file", str(fake_env),
        "--no-env-file",
        "--isolated-home", str(iso_dir),
        "--session-name", "suba-deadbeef",
        "--drive-id", "0A-shared",
        "--community-preset",
        "--structured-telemetry",
        "--hardsub",
        "--no-asr",
        "--720p",
        "--keep",
        "--drive-mode", "drivemount",
        "--dry-run",
    ])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["session"] == "suba-deadbeef"
    assert plan["drive_id"] == "0A-shared"
    assert plan["community_preset"] is True
    assert plan["structured_telemetry"] is True
    assert plan["output_format"] == "softsub"
    assert plan["softsub_codec"] == "srt"
    assert plan["enable_asr"] is True
    assert plan["output_720p"] is False
    assert plan["keep"] is False
    assert plan["secret_keys_loaded"] == []

    # _write_temp_secrets_file respects dir_path
    sec_path = colab_batch._write_temp_secrets_file({"GEMINI_API_KEY": "k1"}, dir_path=str(iso_dir))
    try:
        assert os.path.dirname(os.path.abspath(sec_path)) == os.path.abspath(str(iso_dir))
    finally:
        os.remove(sec_path)


def test_colab_cli_isolated_home_env_and_telemetry(tmp_path, capsys, monkeypatch):
    iso_dir = tmp_path / "shm_job"
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import json, os\n"
        "print(json.dumps({\n"
        "  'HOME': os.environ.get('HOME'),\n"
        "  'XDG_CONFIG_HOME': os.environ.get('XDG_CONFIG_HOME'),\n"
        "  'XDG_DATA_HOME': os.environ.get('XDG_DATA_HOME'),\n"
        "  'XDG_CACHE_HOME': os.environ.get('XDG_CACHE_HOME'),\n"
        "  'PYTHON_KEYRING_BACKEND': os.environ.get('PYTHON_KEYRING_BACKEND'),\n"
        "}))\n",
        encoding="utf-8",
    )
    cli = colab_batch.ColabCli(exe=sys.executable, use_rich=False, isolated_home=str(iso_dir))
    res = cli._run([str(probe)], capture=True)
    env_seen = json.loads(res.stdout.strip())
    assert env_seen["HOME"] == str(iso_dir)
    assert env_seen["XDG_CONFIG_HOME"] == os.path.join(str(iso_dir), ".config")
    assert env_seen["XDG_DATA_HOME"] == os.path.join(str(iso_dir), ".local", "share")
    assert env_seen["XDG_CACHE_HOME"] == os.path.join(str(iso_dir), ".cache")
    assert env_seen["PYTHON_KEYRING_BACKEND"] == "keyrings.alt.file.PlaintextKeyring"

    monkeypatch.delenv("SUBA_STRUCTURED_TELEMETRY", raising=False)
    prog_cb, stat_cb = colab_cli_runner.make_cli_progress_printer(interval_s=0.0)
    stat_cb({"series_idx": 1, "series_total": 1, "series": "Drama", "stage": "ocr"})
    prog_cb({"desc": "[ocr]", "n": 1, "total": 2, "postfix": "", "rate": 1.0, "eta": 1.0, "done": False})
    assert "[suba-telemetry]" not in capsys.readouterr().out

    monkeypatch.setenv("SUBA_STRUCTURED_TELEMETRY", "1")
    prog_cb2, stat_cb2 = colab_cli_runner.make_cli_progress_printer(interval_s=0.0)
    stat_cb2({"series_idx": 1, "series_total": 1, "series": "Drama", "stage": "translate"})
    prog_cb2({"desc": "[tr]", "n": 2, "total": 2, "postfix": "", "rate": 1.0, "eta": 0.0, "done": True})
    out = capsys.readouterr().out
    assert "[suba-telemetry]" in out
    t_lines = [json.loads(ln[len("[suba-telemetry] "):]) for ln in out.splitlines() if ln.startswith("[suba-telemetry] ")]
    assert any(ev["event"] == "stage" and ev["stage"] == "translate" for ev in t_lines)
    assert any(ev["event"] == "progress" and ev["pct"] == 100 for ev in t_lines)


def test_drive_select_targets_and_cli_dry_run_all_waiting(capsys):
    entries = [
        {"name": "DramaOnProg", "in_status": "ON-PROGRESS", "out_status": "ON-PROGRESS"},
        {"name": "DramaWait", "in_status": "WAITING", "out_status": None},
        {"name": "DramaDone", "in_status": "DONE", "out_status": "DONE"},
    ]
    picked = colab_cli_runner._drive_select_targets(entries, "ALL_WAITING")
    assert [e["name"] for e in picked] == ["DramaWait"]

    picked_done_ignored = colab_cli_runner._drive_select_targets(entries, "ALL_WAITING", include_done=True)
    assert [e["name"] for e in picked_done_ignored] == ["DramaWait"]

    parser = colab_batch.build_parser()
    args = parser.parse_args(["run", "--series", "ALL_WAITING", "--dry-run"])
    rc = colab_batch.cmd_run(args)
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["selection"] == "ALL_WAITING"
