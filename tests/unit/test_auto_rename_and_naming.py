import json
import os
import subprocess
import sys

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(BASE, "notebook", "src")
SHARED = os.path.join(SRC, "shared")
for p in (BASE, SRC, SHARED):
    if p not in sys.path:
        sys.path.insert(0, p)

from batch_runner import run_batch_pipeline  # noqa: E402
from build_colab_nb import expand_includes  # noqa: E402
from series_sync import discover_series, inspect_series_progress, rename_series_dirs  # noqa: E402
from srt_utils import (  # noqa: E402
    episode_number_prefix,
    find_rendered_episode_path,
    list_rendered_hardsub_videos,
    merged_output_paths,
    rendered_episode_filename,
    resolve_series_title,
    sanitize_title_name,
)


def _read_expanded(cell_name):
    with open(os.path.join(SRC, cell_name), encoding="utf-8") as f:
        return expand_includes(f.read(), SHARED)


def test_title_sanitization_and_output_filenames(tmp_path):
    assert sanitize_title_name('Angin: Laut/Danau? "Hati" * 1') == "Angin Laut Danau Hati 1"
    assert sanitize_title_name("CON") == "CON_"
    assert resolve_series_title({"title_id": "Angin Laut", "title_zh": "海风"}, "74774") == "Angin Laut"
    assert resolve_series_title({"title_id": "", "title_zh": "海风拂心湖"}, "74774") == "海风拂心湖"
    assert resolve_series_title({}, "Drama Manual") == "Drama Manual"

    assert episode_number_prefix("001_7477471354791398462_1080p") == "001"
    assert episode_number_prefix("第000012集") == "012"
    assert episode_number_prefix("random_vid", index=5) == "005"

    assert rendered_episode_filename("001_abc", title="Angin Laut") == "001 - Angin Laut.mp4"
    assert rendered_episode_filename("001_abc", title="") == "001_abc_id_hardsub.mp4"

    m_titled = merged_output_paths(str(tmp_path), "Angin Laut")
    assert m_titled["video"].endswith("Angin Laut - Full ID Hardsub.mp4")
    assert m_titled["srt_id"].endswith("Angin Laut - Full ID.srt")
    assert m_titled["srt_zh"].endswith("Angin Laut - Full ZH.srt")
    assert m_titled["chapters"].endswith("Angin Laut - Chapters.txt")

    m_legacy = merged_output_paths(str(tmp_path), "")
    assert m_legacy["video"].endswith("merged_all_episodes_id_hardsub.mp4")
    assert m_legacy["srt_id"].endswith("merged_all_id.srt")

    hard_dir = tmp_path / "hard"
    hard_dir.mkdir()
    p_new = hard_dir / "001 - Angin Laut.mp4"
    p_new.write_bytes(b"mp4")
    p_old = hard_dir / "002_abc_id_hardsub.mp4"
    p_old.write_bytes(b"mp4")
    assert find_rendered_episode_path(str(hard_dir), "001_abc", title="Angin Laut", index=1) == str(p_new)
    assert find_rendered_episode_path(str(hard_dir), "002_abc", title="Angin Laut", index=2) == str(p_old)
    assert [os.path.basename(x) for x in list_rendered_hardsub_videos(str(hard_dir))] == [
        "001 - Angin Laut.mp4",
        "002_abc_id_hardsub.mp4",
    ]


def test_rename_series_dirs_and_collision(tmp_path):
    in_root = tmp_path / "input"
    out_root = tmp_path / "output"
    cur_in = in_root / "ON-PROGRESS" / "7477420292994763801"
    cur_out = out_root / "ON-PROGRESS" / "7477420292994763801"
    cur_in.mkdir(parents=True)
    cur_out.mkdir(parents=True)
    (cur_in / "001.mp4").write_bytes(b"mp4")
    (cur_out / "drama_context.yaml").write_text("title_id: Angin Laut\n", encoding="utf-8")

    # Existing series with the same name in DONE -> collision suffix (2)
    (out_root / "DONE" / "Angin Laut").mkdir(parents=True)

    final_name, new_in, new_out, ok = rename_series_dirs(
        "7477420292994763801",
        "Angin Laut",
        str(in_root),
        str(out_root),
        str(cur_in),
        str(cur_out),
        kaggle_mode=False,
    )
    assert ok is True and final_name == "Angin Laut (2)"
    assert os.path.isdir(new_in) and os.path.isdir(new_out)
    assert not cur_in.exists() and not cur_out.exists()
    assert (out_root / "DONE" / "Angin Laut").is_dir()


def test_auto_rename_via_refresh_drama_context_and_alias_select(tmp_path):
    duanju = tmp_path / "duanju"
    rand_id = "7477420292994763801"
    ep_dir = duanju / "input" / "WAITING" / rand_id
    ep_dir.mkdir(parents=True)
    (ep_dir / "001_7477.mp4").write_bytes(b"mp4")
    (ep_dir / "series.json").write_text(
        json.dumps({"title": "海风拂心湖", "intro": "test", "episodeCount": 1}, ensure_ascii=False),
        encoding="utf-8",
    )
    (duanju / "output").mkdir(parents=True)

    cfg_src = _read_expanded("cell_01_config.py")
    ns = {
        "__name__": "__main__",
        "MAX_EPISODES": 0,
        "DUANJU_ROOT": str(duanju),
        "EPISODES_DIR": str(ep_dir),
        "BASE_OUT_DIR": str(duanju / "output" / "ON-PROGRESS" / rand_id),
    }
    exec(compile(cfg_src, "cfg_ren", "exec"), ns)
    ns["DUANJU_ROOT"] = str(duanju)
    ns["_get_series_roots"] = lambda plat=None: (str(duanju / "input"), str(duanju / "output"), False)
    ns["sync_all_series"](quiet=True)
    ns["select_series"](rand_id)
    ns["ensure_series_on_progress"]("calibrate")

    # Stub load_or_build_drama_context to simulate extracted translated title_id
    ns["load_or_build_drama_context"] = lambda *a, **kw: (
        {"title_zh": "海风拂心湖", "title_id": "Angin Laut Menyentuh Danau Hati", "names": {}},
        "hash1",
    )
    ns["refresh_drama_context"](auto_extract=True)

    assert ns["DRAMA_NAME"] == "Angin Laut Menyentuh Danau Hati"
    assert (duanju / "input" / "ON-PROGRESS" / "Angin Laut Menyentuh Danau Hati").is_dir()
    assert (duanju / "output" / "ON-PROGRESS" / "Angin Laut Menyentuh Danau Hati").is_dir()
    assert not (duanju / "input" / "ON-PROGRESS" / rand_id).exists()

    # Subsequent select_series with old random key resolves cleanly via alias
    hit = ns["select_series"](rand_id)
    assert hit["name"] == "Angin Laut Menyentuh Danau Hati"

    # discover_series sees 0 conflicts and clean title
    disc = discover_series(str(duanju / "input"), str(duanju / "output"), kaggle_mode=False)
    assert len(disc) == 1 and disc[0]["name"] == "Angin Laut Menyentuh Danau Hati" and disc[0]["conflict"] is False

    # AUTO_RENAME_SERIES=False disables rename
    ns["AUTO_RENAME_SERIES"] = False
    assert ns["maybe_rename_active_series"]({"title_id": "Judul Lain"}) is False


def test_titled_render_merge_and_progress_detection(tmp_path):
    duanju = tmp_path / "duanju"
    ep_dir = duanju / "input" / "ON-PROGRESS" / "Angin Laut"
    out_dir = duanju / "output" / "ON-PROGRESS" / "Angin Laut"
    per_ep = out_dir / "per_episode"
    hard_dir = out_dir / "episodes_hardsub_id"
    merged_dir = out_dir / "merged"
    work_dir = out_dir / "work"
    for d in (ep_dir, per_ep, hard_dir, merged_dir, work_dir):
        d.mkdir(parents=True)

    vid = ep_dir / "001_7477.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=24",
         "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "1",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(vid)],
        check=True,
    )
    (per_ep / "001_7477_ocr.json").write_text(
        json.dumps({
            "episode": "001_7477",
            "duration": 1.0,
            "width": 320,
            "height": 240,
            "segments": [{"start": 0.1, "end": 0.9, "text_zh": "你好", "text_id": "Halo", "bbox": [0.2, 0.7, 0.8, 0.8]}],
        }),
        encoding="utf-8",
    )
    (per_ep / "001_7477_id.srt").write_text("1\n00:00:00,100 --> 00:00:00,900\nHalo\n\n", encoding="utf-8")

    cfg_src = _read_expanded("cell_01_config.py")
    ns = {
        "__name__": "__main__",
        "MAX_EPISODES": 0,
        "DRAMA_NAME": "Angin Laut",
        "EPISODES_DIR": str(ep_dir),
        "BASE_OUT_DIR": str(out_dir),
    }
    exec(compile(cfg_src, "cfg_t", "exec"), ns)
    ns["DRAMA_NAME"] = "Angin Laut"
    ns["DRAMA_CONTEXT"] = {"title_id": "Angin Laut", "title_zh": "海风"}
    ns["EPISODES_DIR"] = str(ep_dir)
    ns["BASE_OUT_DIR"] = str(out_dir)
    ns["PER_EP_DIR"] = str(per_ep)
    ns["HARDSUB_EP_DIR"] = str(hard_dir)
    ns["MERGED_DIR"] = str(merged_dir)
    ns["WORK_DIR"] = str(work_dir)
    ns["LOCAL_DIR"] = str(tmp_path / "local")
    ns["OUTPUT_FORMAT"] = "hardsub"
    ns["MAX_EPISODES"] = 200
    ns["_SERIES_NEEDS_SELECTION"] = False

    exec(compile(_read_expanded("cell_01b_validate.py"), "val_t", "exec"), ns)
    exec(compile(_read_expanded("cell_07_render.py"), "ren_t", "exec"), ns)
    assert (hard_dir / "001 - Angin Laut.mp4").is_file()

    exec(compile(_read_expanded("cell_08_merge_srt.py"), "msrt_t", "exec"), ns)
    assert (merged_dir / "Angin Laut - Full ID.srt").is_file()
    assert (merged_dir / "Angin Laut - Full ZH.srt").is_file()
    assert (merged_dir / "Angin Laut - Chapters.txt").is_file()

    exec(compile(_read_expanded("cell_09_merge_vid.py"), "mvid_t", "exec"), ns)
    assert (merged_dir / "Angin Laut - Full ID Hardsub.mp4").is_file()

    prog = inspect_series_progress(str(ep_dir), str(out_dir))
    assert prog["status"] == "DONE" and prog["render_done"] == 1 and prog["merged_srt"] and prog["merged_video"]


def test_batch_runner_stage_first_tracks_renamed_series(tmp_path):
    in_dir = tmp_path / "input" / "WAITING" / "99999"
    out_root = tmp_path / "output"
    in_dir.mkdir(parents=True)
    out_root.mkdir(parents=True)
    (in_dir / "001.mp4").write_bytes(b"mp4")

    entries = [{
        "key": "99999",
        "name": "99999",
        "status": "WAITING",
        "conflict": False,
        "input_dir": str(in_dir),
        "output_dir": str(out_root / "ON-PROGRESS" / "99999"),
    }]
    ns = {
        "MAX_EPISODES": 200,
        "LOCAL_DIR": str(tmp_path / "local"),
        "_SERIES_ENTRIES": entries,
        "_get_series_roots": lambda: (str(tmp_path / "input"), str(out_root), False),
    }
    aliases = {}

    def select_series(key):
        k = aliases.get(key.lower(), key)
        e = entries[0]
        ns["DRAMA_NAME"] = e["name"]
        ns["DRAMA_CONTEXT"] = {"title_id": e["name"]} if e["name"] != "99999" else {}
        ns["EPISODES_DIR"] = e["input_dir"]
        ns["BASE_OUT_DIR"] = e["output_dir"]
        ns["PER_EP_DIR"] = os.path.join(e["output_dir"], "per_episode")
        ns["HARDSUB_EP_DIR"] = os.path.join(e["output_dir"], "episodes_hardsub_id")
        ns["MERGED_DIR"] = os.path.join(e["output_dir"], "merged")
        ns["WORK_DIR"] = os.path.join(e["output_dir"], "work")
        for d in (ns["PER_EP_DIR"], ns["HARDSUB_EP_DIR"], ns["MERGED_DIR"], ns["WORK_DIR"]):
            os.makedirs(d, exist_ok=True)
        return e

    ns["select_series"] = select_series
    seen_names = []

    def runner(target_ns, stg):
        if stg == "calibrate":
            aliases["99999"] = "Judul Bersih"
            entries[0]["name"] = "Judul Bersih"
            entries[0]["key"] = "Judul Bersih"
            target_ns["DRAMA_NAME"] = "Judul Bersih"
            target_ns["DRAMA_CONTEXT"] = {"title_id": "Judul Bersih"}
        seen_names.append((stg, target_ns["DRAMA_NAME"]))
        if stg == "render":
            with open(os.path.join(target_ns["PER_EP_DIR"], "001_ocr.json"), "w", encoding="utf-8") as f:
                json.dump({"segments": [{"start": 0.0, "end": 1.0, "text_zh": "你好", "text_id": "Halo"}]}, f)
            with open(os.path.join(target_ns["PER_EP_DIR"], "001_id.srt"), "w", encoding="utf-8") as f:
                f.write("1\n00:00:00,000 --> 00:00:01,000\nHalo\n")
            with open(os.path.join(target_ns["HARDSUB_EP_DIR"], "001 - Judul Bersih.mp4"), "wb") as f:
                f.write(b"mp4")

    summary = run_batch_pipeline(
        ns,
        selection="ALL_ACTIVE",
        order="stage_first",
        stage_runner=runner,
    )
    assert summary["series"][0]["name"] == "Judul Bersih"
    assert summary["series"][0]["status"] == "DONE"
    assert seen_names[-1] == ("merge_vid", "Judul Bersih")
