import os
import pprint
import re
import sys
from pathlib import Path

try:
    import yaml
except ImportError:
    raise SystemExit("PyYAML tidak ada: pip install pyyaml")

SRC_DIR = Path(__file__).resolve().parent
SHARED_DIR = SRC_DIR / "shared"
REPO_DIR = SRC_DIR.parent.parent
INCLUDE_RE = re.compile(r"^# @include (\S+)\s*$", re.MULTILINE)
USER_CONFIG_MARKER = "# __USER_CONFIG_END__"

STAGE_CELLS = {
    "calibrate": ["cell_02c_calibrate.py"],
    "ocr": [
        "cell_01b_validate.py",
        "cell_01c_debug_log.py",
        "cell_02_preflight.py",
        "cell_03_extract.py",
        "cell_04_ocr.py",
        "cell_05_whisper.py",
    ],
    "translate": [
        "cell_01b_validate.py",
        "cell_01c_debug_log.py",
        "cell_06_translate.py",
    ],
    "render": [
        "cell_01b_validate.py",
        "cell_07_render.py",
    ],
    "retry": [
        "cell_01b_validate.py",
        "cell_01c_debug_log.py",
        "cell_07b_retry_failed.py",
    ],
    "merge_srt": [
        "cell_01b_validate.py",
        "cell_08_merge_srt.py",
    ],
    "merge_vid": ["cell_09_merge_vid.py"],
}

STAGE_AFTER = {
    "ocr": {"cell_02_preflight.py": "preflight(min_free_gb=5)"},
}


def load_profiles(repo_dir=REPO_DIR):
    with open(Path(repo_dir) / "profiles.yaml", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    defaults = data.get("defaults") or {}
    out = {}
    for name, prof in (data.get("profiles") or {}).items():
        merged = dict(defaults)
        merged.update(prof or {})
        out[name] = merged
    return out


def extract_user_config_block(src_dir=SRC_DIR):
    text = (Path(src_dir) / "cell_01_config.py").read_text(encoding="utf-8")
    if USER_CONFIG_MARKER not in text:
        raise RuntimeError(f"Marker {USER_CONFIG_MARKER} tidak ditemukan di cell_01_config.py")
    return text.split(USER_CONFIG_MARKER, 1)[0].strip()


def _exec_shared_once(ns, inc_name, shared_dir=SHARED_DIR):
    loaded = ns.setdefault("_SUBA_LOADED_SHARED", set())
    if inc_name in loaded:
        return
    inc_path = Path(shared_dir) / inc_name
    code_text = inc_path.read_text(encoding="utf-8")
    exec(compile(code_text, str(inc_path), "exec"), ns)
    loaded.add(inc_name)


def _run_source_with_includes(ns, code_text, filename, shared_dir=SHARED_DIR):
    src_parent = str(Path(filename).resolve().parent)
    if src_parent not in sys.path:
        sys.path.insert(0, src_parent)
    for inc_name in INCLUDE_RE.findall(code_text):
        _exec_shared_once(ns, inc_name, shared_dir=shared_dir)
    stripped = INCLUDE_RE.sub("", code_text)
    exec(compile(stripped, str(filename), "exec"), ns)


def run_config(ns, profile="colab", repo_dir=REPO_DIR, src_dir=SRC_DIR, shared_dir=SHARED_DIR):
    cfg_path = Path(src_dir) / "cell_01_config.py"
    raw = cfg_path.read_text(encoding="utf-8")
    if USER_CONFIG_MARKER not in raw:
        raise RuntimeError(f"Marker {USER_CONFIG_MARKER} tidak ditemukan di cell_01_config.py")
    user_block, body = raw.split(USER_CONFIG_MARKER, 1)

    defaults_ns = {}
    exec(compile(user_block, str(cfg_path) + ":defaults", "exec"), defaults_ns)
    for k, v in defaults_ns.items():
        if not k.startswith("__"):
            ns.setdefault(k, v)

    profiles_src = (
        "PROFILES = " + pprint.pformat(load_profiles(repo_dir), indent=1, width=100, sort_dicts=False)
    )
    body = body.replace('PROFILE = "colab"  # __PROFILE_NAME__', f'PROFILE = "{profile}"')
    body = body.replace("PROFILES = {}  # __PROFILES_JSON__", profiles_src)
    _run_source_with_includes(ns, body, cfg_path, shared_dir=shared_dir)


def run_cells(ns, names, after_cell=None, src_dir=SRC_DIR, shared_dir=SHARED_DIR):
    extra = after_cell or {}
    for name in names:
        cell_path = Path(src_dir) / name
        text = cell_path.read_text(encoding="utf-8")
        _run_source_with_includes(ns, text, cell_path, shared_dir=shared_dir)
        tail = str(extra.get(name) or "").strip()
        if tail:
            exec(compile(tail, f"{name}:after", "exec"), ns)


def run_stage(ns, stage_name, src_dir=SRC_DIR, shared_dir=SHARED_DIR):
    if stage_name not in STAGE_CELLS:
        raise KeyError(
            f"Stage '{stage_name}' tidak dikenal (pilihan: {', '.join(STAGE_CELLS)})"
        )
    run_cells(
        ns,
        STAGE_CELLS[stage_name],
        after_cell=STAGE_AFTER.get(stage_name),
        src_dir=src_dir,
        shared_dir=shared_dir,
    )


def run_batch(ns, src_dir=SRC_DIR, shared_dir=SHARED_DIR):
    run_cells(
        ns,
        ["cell_03b_batch.py"],
        src_dir=src_dir,
        shared_dir=shared_dir,
    )
