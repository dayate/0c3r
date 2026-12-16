import argparse, json, os, pprint, re
from pathlib import Path

try:
    import yaml
except ImportError:
    raise SystemExit("PyYAML tidak ada: pip install pyyaml")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SRC = os.path.join(HERE, "src")
SHARED = os.path.join(SRC, "shared")
INCLUDE_RE = re.compile(r"^# @include (\S+)\s*$", re.MULTILINE)
DEFAULT_REPO_URL = "https://github.com/dayate/0c3r.git"
DEFAULT_BRANCH = "main"
USER_CONFIG_MARKER = "# __USER_CONFIG_END__"


def expand_includes(text, shared_dir=SHARED):
    def repl(m):
        return (Path(shared_dir) / m.group(1)).read_text(encoding="utf-8").rstrip("\n")
    return INCLUDE_RE.sub(repl, text)


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read().rstrip("\n")


def code(name):
    return expand_includes(read(os.path.join(SRC, name)))


def combine_cells(names, shared_dir=SHARED, after_cell=None):
    seen = set()
    parts = []
    extra = after_cell or {}

    def _expand_once(text):
        def _repl(m):
            inc = m.group(1)
            if inc in seen:
                return ""
            seen.add(inc)
            return (Path(shared_dir) / inc).read_text(encoding="utf-8").rstrip("\n")

        return INCLUDE_RE.sub(_repl, text)

    for name in names:
        txt = _expand_once(read(os.path.join(SRC, name))).strip()
        if txt:
            parts.append(txt)
        tail = str(extra.get(name) or "").strip()
        if tail:
            parts.append(tail)
    return "\n\n".join(parts)


def c(src, kind="code"):
    lines = src.split("\n")
    if kind == "code":
        return {"cell_type": "code", "execution_count": None, "metadata": {},
                "outputs": [], "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}


def load_profiles():
    with open(os.path.join(REPO, "profiles.yaml"), encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    defaults = data.get("defaults") or {}
    out = {}
    for name, prof in (data.get("profiles") or {}).items():
        merged = dict(defaults)
        merged.update(prof or {})
        out[name] = merged
    return out


def _repo_sync_snippet(repo_dir):
    return (
        f'SUBA_REPO_URL = "{DEFAULT_REPO_URL}"\n'
        f'SUBA_BRANCH = "{DEFAULT_BRANCH}"\n'
        f'SUBA_REPO_DIR = "{repo_dir}"\n\n'
        "import os, subprocess, sys\n"
        'if os.path.isdir(os.path.join(SUBA_REPO_DIR, ".git")):\n'
        '    subprocess.run(["git", "-C", SUBA_REPO_DIR, "fetch", "--depth", "1", "origin", SUBA_BRANCH], check=True)\n'
        '    subprocess.run(["git", "-C", SUBA_REPO_DIR, "reset", "--hard", "FETCH_HEAD"], check=True)\n'
        "else:\n"
        '    subprocess.run(["git", "clone", "--depth", "1", "--branch", SUBA_BRANCH, SUBA_REPO_URL, SUBA_REPO_DIR], check=True)\n'
        '_rev = subprocess.check_output(["git", "-C", SUBA_REPO_DIR, "rev-parse", "--short", "HEAD"], text=True).strip()\n'
        'os.environ["SUBA_REPO_DIR"] = SUBA_REPO_DIR\n'
        '_suba_src = os.path.join(SUBA_REPO_DIR, "notebook", "src")\n'
        "if _suba_src not in sys.path:\n"
        "    sys.path.insert(0, _suba_src)\n"
        'print(f"[setup] repo Suba siap di {SUBA_REPO_DIR} ({SUBA_BRANCH}@{_rev})", flush=True)'
    )


def _bootstrap_src_lines(default_repo_dir):
    return (
        "import os, sys\n"
        f'_suba_root = os.environ.get("SUBA_REPO_DIR") or ("{default_repo_dir}" if os.path.isdir("{default_repo_dir}/notebook/src") else os.getcwd())\n'
        '_suba_src = os.path.join(_suba_root, "notebook", "src")\n'
        "if _suba_src not in sys.path:\n"
        "    sys.path.insert(0, _suba_src)"
    )


def _thin_stage_cell(stage_name, default_repo_dir):
    return (
        _bootstrap_src_lines(default_repo_dir)
        + f'\nfrom nb_runtime import run_stage\nrun_stage(globals(), "{stage_name}")'
    )


def _thin_batch_cell(default_repo_dir):
    return (
        'BATCH_SERIES = []  # contoh: ["Judul A", "Judul B"] atau "ALL_ACTIVE" (kosong = pakai UI)\n'
        'BATCH_ORDER = "series_first"  # "series_first" (disarankan) atau "stage_first"\n'
        'BATCH_STAGES = ["calibrate", "ocr", "translate", "render", "merge_srt", "merge_vid"]\n'
        "BATCH_AUTO_RETRY = True\n"
        "BATCH_CLEAN_LOCAL = True\n\n"
        + _bootstrap_src_lines(default_repo_dir)
        + "\nfrom nb_runtime import run_batch\nrun_batch(globals())"
    )


def main():
    ap = argparse.ArgumentParser(description="Build notebook Suba")
    ap.add_argument("--profile", choices=("colab", "kaggle"), default="colab",
                    help="profil notebook (colab/kaggle)")
    ap.add_argument("--out", default=None,
                    help="file .ipynb hasil (default per profil)")
    ap.add_argument("--check", action="store_true",
                    help="verifikasi notebook target sudah sinkron tanpa menulis ulang")
    args = ap.parse_args()

    profiles = load_profiles()
    prof = profiles[args.profile]
    out_name = ("colab-suba-hardsub-v3.ipynb" if args.profile == "colab"
                else "kaggle-suba-hardsub-v3.ipynb")
    out = args.out or os.path.join(HERE, out_name)

    default_repo_dir = "/content/Suba" if args.profile == "colab" else "/kaggle/working/Suba"
    raw_cfg = read(os.path.join(SRC, "cell_01_config.py"))
    if USER_CONFIG_MARKER not in raw_cfg:
        raise SystemExit(f"Marker {USER_CONFIG_MARKER} tidak ditemukan di cell_01_config.py")
    user_cfg_block = raw_cfg.split(USER_CONFIG_MARKER, 1)[0].strip()

    config = (
        user_cfg_block
        + "\n\n"
        + _bootstrap_src_lines(default_repo_dir)
        + "\nfrom nb_runtime import run_config\n"
        + f'run_config(globals(), profile="{args.profile}")'
    )

    if prof.get("mount_drive"):
        setup_md = "## 1 — Setup Runtime (Mount Drive & Install Dependensi, 1x per sesi)"
        setup_code = (
            "from google.colab import drive\n"
            "drive.mount('/content/drive')\n"
            "print('Google Drive berhasil di-mount!')\n\n"
            + _repo_sync_snippet(default_repo_dir)
            + "\n\n"
            + read(os.path.join(SRC, "cell_00a_install.py"))
        )
    else:
        setup_md = (
            "## 1 — Setup Runtime Kaggle (Dataset & Install Dependensi, 1x per sesi)\n"
            "- Upload episode sebagai **dataset privat** di Kaggle (Add Data → Upload).\n"
            "- Sesuaikan `DRAMA_NAME` atau `EPISODES_DIR` di cell konfigurasi dengan slug dataset-mu,\n"
            "  contoh: `/kaggle/input/duanju-episodes`.\n"
            "- Output + checkpoint ada di `/kaggle/working/suba_hardsub` (maks ~20 GB,\n"
            "  unduh sebelum session berakhir — mesin Kaggle itu ephemeral).\n"
            "- Nyalakan **Internet On** (Settings) supaya API translate/LLM bisa dijangkau\n"
            "  dan 2x T4 bisa memproses OCR cepat V3 secara paralel."
        )
        setup_code = (
            _repo_sync_snippet(default_repo_dir)
            + "\n\n"
            + read(os.path.join(SRC, "cell_00b_install_kaggle.py"))
        )

    cells = [
        c(code("cell_00_intro.md").replace("(Colab GPU)", "(Kaggle GPU)")
          if args.profile == "kaggle" else code("cell_00_intro.md"), "md"),
        c(setup_md, "md"),
        c(setup_code),
        c("## 2 — Konfigurasi Drama (Edit Baris Atas)", "md"),
        c(config),
        c("## 3 — Kalibrasi Konteks & ROI (Cek Preview & Pinyin)", "md"),
        c(_thin_stage_cell("calibrate", default_repo_dir)),
        c("## 3B — Batch Mode Auto-Run (Opsional — Multi-Series Otomatis)", "md"),
        c(_thin_batch_cell(default_repo_dir)),
        c("## 4 — Extract & OCR Cepat V3 (+ Whisper/FunASR Opsional)", "md"),
        c(_thin_stage_cell("ocr", default_repo_dir)),
        c("## 5 — Translate per Episode (Auto-Glossary → Gemini → Llama)", "md"),
        c(_thin_stage_cell("translate", default_repo_dir)),
        c("## 6 — Render Hardsub Video", "md"),
        c(_thin_stage_cell("render", default_repo_dir)),
        c("## 7 — Retry Episode Gagal / Belum Lengkap (Opsional)", "md"),
        c(_thin_stage_cell("retry", default_repo_dir)),
        c("## 8 — Merge Seluruh Subtitle (.SRT) Lengkap", "md"),
        c(_thin_stage_cell("merge_srt", default_repo_dir)),
        c("## 9 — Merge Seluruh Video Hardsub Jadi 1 File Utuh (Opsional)", "md"),
        c(_thin_stage_cell("merge_vid", default_repo_dir)),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "colab": {"name": os.path.basename(out), "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }

    rendered = json.dumps(nb, ensure_ascii=False, indent=1, sort_keys=False) + "\n"
    if args.check:
        try:
            existing = Path(out).read_bytes().decode("utf-8")
        except OSError:
            existing = None
        if existing != rendered:
            flag = " --profile kaggle" if args.profile == "kaggle" else ""
            print(f"notebook tidak sinkron: jalankan python notebook/build_colab_nb.py{flag}")
            raise SystemExit(1)
        print("sinkron", out, len(cells), "cells", "| profil:", args.profile)
        return

    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(rendered)
    print("tulis", out, len(cells), "cells", "| profil:", args.profile)


if __name__ == "__main__":
    main()
