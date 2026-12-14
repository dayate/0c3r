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

    profiles_src = (
        "PROFILES = " + pprint.pformat(profiles, indent=1, width=100, sort_dicts=False)
    )

    config = code("cell_01_config.py")
    config = config.replace('PROFILE = "colab"  # __PROFILE_NAME__',
                            f'PROFILE = "{args.profile}"')
    config = config.replace("PROFILES = {}  # __PROFILES_JSON__", profiles_src)

    if prof.get("mount_drive"):
        setup_md = "## 1 — Setup Runtime (Mount Drive & Install Dependensi, 1x per sesi)"
        setup_code = (
            "from google.colab import drive\n"
            "drive.mount('/content/drive')\n"
            "print('Google Drive berhasil di-mount!')\n\n"
            + code("cell_00a_install.py")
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
        setup_code = code("cell_00b_install_kaggle.py")

    ocr_pipeline_code = combine_cells(
        [
            "cell_01b_validate.py",
            "cell_01c_debug_log.py",
            "cell_02_preflight.py",
            "cell_03_extract.py",
            "cell_04_ocr.py",
            "cell_05_whisper.py",
        ],
        after_cell={"cell_02_preflight.py": "preflight(min_free_gb=5)"},
    )
    translate_code = combine_cells(
        [
            "cell_01b_validate.py",
            "cell_01c_debug_log.py",
            "cell_06_translate.py",
        ]
    )
    render_code = combine_cells(
        [
            "cell_01b_validate.py",
            "cell_07_render.py",
        ]
    )
    retry_code = combine_cells(
        [
            "cell_01b_validate.py",
            "cell_01c_debug_log.py",
            "cell_07b_retry_failed.py",
        ]
    )
    merge_srt_code = combine_cells(
        [
            "cell_01b_validate.py",
            "cell_08_merge_srt.py",
        ]
    )

    cells = [
        c(code("cell_00_intro.md").replace("(Colab GPU)", "(Kaggle GPU)")
          if args.profile == "kaggle" else code("cell_00_intro.md"), "md"),
        c(setup_md, "md"),
        c(setup_code),
        c("## 2 — Konfigurasi Drama (Edit Baris Atas)", "md"),
        c(config),
        c("## 3 — Kalibrasi Konteks & ROI (Cek Preview & Pinyin)", "md"),
        c(code("cell_02c_calibrate.py")),
        c("## 4 — Extract & OCR Cepat V3 (+ Whisper/FunASR Opsional)", "md"),
        c(ocr_pipeline_code),
        c("## 5 — Translate per Episode (Auto-Glossary → Gemini → Llama)", "md"),
        c(translate_code),
        c("## 6 — Render Hardsub Video", "md"),
        c(render_code),
        c("## 7 — Retry Episode Gagal / Belum Lengkap (Opsional)", "md"),
        c(retry_code),
        c("## 8 — Merge Seluruh Subtitle (.SRT) Lengkap", "md"),
        c(merge_srt_code),
        c("## 9 — Merge Seluruh Video Hardsub Jadi 1 File Utuh (Opsional)", "md"),
        c(code("cell_09_merge_vid.py")),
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
