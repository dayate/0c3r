"""Bandingkan video source vs hasil render: codec, bitrate, ukuran, durasi.
Pakai: python tools/check_render.py <folder_source> <folder_output>"""
import json
import os
import subprocess
import sys


def probe(path):
    """Ambil metadata ffprobe video dan ukuran file."""
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,width,height,bit_rate:format=duration,size,bit_rate",
            "-of", "json", path,
        ]
    )
    info = json.loads(out)
    stream = (info.get("streams") or [{}])[0]
    fmt = info.get("format", {})
    return {
        "codec": stream.get("codec_name"),
        "res": f"{stream.get('width')}x{stream.get('height')}",
        "kbps": int(fmt.get("bit_rate") or 0) // 1000,
        "mb": int(fmt.get("size") or 0) / 1e6,
        "dur": float(fmt.get("duration") or 0),
    }


def _match_source(out_name, src_files):
    """Cocokkan file output (termasuk pola <stem>_id_hardsub.mp4) ke file source."""
    if out_name in src_files:
        return out_name
    out_stem = os.path.splitext(out_name)[0]
    if out_stem.endswith("_id_hardsub"):
        out_stem = out_stem[: -len("_id_hardsub")]
    exact = [f for f in src_files if os.path.splitext(f)[0] == out_stem]
    if exact:
        return exact[0]
    cands = [f for f in src_files if out_name.startswith(os.path.splitext(f)[0])]
    if cands:
        return max(cands, key=lambda f: len(os.path.splitext(f)[0]))
    return None


def main(src_dir, out_dir):
    src_files = sorted(f for f in os.listdir(src_dir) if f.lower().endswith(".mp4"))
    print("| Episode | Codec src→out | Res | kbps src→out | MB src→out | Rasio |")
    print("|---|---|---|---|---|---|")
    for name in sorted(os.listdir(out_dir)):
        if not name.lower().endswith(".mp4"):
            continue
        match = _match_source(name, src_files)
        if not match:
            continue
        sp = os.path.join(src_dir, match)
        op = os.path.join(out_dir, name)
        a, b = probe(sp), probe(op)
        rasio = b["mb"] / a["mb"] if a["mb"] else 0
        print(
            f"| {name} | {a['codec']}→{b['codec']} | {b['res']} | "
            f"{a['kbps']}→{b['kbps']} | {a['mb']:.1f}→{b['mb']:.1f} | {rasio:.2f}x |"
        )
        if abs(a["dur"] - b["dur"]) > 0.5:
            print(f"| | PERINGATAN durasi beda {a['dur']:.1f} vs {b['dur']:.1f} | | | | |")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Pakai: python tools/check_render.py <folder_source> <folder_output>")
    main(sys.argv[1], sys.argv[2])
