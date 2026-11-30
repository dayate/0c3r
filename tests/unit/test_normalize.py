"""Test normalisasi segmen (shared/validate.py).

Jaring pengaman untuk C2: idempoten, tidak ada overlap, dan tidak ada
text_id kosong setelah segmen dipecah.
"""
import copy
import importlib.util
from pathlib import Path

_SHARED = Path(__file__).resolve().parents[2] / "notebook" / "src" / "shared"
_spec = importlib.util.spec_from_file_location("shared_validate", _SHARED / "validate.py")
_v = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_v)

normalize_segments = _v.normalize_segments
validate_segments = _v.validate_segments


def seg(start, end, zh, idt):
    return {"start": start, "end": end, "text_zh": zh, "text_id": idt}


def test_idempoten():
    data = [seg(0.0, 3.0, "你好", "Halo apa kabar kamu hari ini sayang"),
            seg(3.0, 3.1, "再见", "Sampai jumpa")]
    sekali = normalize_segments(copy.deepcopy(data))[0]
    dua_kali = normalize_segments(copy.deepcopy(sekali))[0]
    assert sekali == dua_kali


def test_overlap_tidak_ada():
    data = [seg(0.0, 3.0, "a", "satu"), seg(2.0, 4.0, "b", "dua")]
    out = normalize_segments(copy.deepcopy(data))[0]
    for a, b in zip(out, out[1:]):
        assert a["end"] <= b["start"] + 1e-6


def test_tidak_ada_text_id_kosong_setelah_pecah():
    panjang = " ".join(["kata"] * 60)
    data = [seg(0.0, 8.0, "你好" * 30, panjang)]
    out = normalize_segments(copy.deepcopy(data))[0]
    assert len(out) > 1, "teks panjang seharusnya dipecah"
    assert all(s["text_id"].strip() for s in out)
    assert validate_segments(out) == [], validate_segments(out)
