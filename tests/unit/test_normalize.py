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


def test_presisi_float_grid_04s_dan_idempoten():
    data = [
        seg(2.8, 12.0, "第一句", "Kalimat pertama yang panjang"),
        seg(60.0, 64.79, "第二句", "Kalimat kedua"),
        seg(64.8, 72.5, "第三句", "Kalimat ketiga"),
    ]
    out1, stats1 = normalize_segments(copy.deepcopy(data))
    assert out1[0]["end"] == 9.8
    assert validate_segments(out1) == [], validate_segments(out1)
    _v.assert_valid_segments(out1, where="test_04s")

    out2, stats2 = normalize_segments(copy.deepcopy(out1))
    assert out2 == out1
    assert stats2 == {"trimmed": 0, "dropped": 0, "wrapped": 0, "split": 0}

