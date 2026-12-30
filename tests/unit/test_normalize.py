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


def test_text_zh_tiga_klausa_ocr_fit_dua_baris():
    zh_3_lines = (
        "你以为离开这里就能改变一切吗？\n"
        "其实海的那边才是我们真正的故乡，\n"
        "我一直都在等你回头看我。"
    )
    data = [seg(10.0, 14.5, zh_3_lines, "Kau pikir pergi bisa mengubah segalanya?")]
    out1, _ = normalize_segments(copy.deepcopy(data))
    assert len(out1) == 1
    assert len(out1[0]["text_zh"].split("\n")) <= 2
    assert all(len(l) <= 42 for l in out1[0]["text_zh"].split("\n"))
    assert "…" not in out1[0]["text_zh"]
    assert validate_segments(out1) == [], validate_segments(out1)

    out2, stats2 = normalize_segments(copy.deepcopy(out1))
    assert out2 == out1
    assert stats2 == {"trimmed": 0, "dropped": 0, "wrapped": 0, "split": 0}


def test_text_zh_sangat_panjang_dikompak_dua_baris():
    zh_long = (
        "你以为离开这座城市就能忘记过去所有的痛苦吗？\n"
        "其实无论走得多远，心里惦记的永远都是海那边的家，\n"
        "我等了你整整十年，终于等到你重新回到这里来见我了。"
    )
    data = [seg(1.0, 5.5, zh_long, "Aku menunggumu pulang sepuluh tahun.")]
    out1, _ = normalize_segments(copy.deepcopy(data))
    assert len(out1) == 1
    zh_lines = out1[0]["text_zh"].split("\n")
    assert len(zh_lines) == 2
    assert all(len(l) <= 42 for l in zh_lines)
    assert out1[0]["text_id"] == "Aku menunggumu pulang sepuluh tahun."
    assert validate_segments(out1) == [], validate_segments(out1)

    out2, stats2 = normalize_segments(copy.deepcopy(out1))
    assert out2 == out1
    assert stats2 == {"trimmed": 0, "dropped": 0, "wrapped": 0, "split": 0}


def test_split_segment_distribusi_text_zh():
    zh_3_lines = (
        "第一段很长的话一定要被正确分配到前面\n"
        "第二段同样也很长需要保持完整不要丢失\n"
        "第三段结尾的话也要被分配到后面的字幕"
    )
    id_long = (
        "Baris pertama sangat panjang sekali untuk dipecah\n"
        "Baris kedua juga cukup panjang untuk diuji sekarang\n"
        "Baris ketiga lanjutan dialog penting di adegan ini\n"
        "Baris keempat penutup yang harus tampil dengan rapi"
    )
    data = [seg(0.0, 6.5, zh_3_lines, id_long)]
    out1, _ = normalize_segments(copy.deepcopy(data))
    assert len(out1) >= 2
    assert all(len(s["text_zh"].split("\n")) <= 2 for s in out1 if s["text_zh"])
    assert validate_segments(out1) == [], validate_segments(out1)
    assert any(s["text_zh"] for s in out1)

    out2, stats2 = normalize_segments(copy.deepcopy(out1))
    assert out2 == out1
    assert stats2 == {"trimmed": 0, "dropped": 0, "wrapped": 0, "split": 0}

