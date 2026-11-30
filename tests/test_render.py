"""Smoke test: render 4s video dengan blur always-on + progress + ASS."""
import json, os, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import local_pipeline as lp
_real_llm_translate = lp.tiprouter_translate  # simpan sebelum tes-tes di bawah men-stub-nya
_real_llama_translate = lp.llama_translate
_real_gemini_translate = lp.gemini_translate

lp.setup_logging()
# Terminal lokal (2026-11-30): handler stdout hanya WARNING ke atas, jadi
# detail per-item (log.info) hanya masuk file log; terminal hanya menampilkan
# bar tqdm + ringkasan (yang di-print eksplisit).
import logging as _lg_check
_sh_term = [h for h in lp.log.handlers if type(h) is _lg_check.StreamHandler]
assert len(_sh_term) == 1 and _sh_term[0].level == _lg_check.WARNING, \
    "handler terminal harus WARNING"
_fh_log = [h for h in lp.log.handlers if isinstance(h, _lg_check.FileHandler)]
assert len(_fh_log) == 1 and _fh_log[0].level == _lg_check.NOTSET, \
    "handler file harus NOTSET (ikut level logger INFO)"
print("LOCAL LOGGING TERMINAL OK")
td = tempfile.mkdtemp()
src = os.path.join(td, "in.mp4")
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=24",
                "-t", "4", "-c:v", "libx264", "-pix_fmt", "yuv420p", src], check=True)

segs = [
    {"start": 0.5, "end": 1.5, "text_zh": "你好", "text_id": "Halo", "bbox": [0.2, 0.66, 0.8, 0.72]},
    {"start": 2.0, "end": 3.0, "text_zh": "再见", "text_id": "Sampai jumpa", "bbox": [0.25, 0.67, 0.75, 0.73]},
]
out = os.path.join(td, "out.mp4")
enc, t = lp.render_hardsub(src, "", out, segs, 640, 360)
assert os.path.getsize(out) > 0
print("SMOKE OK", enc, round(t, 2), "s", os.path.getsize(out), "bytes")

# --- render yang dibatalkan meninggalkan mp4 puluhan byte: jangan dianggap selesai ---
_bad = os.path.join(td, "bad.mp4")
with open(_bad, "wb") as _f:
    _f.write(b"\x00" * 48)
assert not lp._hardsub_ok(_bad), "mp4 rusak tidak boleh dianggap selesai"
assert lp._hardsub_ok(out), "mp4 valid harus dianggap selesai"
print("HARDSUB VALID OK")

# filter statis harus tanpa enable= saat ALWAYS_BLUR
band = lp.compute_band(segs, 360)
fc, _ = lp.build_blur(segs, band, 640, 360, "static")
assert "enable=" not in fc, fc
lp.ALWAYS_BLUR = False
fc2, _ = lp.build_blur(segs, band, 640, 360, "static")
assert "enable=" in fc2
print("FILTER OK")

# --- translate: LLM TipRouter (sama dengan Colab), batch step ---
lp.TR_CACHE_PATH = os.path.join(td, "cache.json")
lp._cache.clear()
lp._cache_prov.clear()
calls = []

def fake_llama(lines):
    calls.append(list(lines))
    return [{"你好": "Halo", "再见": "Sampai jumpa"}.get(t, "Terjemahan") for t in lines]

lp.llama_translate = fake_llama
segs2 = [{"text_zh": "你好"}, {"text_zh": "再见"}, {"text_zh": "你好"}]
segs2, failed2 = lp.translate_segments(segs2)
assert failed2 == [], failed2
assert calls == [["你好", "再见"]], calls
assert segs2[0]["text_id"] == "Halo" and segs2[2]["text_id"] == "Halo"
assert lp._cache_prov.get(lp._cache_key("你好")) == "llama", lp._cache_prov
print("TRANSLATE OK")

# --- translate: llama gagal -> Gemini 3.5-flash-lite ambil alih ---
lp._cache.clear()
lp._cache_prov.clear()
calls2 = []

def fake_llama_none(lines):
    calls2.append("llama")
    return None

def fake_gemini(lines, model):
    calls2.append(model)
    return ["Tes" for _ in lines] if model == "gemini-3.5-flash-lite" else None

lp.llama_translate = fake_llama_none
lp.gemini_translate = fake_gemini
segs3 = [{"text_zh": "测试"}]
segs3, failed3 = lp.translate_segments(segs3)
assert failed3 == [], failed3
assert segs3[0]["text_id"] == "Tes", segs3
assert calls2 == ["llama", "gemini-3.5-flash-lite"], calls2
assert lp._cache_prov.get(lp._cache_key("测试")) == "gemini-3.5-flash-lite", lp._cache_prov
print("TRANSLATE FALLBACK OK")

# --- translate: llama + Gemini gagal semua -> step (berbayar) ---
lp._cache.clear()
lp._cache_prov.clear()
calls_s = []
lp.llama_translate = lambda lines: None
lp.gemini_translate = lambda lines, model: (calls_s.append(model), None)[1]
def fake_step_last(lines, model):
    calls_s.append("step")
    return ["Tes" for _ in lines]
lp.tiprouter_translate = fake_step_last
segs_s = [{"text_zh": "测试"}]
segs_s, failed_s = lp.translate_segments(segs_s)
assert failed_s == [], failed_s
assert segs_s[0]["text_id"] == "Tes", segs_s
assert calls_s == list(lp.GEMINI_MODELS) + ["step"], calls_s
assert lp._cache_prov.get(lp._cache_key("测试")) == "step", lp._cache_prov
print("TRANSLATE STEP LAST OK")

# --- translate: gagal di semua rung -> masuk daftar gagal, text_id kosong ---
lp._cache.clear()
lp._cache_prov.clear()
lp.llama_translate = lambda lines: None
lp.gemini_translate = lambda lines, model: None
lp.tiprouter_translate = lambda lines, model: None
segs4 = [{"text_zh": "你好"}]
segs4, failed4 = lp.translate_segments(segs4)
assert len(failed4) == 1 and failed4[0]["text_zh"] == "你好", failed4
assert segs4[0]["text_id"] == "", segs4
assert lp.validate_segments(segs4), "validator harus menolak baris belum diterjemah"
print("TRANSLATE FAIL OK")

# --- translate: baris non-Mandarin diteruskan apa adanya, provider tidak dipanggil ---
lp._cache.clear()
lp._cache_prov.clear()
calls_p = []

def _llama_rec(lines):
    calls_p.append(("llama", list(lines)))
    return None

def _gemini_rec(lines, model):
    calls_p.append((model, list(lines)))
    return None

def _step_rec(lines, model):
    calls_p.append(("step", list(lines)))
    return None

lp.llama_translate = _llama_rec
lp.gemini_translate = _gemini_rec
lp.tiprouter_translate = _step_rec
segs_p = [{"text_zh": "ALSURR 120."}, {"text_zh": "你好"}]
segs_p, failed_p = lp.translate_segments(segs_p)
assert len(failed_p) == 1 and failed_p[0]["text_zh"] == "你好", failed_p
assert segs_p[0]["text_id"] == "ALSURR 120.", segs_p
assert lp._cache_prov.get(lp._cache_key("ALSURR 120.")) == "passthrough"
assert calls_p == [("llama", ["你好"]), ("gemini-3.5-flash-lite", ["你好"]),
                   ("gemini-3.1-flash-lite", ["你好"]), ("gemini-flash-lite-latest", ["你好"]),
                   ("step", ["你好"])], calls_p
print("TRANSLATE PASSTHROUGH OK")

# --- validator SRT ---
good = [{"start": 0.5, "end": 1.5, "text_zh": "你好", "text_id": "Halo"},
        {"start": 2.0, "end": 3.0, "text_zh": "再见", "text_id": "Sampai jumpa"}]
assert lp.validate_segments(good) == [], lp.validate_segments(good)
bad_overlap = [{"start": 0.5, "end": 2.5, "text_zh": "你好", "text_id": "Halo"},
               {"start": 2.0, "end": 3.0, "text_zh": "再见", "text_id": "Sampai jumpa"}]
assert lp.validate_segments(bad_overlap), "validator harus menolak overlap"
bad_mandarin = [{"start": 0.5, "end": 1.5, "text_zh": "你好", "text_id": "你好"}]
assert lp.validate_segments(bad_mandarin), "validator harus menolak Mandarin di SRT ID"
print("VALIDATOR OK")

# Normalisasi: kasus nyata dari Colab 2026-11-27 — overlap dari fusi Whisper,
# durasi 0.35s, dan baris ID 44/46 karakter. Sebelum normalisasi validator
# menolak, sesudahnya harus lolos.
bad = [
    {"start": 2.0, "end": 4.42, "text_zh": "你好吗", "text_id": "Apa kabar kamu hari ini"},
    {"start": 3.64, "end": 5.1, "text_zh": "很好", "text_id": "Aku baik-baik saja, terima kasih"},
    {"start": 4.84, "end": 5.19, "text_zh": "谢谢", "text_id": "Terima kasih banyak ya"},
    {"start": 6.0, "end": 6.35, "text_zh": "再见", "text_id": "Sampai jumpa lagi nanti ya"},
    {"start": 10.0, "end": 12.0, "text_zh": "我想去看看那个地方", "text_id": "Aku ingin pergi melihat tempat itu besok pagi"},
]
assert lp.validate_segments(bad), "kasus nyata harus ditolak sebelum normalisasi"
fixed, nstats = lp.normalize_segments(bad)
assert lp.validate_segments(fixed) == [], lp.validate_segments(fixed)
assert all(len(l) <= 42 for s in fixed for l in (s["text_id"] or "").split("\n"))
assert nstats["trimmed"] >= 2 and nstats["wrapped"] >= 1, nstats
print("NORMALIZE OK", nstats)

# --- kartu nama/peran bukan dialog ---
card = {"start": 119.0, "end": 121.0, "text_zh": "丰宸集团总裁",
        "bbox": [0.05, 0.50, 0.12, 0.65]}
assert lp.is_name_card(card["text_zh"], card["bbox"]), "kartu jabatan vertikal harus dikenali"
assert lp.is_name_card("韩沐宸", [0.05, 0.50, 0.10, 0.62]), "nama vertikal pendek harus dikenali"
assert not lp.is_name_card("你好吗", [0.2, 0.66, 0.8, 0.72]), "dialog horizontal jangan ikut terbuang"
assert not lp.is_name_card("我是他的助理", [0.2, 0.66, 0.8, 0.72]), "dialog berisi kata jabatan tapi horizontal jangan dibuang"
kept, n_cards = lp.drop_name_cards([card, good[0]])
assert n_cards == 1 and len(kept) == 1, (n_cards, kept)
print("NAME CARD OK")

# --- kartu kredit bukan dialog (2026-11-28) ---
assert lp._is_credit_line("字幕by索兰娅")
assert lp._is_credit_line("字幕 by 索兰娅")
assert not lp._is_credit_line("你好吗")
_cred = [{"start": 156.0, "end": 158.0, "text_zh": "字幕by索兰娅", "text_id": "Subtitel oleh Solanya"},
         {"start": 1.0, "end": 2.0, "text_zh": "你好", "text_id": "Halo"}]
_fixed_c, _ns_c = lp.normalize_segments(_cred)
assert len(_fixed_c) == 1 and _fixed_c[0]["text_zh"] == "你好" and _ns_c["dropped"] == 1, (_fixed_c, _ns_c)
print("CREDIT FILTER OK")

# --- blur dynamic: jendela ber-padding, radius/power baru, segmen tanpa bbox pakai band ---
# (radius config 20, tapi dibatasi setengah tinggi crop: 32px -> 15)
assert lp.BLUR_RADIUS == 20
lp.ALWAYS_BLUR = True
fc_dyn, _ = lp.build_blur(segs, band, 640, 360, "dynamic")
# gblur (bukan boxblur lagi): h=32 -> sigma 7.5
assert "gblur=sigma=7.5" in fc_dyn and "boxblur" not in fc_dyn, fc_dyn
assert "between(t,0.100,1.900)" in fc_dyn, fc_dyn  # 0.5-0.4 s/d 1.5+0.4 s
no_bbox = [{"start": 0.5, "end": 1.5, "text_zh": "你好", "text_id": "Halo"}]
fc_nb, _ = lp.build_blur(no_bbox, band, 640, 360, "dynamic")
assert fc_nb is not None and "between(t,0.100,1.900)" in fc_nb, fc_nb
print("BLUR DYNAMIC OK")

# --- guard: dynamic dipaksa static kalau baris banyak (2026-11-28) ---
_many = [{"start": 0, "end": 1, "text_zh": "x"} for _ in range(lp.DYNAMIC_MAX_BOX + 1)]
assert lp._blur_mode_for(_many, "dynamic") == "static"
assert lp._blur_mode_for(_many[:-1], "dynamic") == "dynamic"
assert lp._blur_mode_for(_many, "static") == "static"
assert lp._blur_mode_for(_many, "none") == "none"
print("BLUR GUARD OK")

# --- blur none (V0, default sejak 2026-11-28): tanpa blur, subtitle dibakar apa adanya ---
assert lp.build_blur(segs, band, 640, 360, "none") == (None, None)
out_none = os.path.join(td, "out_none.mp4")
enc_n, t_n = lp.render_hardsub(src, "", out_none, segs, 640, 360, blur_mode="none")
assert os.path.getsize(out_none) > 0
print("BLUR NONE OK", enc_n, round(t_n, 2), "s", os.path.getsize(out_none), "bytes")

# --- sub margin V0 (2026-11-28): mode=none -> bawah video, bukan tengah band ---
_band1 = (0.169, 0.63, 0.831, 0.718)
_mv_static = lp.subtitle_margin_v("static", _band1, 1080, 1920, 45)
assert 595 <= _mv_static <= 605, _mv_static  # tengah band (~602 di ep 1)
assert lp.subtitle_margin_v("dynamic", _band1, 1080, 1920, 45) == _mv_static
assert lp.subtitle_margin_v("none", _band1, 1080, 1920, 45) == 115
assert lp.subtitle_margin_v("none", None, 1080, 1920, 45) == 115
out_mv = os.path.join(td, "out_mv.mp4")
lp.render_hardsub(src, "", out_mv, segs, 640, 360, blur_mode="none")
_ass_mv = open(os.path.join(lp.WORK_DIR, "out_mv.ass"), encoding="utf-8").read()
assert ",30,30,21,1" in _ass_mv, _ass_mv
print("SUB MARGIN NONE OK")

# --- output 720p (2026-11-28): flag eksplisit True; default baru False = ukuran asli ---
big = os.path.join(td, "big.mp4")
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=1920x1080:rate=24",
                "-t", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p", big], check=True)
assert lp.OUTPUT_720P is False, lp.OUTPUT_720P  # default baru (2026-11-29)
assert lp.output_size(1920, 1080) is None
assert lp.output_size(1080, 1920) is None
lp.OUTPUT_720P = True
assert lp.output_size(1920, 1080) == (1280, 720), lp.output_size(1920, 1080)
assert lp.output_size(1080, 1920) == (720, 1280), lp.output_size(1080, 1920)
assert lp.output_size(640, 360) is None
out_big = os.path.join(td, "out_big.mp4")
enc_b, t_b = lp.render_hardsub(big, "", out_big, segs, 1920, 1080)
assert lp.probe(out_big)[1:] == (1280, 720), lp.probe(out_big)
lp.OUTPUT_720P = False
out_big2 = os.path.join(td, "out_big2.mp4")
lp.render_hardsub(big, "", out_big2, segs, 1920, 1080)
assert lp.probe(out_big2)[1:] == (1920, 1080), lp.probe(out_big2)
lp.OUTPUT_720P = True
# Jalur blur (filter_complex) + scale juga harus 720p.
out_big3 = os.path.join(td, "out_big3.mp4")
lp.render_hardsub(big, "", out_big3, segs, 1920, 1080, blur_mode="static")
assert lp.probe(out_big3)[1:] == (1280, 720), lp.probe(out_big3)
print("OUTPUT 720P OK", enc_b, round(t_b, 2), "s", os.path.getsize(out_big), "bytes")

# --- NVENC preset p5 (2026-11-28), bukan p6 ---
_lp_src = open(lp.__file__, encoding="utf-8").read()
assert '"-preset", "p5"' in _lp_src and '"p6"' not in _lp_src, "preset NVENC harus p5"
assert '"hevc_nvenc", "-preset", "p5", "-cq", "28"' in _lp_src, "NVENC harus HEVC CQ 28"
print("NVENC PRESET OK")

# --- translate: override nama diterapkan sebelum request LLM ---
import urllib.request as _urlreq2
_seen2 = {}
class _FakeResp2:
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def read(self):
        return json.dumps({"choices": [{"message": {"content": "1. Halo Han Muchen"}}]}).encode("utf-8")
def _fake_urlopen2(req, timeout=None):
    _seen2["data"] = req.data.decode("utf-8")
    return _FakeResp2()
_real2 = _urlreq2.urlopen
_rk2 = os.environ.get("TIPROUTER_API_KEY")
_old_ovr = (lp.GLOSSARY_NAMES, lp.NAME_OVERRIDES)
lp.GLOSSARY_NAMES, lp.NAME_OVERRIDES, _ = lp.load_glossary(os.path.join(os.path.dirname(lp.__file__), "glossary", "han-muchen-drama.yaml"))
os.environ["TIPROUTER_API_KEY"] = "test-key"
try:
    _urlreq2.urlopen = _fake_urlopen2
    _out2 = _real_llm_translate(["韩沐宸你好"], lp.STEP_MODEL)
finally:
    _urlreq2.urlopen = _real2
    if _rk2 is None:
        del os.environ["TIPROUTER_API_KEY"]
    else:
        os.environ["TIPROUTER_API_KEY"] = _rk2
assert _out2 == ["Halo Han Muchen"], _out2
assert "Han Muchen" in _seen2["data"] and "韩沐宸" not in _seen2["data"], _seen2["data"]
# payload = sama dengan Colab: model per panggilan, temperature 0, daftar bernomor
_seen_payload = json.loads(_seen2["data"])
assert _seen_payload["model"] == lp.STEP_MODEL, _seen_payload
assert _seen_payload["temperature"] == 0, _seen_payload
assert _seen_payload["messages"][0]["content"] == lp._build_translate_system(), _seen_payload
assert "1. 韩沐宸你好" not in _seen_payload["messages"][1]["content"], _seen_payload
assert "1. Han Muchen你好" in _seen_payload["messages"][1]["content"], _seen_payload
assert lp.apply_name_overrides("温薏和闺蜜") == "Wen Yi和sahabat"
assert lp.apply_name_overrides("瘟疫") == "Wen Yi"
lp.GLOSSARY_NAMES, lp.NAME_OVERRIDES = _old_ovr
print("TRANSLATE NAME OVERRIDE OK")

# --- translate: 429 -> provider down sisa sesi (circuit breaker) ---
# Kembalikan provider asli (tes sebelumnya men-stub semuanya).
lp.llama_translate, lp.gemini_translate, lp.tiprouter_translate = (
    _real_llama_translate, _real_gemini_translate, _real_llm_translate)
import urllib.error as _urlerr_lp
_calls429 = {"n": 0}
def _fake_urlopen429(req, timeout=None):
    _calls429["n"] += 1
    raise _urlerr_lp.HTTPError(req.full_url, 429, "Too Many Requests", {}, None)
_rk_cf = os.environ.get("CF_API_TOKEN")
os.environ["CF_API_TOKEN"] = "test-cf-key"
# CF_API_URL dibangun dari env CF_ACCOUNT_ID saat modul diimpor; set langsung.
_cf_url_lp = lp.CF_API_URL
lp.CF_API_URL = ("https://api.cloudflare.com/client/v4/accounts/"
                 "test-cf-account/ai/v1/chat/completions")
try:
    _urlreq2.urlopen = _fake_urlopen429
    assert lp.llama_translate(["你好"]) is None
    assert lp.llama_translate(["你好"]) is None
finally:
    _urlreq2.urlopen = _real2
    if _rk_cf is None:
        del os.environ["CF_API_TOKEN"]
    else:
        os.environ["CF_API_TOKEN"] = _rk_cf
    lp._DOWN_UNTIL.clear()
    lp._COUNT_429.clear()
assert _calls429["n"] == 1, _calls429
print("TRANSLATE 429 BREAKER OK")

# --- translate: 503 -> retry sekali -> berhasil (jeda diset 0 di tes) ---
_calls503 = {"n": 0}
def _fake_urlopen503(req, timeout=None):
    _calls503["n"] += 1
    if _calls503["n"] == 1:
        raise _urlerr_lp.HTTPError(req.full_url, 503, "Service Unavailable", {}, None)
    return _FakeResp2()
_old_delay = lp.TRANSLATE_RETRY_DELAY
lp.TRANSLATE_RETRY_DELAY = 0
_rk_cf2 = os.environ.get("CF_API_TOKEN")
os.environ["CF_API_TOKEN"] = "test-cf-key"
try:
    _urlreq2.urlopen = _fake_urlopen503
    _out503 = lp.llama_translate(["你好"])
finally:
    _urlreq2.urlopen = _real2
    lp.TRANSLATE_RETRY_DELAY = _old_delay
    if _rk_cf2 is None:
        del os.environ["CF_API_TOKEN"]
    else:
        os.environ["CF_API_TOKEN"] = _rk_cf2
    lp.CF_API_URL = _cf_url_lp
assert _out503 == ["Halo Han Muchen"], _out503
assert _calls503["n"] == 2, _calls503
print("TRANSLATE RETRY 503 OK")

# --- translate: spasi aneh (U+202F) dinormalisasi ---
assert lp._clean_id("Halo\u202fDunia") == "Halo Dunia"
assert lp._clean_id("a\u00a0b") == "a b"
print("TRANSLATE SPACE NORMALIZE OK")

# --- translate: kutip dibersihkan ---
lp._cache.clear()
lp._cache_prov.clear()
lp.llama_translate = lambda lines: None
lp.gemini_translate = lambda lines, model: None
lp.tiprouter_translate = lambda lines, model: ['"Sudah dipikirkan dengan baik"']
segs5 = [{"text_zh": "我想好了"}]
segs5, failed5 = lp.translate_segments(segs5)
assert failed5 == [], failed5
assert segs5[0]["text_id"] == "Sudah dipikirkan dengan baik", segs5
print("TRANSLATE CLEAN OK")

# --- frame identik dilewati: sig sama untuk ROI yang sama ---
import numpy as _np2
_a = _np2.zeros((64, 96, 3), dtype=_np2.uint8)
assert lp._frame_sig(_a) == lp._frame_sig(_a.copy())
assert lp._frame_sig(_a) != lp._frame_sig(_a + 1)
print("LOCAL FRAME SIG OK")

# --- metode cepat 2026-11-27: FPS 1.0, Whisper small + beam 1, paralel ---
assert lp.FPS == 1.0, lp.FPS
assert lp.WHISPER_MODEL == "small", lp.WHISPER_MODEL
assert lp.WHISPER_BEAM == 1, lp.WHISPER_BEAM
assert lp._whisper_fingerprint()["model"] == "small"
assert lp._whisper_fingerprint()["beam_size"] == 1
print("LOCAL PERF CONFIG OK")

# --- fusi lokal: timing diperbaiki, whisper-only ditambah, konflik ditandai ---
_ocr = [{"start": 0.0, "end": 2.0, "text_zh": "你好", "bbox": [0.2, 0.66, 0.8, 0.72]}]
_wh = [{"start": 0.2, "end": 1.8, "text": "你好",
        "words": [{"start": 0.2, "end": 1.0, "word": "你"}, {"start": 1.0, "end": 1.8, "word": "好"}]},
       {"start": 3.0, "end": 3.8, "text": "再见", "words": []}]
_fused, _fstats = lp.fuse_segments(_ocr, _wh)
assert _fused[0]["start"] == 0.2 and _fused[0]["end"] == 1.8, _fused
assert _fstats["whisper_only"] == 1 and len(_fused) == 2, (_fstats, _fused)
assert _fused[1]["source"] == "asr", _fused
print("LOCAL FUSE OK")

# --- fusi: konflik -> timing OCR dipertahankan, tidak digeser word-time ---
_ocr_c = [{"start": 0.0, "end": 2.0, "text_zh": "你好", "bbox": [0.2, 0.66, 0.8, 0.72]}]
_wh_c = [{"start": 0.5, "end": 1.5, "text": "今天天气很好",
          "words": [{"start": 0.5, "end": 1.0, "word": "今天"},
                    {"start": 1.0, "end": 1.5, "word": "天气很好"}]}]
_fused_c, _fstats_c = lp.fuse_segments(_ocr_c, _wh_c)
assert _fused_c[0]["start"] == 0.0 and _fused_c[0]["end"] == 2.0, _fused_c
assert _fused_c[0]["conflict"] is True, _fused_c
assert _fstats_c["conflict"] == 1 and _fstats_c["timing_fixed"] == 0, _fstats_c
print("LOCAL FUSE CONFLICT OK")

# --- re-scan target: segmen Whisper-only di-OCR ulang (stub engine) ---
_orig_engine = lp.get_engine
_orig_crop = lp.load_crop
_orig_batch = lp.ocr_batch
_old_up = lp.UPSCALE
lp.get_engine = lambda: object()
lp.load_crop = lambda p: (None, 640, 360, 600, 300, True)
_calls = {"n": 0}
def _fake_batch(engine, frames):
    _calls["n"] += 1
    return [("我要睡了", [0.4, 0.66, 0.6, 0.72])] if _calls["n"] == 2 else [("", None)]
lp.ocr_batch = _fake_batch
_fused2 = [
    {"start": 0.0, "end": 0.5, "text_zh": "你好", "bbox": [0.2, 0.66, 0.8, 0.72],
     "source": "ocr", "conflict": False, "timing_unverified": False},
    {"start": 1.0, "end": 1.6, "text_zh": "睡了", "bbox": None,
     "source": "asr", "conflict": False, "timing_unverified": False},
    {"start": 2.0, "end": 2.6, "text_zh": "干杯", "bbox": None,
     "source": "asr", "conflict": False, "timing_unverified": False},
]
_out, _rstats, _dropped = lp.rescan_misses(src, _fused2)
lp.get_engine, lp.load_crop, lp.ocr_batch = _orig_engine, _orig_crop, _orig_batch
assert _rstats == {"rescanned": 2, "recovered": 1, "still_missing": 1, "dropped": 1}, _rstats
_rec = [s for s in _out if s["start"] == 1.0][0]
assert _rec["text_zh"] == "我要睡了" and _rec["source"] == "ocr-rescan", _rec
assert _rec["bbox"] == [0.4, 0.66, 0.6, 0.72], _rec
assert not [s for s in _out if s.get("text_zh") == "干杯"], _out
assert [d for d in _dropped if d["text_zh"] == "干杯"
        and d["reason"] == "asr_rescan_failed"], _dropped
assert lp.UPSCALE == _old_up, lp.UPSCALE  # upscale dikembalikan setelah re-scan
print("LOCAL RESCAN OK")

# --- whisper: fingerprint baru (VAD + temperature fallback + drop ASR) ---
_fp = lp._whisper_fingerprint()
assert _fp["vad_mode"] == "per-chunk", _fp
assert _fp["temperature"] == [0.0, 0.2, 0.4], _fp
assert _fp["no_speech_max"] == lp.NO_SPEECH_MAX == 0.5, _fp
assert _fp["drop_repeat_asr"] == lp.DROP_REPEAT_ASR == 3, _fp
assert _fp["drop_failed_asr"] == 1, _fp
assert _fp["model"] == "small" and _fp["beam_size"] == 1, _fp
print("LOCAL WHISPER FINGERPRINT OK")

# --- filter ulang: teks ASR sama 3x+ berturut-turut -> simpan pertama saja ---
_rep = [{"start": float(i), "end": float(i) + 0.9, "text": t} for i, t in enumerate(
    ["我只想要把你弄得很快", "我只想要把你弄得很快", "我只想要把你弄得很快",
     "我只想要把你弄得很快", "换一句", "换一句", "别的"])]
_kept, _n_rep = lp.drop_repeat_asr(_rep)
assert _n_rep == 3, (_n_rep, _kept)
assert [s["text"] for s in _kept] == ["我只想要把你弄得很快", "换一句", "换一句", "别的"], _kept
print("LOCAL DROP REPEAT ASR OK")

# --- filter no_speech: segmen ASR dengan no_speech_prob > 0.5 dibuang ---
# _transcribe_chunk kini memanggil get_speech_timestamps dulu (per-chunk
# VAD, 2026-11-29); WAV tes berupa nada konstan yang VAD asli anggap
# sunyi -> stub VAD mengembalikan 1 interval selebar audio supaya stub
# model tetap terpanggil. Stub dipulihkan setelah tes per-chunk di bawah.
import faster_whisper.vad as _fw_vad
_orig_gst = _fw_vad.get_speech_timestamps
_fw_vad.get_speech_timestamps = lambda audio, vad_options=None, sampling_rate=16000: [
    {"start": 0, "end": len(audio)}]
import wave as _wave, struct as _struct
_nswav = os.path.join(td, "nospeech.wav")
with _wave.open(_nswav, "wb") as _wf:
    _wf.setnchannels(1); _wf.setsampwidth(2); _wf.setframerate(16000)
    _wf.writeframes(_struct.pack("<16000h", *([1000] * 16000)))
class _NsModel:
    def transcribe(self, audio, **kw):
        assert kw.get("vad_filter") is False, kw
        assert kw.get("temperature") == [0.0, 0.2, 0.4], kw
        class _S:
            def __init__(self, s, e, txt, nsp):
                self.start, self.end, self.text = s, e, txt
                self.words = []
                self.avg_logprob = -0.1
                self.no_speech_prob = nsp
        return [_S(0.0, 1.0, "你好", 0.9), _S(1.0, 2.0, "再见", 0.4)], {}
lp._cpu_model = None  # pastikan stub dipakai, bukan model CPU fallback
_ns = lp._transcribe_chunk(_NsModel(), _nswav, 0.0, 1.0)
assert len(_ns) == 1 and _ns[0]["text"] == "再见", _ns
assert _ns[0]["no_speech_prob"] == 0.4, _ns
print("LOCAL NO SPEECH FILTER OK")

# --- per-chunk VAD: tiap interval VAD di-transcribe terpisah (vad_filter
# False), timestamp di-offset ke waktu video; model tidak pernah mendengar
# audio gabungan (monster 24 dtk run 4 tidak bisa terbentuk). ---
_fw_vad.get_speech_timestamps = lambda audio, vad_options=None, sampling_rate=16000: [
    {"start": 0, "end": 8000}, {"start": 8000, "end": 16000}]
class _ChunkModel:
    def __init__(self):
        self.calls = []
    def transcribe(self, audio, **kw):
        assert kw.get("vad_filter") is False, kw
        self.calls.append(len(audio))
        class _S:
            def __init__(self, s, e, txt):
                self.start, self.end, self.text = s, e, txt
                self.words = []
                self.avg_logprob = -0.1
                self.no_speech_prob = 0.0
        return [_S(0.0, len(audio) / 16000.0, "halo")], {}
_cm = _ChunkModel()
lp._cpu_model = None
_pc = lp._transcribe_chunk(_cm, _nswav, 0.0, 1.0)
assert _cm.calls == [8000, 8000], _cm.calls
assert len(_pc) == 2, _pc
assert _pc[0]["start"] == 0.0 and _pc[0]["end"] == 0.5, _pc
assert _pc[1]["start"] == 0.5 and _pc[1]["end"] == 1.0, _pc
_fw_vad.get_speech_timestamps = _orig_gst  # pulihkan VAD asli
print("LOCAL PER-CHUNK VAD OK")

# --- paralel: OCR + Whisper jalan berbarengan, bukan antre ---
import time as _time
_calls = []
def _fake_ocr(vid, dur):
    _time.sleep(0.4)
    _calls.append("ocr")
    return [{"start": 0.0, "end": 1.0, "text_zh": "你好"}], {"extract": 0.1, "ocr": 0.4}
def _fake_wh(vid, dur):
    _time.sleep(0.4)
    _calls.append("whisper")
    return [], 0.4
lp.extract_segments, lp.whisper_episode = _fake_ocr, _fake_wh
_t0 = _time.time()
_o, _t, _w, _tw = lp.parallel_ocr_whisper("x.mp4", 10.0)
_wall = _time.time() - _t0
assert sorted(_calls) == ["ocr", "whisper"], _calls
assert _wall < 0.7, f"paralel harus < 0.7s, dapat {_wall:.2f}s"
assert _o[0]["text_zh"] == "你好" and _w == [], (_o, _w)
print("LOCAL PARALLEL OK", round(_wall, 2), "s")

# --- OCR API: kode memakai API rapidocr-onnxruntime 1.2.3 (text_detector /
# text_recognizer). Versi 1.4.x menghapus method itu — install tanpa pin
# pernah merusak run lokal 2026-11-27. Tes ini menangkap itu lebih awal.
import importlib.util as _ilu
if _ilu.find_spec("rapidocr_onnxruntime") is not None:
    from rapidocr_onnxruntime import RapidOCR as _ROCR
    _eng = _ROCR()
    for _m in ("text_detector", "text_recognizer", "sorted_boxes", "get_crop_img_list"):
        assert hasattr(_eng, _m), f"RapidOCR tanpa {_m} — cek pin rapidocr-onnxruntime==1.2.3"
    import numpy as _np
    _img = _np.full((120, 400, 3), 255, dtype=_np.uint8)
    _res = lp.ocr_batch(_eng, [(_img, 400, 120)])
    assert isinstance(_res, list) and len(_res) == 1, _res
    print("LOCAL OCR API OK")
else:
    print("LOCAL OCR API SKIP (rapidocr tidak terpasang)")

# --- fingerprint JSON round-trip (bug 2026-11-27): roi tuple vs list.
# fingerprint() lama mengembalikan ROI sebagai tuple; setelah ditulis ke
# JSON lalu dibaca lagi jadi list, perbandingan selalu gagal dan OCR
# selalu diulang walau config tidak berubah.
_fp = lp.fingerprint()
import json as _json2
assert _json2.loads(_json2.dumps(_fp)) == _fp, _fp
assert isinstance(_fp["roi"], list), _fp
print("LOCAL FINGERPRINT ROUNDTRIP OK")

# --- profil per device (2026-11-27): satu kode, setting per device ---
import importlib.util as _ilu2
if _ilu2.find_spec("yaml") is not None:
    _profs = lp.load_profiles()
    assert set(_profs) == {"colab", "kaggle", "pc", "vm", "instabox"}, set(_profs)
    assert "termux" not in _profs, "termux sengaja tidak ada (tidak direkomendasikan)"
    for _name, _p in _profs.items():
        for _k in ("platform", "episodes_dir", "base_out_dir", "fps", "roi",
                   "min_conf", "upscale", "whisper_model", "whisper_beam", "blur_mode",
                   "ocr_engine"):
            assert _k in _p, (_name, _k)
    assert _profs["colab"]["ocr_engine"] == "rapidocr3-gpu"
    assert _profs["kaggle"]["ocr_engine"] == "rapidocr3-gpu"
    assert _profs["pc"]["ocr_engine"] == "rapidocr1-cpu"
    assert _profs["vm"]["ocr_engine"] == "rapidocr1-cpu"
    assert _profs["instabox"]["ocr_engine"] == "rapidocr1-cpu"
    assert _profs["colab"]["mount_drive"] is True
    assert _profs["kaggle"]["mount_drive"] is False
    assert _profs["kaggle"]["episodes_dir"].startswith("/kaggle/input/")
    assert _profs["colab"]["fps"] == 1.0 and _profs["colab"]["whisper_model"] == "large-v3-turbo"
    assert _profs["colab"]["whisper_beam"] == 5
    assert _profs["pc"]["fps"] == 1.0 and _profs["pc"]["whisper_model"] == "small"
    assert _profs["pc"]["whisper_beam"] == 1
    lp.apply_profile("colab")
    assert lp.PROFILE == "colab" and lp.FPS == 1.0
    assert lp.WHISPER_MODEL == "large-v3-turbo" and lp.WHISPER_BEAM == 5
    assert lp.OCR_ENGINE == "rapidocr3-gpu"
    assert lp.fingerprint()["profile"] == "colab"
    assert lp.fingerprint()["ocr"] == "rapidocr3-gpu"
    assert lp._whisper_fingerprint()["profile"] == "colab"
    lp.apply_profile("pc")
    assert lp.PROFILE == "pc" and lp.FPS == 1.0 and lp.WHISPER_MODEL == "small"
    assert lp.OCR_ENGINE == "rapidocr1-cpu"
    assert lp.CRF == 26, lp.CRF
    assert lp.fingerprint()["profile"] == "pc"
    assert lp.fingerprint()["ocr"] == "rapidocr1-cpu"
    try:
        lp.apply_profile("termux")
        raise AssertionError("profil termux harus ditolak")
    except ValueError:
        pass
    print("LOCAL PROFILES OK")
else:
    print("LOCAL PROFILES SKIP (pyyaml tidak terpasang)")

# --- GUI Gradio lokal (2026-11-29): build_app() membentuk Blocks tanpa launch ---
import importlib.util as _ilu3
_spec = _ilu3.spec_from_file_location(
    "gradio_app", os.path.join(os.path.dirname(lp.__file__), "gradio_app.py"))
_gapp = _ilu3.module_from_spec(_spec)
_spec.loader.exec_module(_gapp)
_demo_lp = _gapp.build_app()
assert type(_demo_lp).__name__ == "Blocks", type(_demo_lp)
assert callable(_gapp._run_job) and callable(_gapp._start_run)
print("GRADIO APP OK")

# --- skip extract lokal (2026-11-30, metode A): OCR json + fusi Whisper
# sudah ada dengan fingerprint cocok -> process_episode tidak decode
# (extract=0.0, ocr=0.0, whisper=0.0) dan tidak render ulang kalau hardsub
# sudah ada. Mekanisme force/re-run tetap jalan: hapus file hasil, lalu
# process_episode harus kembali bekerja penuh (tidak diuji di sini, cukup
# ditegaskan oleh tidak adanya cache lama di pengujian di bawah). ---
import shutil as _sh_lp
_lp_td = tempfile.mkdtemp()
_lp_per_ep = os.path.join(_lp_td, "per_episode")
_lp_hard = os.path.join(_lp_td, "hardsub")
_lp_merged = os.path.join(_lp_td, "merged")
for _d in (_lp_per_ep, _lp_hard, _lp_merged):
    os.makedirs(_d, exist_ok=True)
_lp_old = {k: getattr(lp, k) for k in ("PER_EP_DIR", "HARDSUB_DIR", "MERGED_DIR")}
lp.PER_EP_DIR, lp.HARDSUB_DIR, lp.MERGED_DIR = _lp_per_ep, _lp_hard, _lp_merged
try:
    _stem = "skip_test"
    _skip_vid = os.path.join(_lp_td, _stem + ".mp4")
    _sh_lp.copyfile(src, _skip_vid)
    _segs_skip = [{"start": 0.5, "end": 1.5, "text_zh": "你好", "text_id": "Halo",
                   "bbox": [0.2, 0.66, 0.8, 0.72]}]
    with open(os.path.join(_lp_per_ep, _stem + "_ocr.json"), "w", encoding="utf-8") as _f:
        json.dump({"episode": _stem, "video_file": _stem + ".mp4", "duration": 4.0,
                   "width": 640, "height": 360, "fingerprint": lp.fingerprint(),
                   "whisper_applied": True, "whisper_fingerprint": lp._whisper_fingerprint(),
                   "segments": _segs_skip}, _f, ensure_ascii=False)
    lp.write_srt(_segs_skip, os.path.join(_lp_per_ep, _stem + "_zh.srt"), "text_zh")
    lp.write_srt(_segs_skip, os.path.join(_lp_per_ep, _stem + "_id.srt"), "text_id")
    _hard_mp4 = os.path.join(_lp_hard, _stem + "_id_hardsub.mp4")
    _sh_lp.copyfile(out, _hard_mp4)  # hardsub sudah ada dan valid -> render ikut skip
    # Terminal lokal (2026-11-30): process_episode hanya mem-print SATU
    # baris ringkasan; detail per-item tidak boleh muncul di stdout.
    import contextlib as _ctx_lp, io as _io_lp
    _buf_lp = _io_lp.StringIO()
    with _ctx_lp.redirect_stdout(_buf_lp):
        _r = lp.process_episode(_skip_vid, render=True)
    assert "== skip_test selesai" in _buf_lp.getvalue(), _buf_lp.getvalue()
    assert "[ocr] chunk" not in _buf_lp.getvalue(), _buf_lp.getvalue()
    assert "[extract]" not in _buf_lp.getvalue(), _buf_lp.getvalue()
    assert _r["segments"] == 1, _r
    assert _r["extract"] == 0.0 and _r["ocr"] == 0.0 and _r["whisper"] == 0.0, _r
    assert _r["translate"] == 0.0 and _r["render"] == 0.0, _r
    print("LOCAL EXTRACT SKIP OK", _r["extract"], _r["ocr"], _r["whisper"])
finally:
    for _k, _v in _lp_old.items():
        setattr(lp, _k, _v)
