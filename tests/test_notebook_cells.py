"""Smoke test notebook cells (config -> OCR defs -> translate -> render) di folder temp."""
import json, os, subprocess, sys, tempfile
import yaml
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8")

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "notebook", "src")
td = tempfile.mkdtemp()
eps = os.path.join(td, "episodes")
out = os.path.join(td, "out")
os.makedirs(eps)

cfg = open(os.path.join(SRC, "nb_new_config.py"), encoding="utf-8").read()
cfg = cfg.replace('EPISODES_DIR = "/content/drive/MyDrive/duanju/episodes"',
                  f'EPISODES_DIR = r"{eps}"')
cfg = cfg.replace('BASE_OUT_DIR = "/content/drive/MyDrive/duanju/suba_hardsub"',
                  f'BASE_OUT_DIR = r"{out}"')
# Profil: jalankan cell config dengan profil pc (nilai yang dipakai tes
# Whisper small / FPS 0.5), dengan dir episode/output diarahkan ke temp.
_raw = yaml.safe_load(open(os.path.join(BASE, "profiles.yaml"), encoding="utf-8"))
_defs = _raw.get("defaults") or {}
_profiles = {}
for _n, _p in (_raw.get("profiles") or {}).items():
    _m = dict(_defs)
    _m.update(_p or {})
    _profiles[_n] = _m
_profiles["pc"]["episodes_dir"] = eps
_profiles["pc"]["base_out_dir"] = out
_profiles["pc"]["local_dir"] = os.path.join(td, "local")
cfg = cfg.replace('PROFILE = "colab"  # __PROFILE_NAME__', 'PROFILE = "pc"')
cfg = cfg.replace("PROFILES = {}  # __PROFILES_JSON__",
                  "PROFILES = " + repr(_profiles))

g = {"__name__": "__main__"}
exec(compile(cfg, "config", "exec"), g)

# Validator SRT harus tersedia sebelum cell translate / render dijalankan
exec(compile(open(os.path.join(SRC, "nb_new_validate.py"), encoding="utf-8").read(), "validate", "exec"), g)
assert callable(g["validate_segments"]) and callable(g["assert_valid_segments"])

stem = "ç¬¬000001é›†"
vid = os.path.join(eps, stem + ".mp4")
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                "testsrc=size=640x360:rate=24", "-t", "3", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", vid], check=True)

# Extract cell: copy episode ke disk lokal + frame PNG (MAX_EPISODES=0 ->
# loop kosong, fungsi tetap terdefinisi). Harus dieksekusi SEBELUM cell OCR
# karena ocr_segments memakai frame_dir_for dari cell ini.
g["MAX_EPISODES"] = 0
exec(compile(open(os.path.join(SRC, "nb_new_extract.py"), encoding="utf-8").read(), "extract", "exec"), g)
assert callable(g["extract_episode"]) and callable(g["copy_episode_to_local"])
assert callable(g["extract_frames"]) and callable(g["frame_dir_for"])
_loc = g["copy_episode_to_local"](vid)
assert _loc == os.path.join(g["LOCAL_DIR"], "episodes", stem + ".mp4"), _loc
assert os.path.getsize(_loc) == os.path.getsize(vid)
assert g["copy_episode_to_local"](vid) == _loc  # sudah ada -> skip copy
_dur, _vw, _vh = g["probe"](vid)
assert _dur > 0 and (_vw, _vh) == (640, 360), (_dur, _vw, _vh)
_local_vid, _tot = g["extract_frames"](vid, _dur)
assert _local_vid == _loc and _tot["frames"] == 3, _tot  # fps 1.0 x 3 dtk
_manifest = os.path.join(g["frame_dir_for"](stem, 0), "manifest.json")
assert json.load(open(_manifest, encoding="utf-8"))["frames"] == 3
_local_vid2, _tot2 = g["extract_frames"](vid, _dur)  # resume: manifest sudah ada
assert _tot2["frames"] == 3 and _tot2["extract"] == 0.0, _tot2
# Progress dynamic (2026-11-30): detail per chunk HANYA ke file log (dlog),
# bukan print ke stdout — panggil extract_frames di bawah resume sambil
# menangkap stdout: tidak boleh ada baris "[extract] chunk" di output.
import contextlib as _ctx_cap, io as _io_cap
_buf_cap = _io_cap.StringIO()
with _ctx_cap.redirect_stdout(_buf_cap):
    _local_vid3, _tot3 = g["extract_frames"](vid, _dur)
assert _tot3["frames"] == 3 and _tot3["extract"] == 0.0, _tot3
assert "[extract] chunk" not in _buf_cap.getvalue(), _buf_cap.getvalue()
print("CELL EXTRACT DLOG OK")
assert g["frame_dir_for"](stem, 0).startswith(g["LOCAL_DIR"])
_lv, _d, _w, _h = g["extract_episode"](vid)
assert _lv == _loc and _d == _dur and (_w, _h) == (640, 360)
print("CELL EXTRACT OK", _tot)

# Skip extract metode A (2026-11-30): OCR json + fusi Whisper sudah ada
# dengan fingerprint cocok -> extract_episode dilewati (tidak buat frame).
# Fingerprint duplikat cell extract harus sama persis dengan aslinya:
# versi OCR dicek di sini, versi Whisper dicek juga setelah cell Whisper
# dieksekusi di bawah (CELL WHISPER FINGERPRINT OK).
_per_ep = g["PER_EP_DIR"]
os.makedirs(_per_ep, exist_ok=True)
_ocr_fp = {"profile": g["PROFILE"], "ocr": g["OCR_ENGINE"], "fps": g["FPS"],
           "roi": list(g["ROI"]), "min_conf": g["MIN_CONF"], "upscale": g["UPSCALE"],
           "max_width": g["MAX_WIDTH"], "gate": g["TEXT_GATE"],
           "gate_min": g["TEXT_GATE_MIN_BRIGHT"]}
_skip_json = os.path.join(_per_ep, stem + "_ocr.json")
_extract_whisper_fp_fn = g["_whisper_fingerprint"]  # tangkap SEBELUM cell Whisper menimpa nama yang sama
_fp_ext = g["_whisper_fingerprint"]()
assert _fp_ext == {"profile": g["PROFILE"], "model": g["WHISPER_MODEL"], "lang": g["WHISPER_LANG"],
                   "vad_mode": "per-chunk", "condition_on_previous_text": False,
                   "temperature": [0.0, 0.2, 0.4], "beam_size": g["WHISPER_BEAM"],
                   "word_timestamps": True, "no_speech_max": 0.5, "drop_repeat_asr": 3,
                   "drop_failed_asr": 1, "chunk_seconds": g["CHUNK_SECONDS"],
                   "rescan_step": g["RESCAN_STEP"], "rescan_pad": g["RESCAN_PAD"],
                   "rescan_upscale": g["RESCAN_UPSCALE"], "rescan_min_dur": g["RESCAN_MIN_DUR"],
                   "credit_filter": 1}, _fp_ext
assert g["_extract_skip"](stem) is False, "belum ada ocr json -> tidak boleh skip"
# (a) hanya OCR cocok, tanpa whisper_applied -> tidak skip
with open(_skip_json, "w", encoding="utf-8") as _f:
    json.dump({"fingerprint": _ocr_fp, "segments": []}, _f)
assert g["_extract_skip"](stem) is False, "tanpa fusi Whisper -> tidak boleh skip"
# (b) OCR cocok + whisper_applied + whisper fp cocok -> skip
with open(_skip_json, "w", encoding="utf-8") as _f:
    json.dump({"fingerprint": _ocr_fp, "whisper_applied": True,
               "whisper_fingerprint": g["_whisper_fingerprint"](), "segments": []}, _f)
assert g["_extract_skip"](stem) is True, "ocr+whisper cocok -> harus skip"
# (c) OCR fingerprint tidak cocok -> tidak skip
with open(_skip_json, "w", encoding="utf-8") as _f:
    _bad = dict(_ocr_fp); _bad["fps"] = 0.5
    json.dump({"fingerprint": _bad, "whisper_applied": True,
               "whisper_fingerprint": g["_whisper_fingerprint"](), "segments": []}, _f)
assert g["_extract_skip"](stem) is False, "fingerprint OCR beda -> tidak boleh skip"
# (d) json rusak -> tidak skip
open(_skip_json, "w", encoding="utf-8").write("{bukan json")
assert g["_extract_skip"](stem) is False, "json rusak -> tidak boleh skip"
# extract_episode skip: frame dihapus dulu, harus tetap kembali tanpa buat frame
with open(_skip_json, "w", encoding="utf-8") as _f:
    json.dump({"fingerprint": _ocr_fp, "whisper_applied": True,
               "whisper_fingerprint": g["_whisper_fingerprint"](), "segments": []}, _f)
import shutil as _sh_skip
_fdir = g["frame_dir_for"](stem, 0)
_sh_skip.rmtree(os.path.dirname(_fdir), ignore_errors=True)
assert not os.path.exists(_fdir), "frame harus sudah dihapus untuk tes skip"
_lv2, _d2, _w2, _h2 = g["extract_episode"](vid)
assert (_lv2, _d2, _w2, _h2) == (vid, _dur, 640, 360), (_lv2, _d2, _w2, _h2)
assert not os.path.exists(_fdir), "skip extract tidak boleh membuat frame"
os.remove(_skip_json)  # bersihkan: tes OCR/translate di bawah tidak boleh mengira episode selesai
print("CELL EXTRACT SKIP OK")

# OCR cell: MAX_EPISODES=0 -> loop kosong, fungsi tetap terdefinisi
g["MAX_EPISODES"] = 0
exec(compile(open(os.path.join(SRC, "nb_new_ocr.py"), encoding="utf-8").read(), "ocr", "exec"), g)
assert callable(g["write_srt"]) and callable(g["probe"]), "fungsi OCR tidak terdefinisi"

# Fixture frame disimpan sebagai base64 (.jpg.b64, teks UTF-8) karena
# snapshot push GitHub hanya menerima file UTF-8 — JPG biner ditolak.
import base64 as _b64
def _fixture_jpg(name):
    _p = os.path.join(BASE, "tests", "fixtures", name + ".jpg.b64")
    _out = os.path.join(td, name + ".jpg")
    with open(_p, encoding="utf-8") as _f:
        _data = _b64.b64decode(_f.read())
    with open(_out, "wb") as _f:
        _f.write(_data)
    return _out

# OCR 3.x di frame asli (fixture frame43 episode 1, detik 43): harus baca 韩沐宸.
# Harness pakai profil pc (ROI 0.05/0.55, MIN_CONF 0.55, UPSCALE 3 — disamakan ke colab 2026-11-29) -> use_cuda
# False, jadi engine 3.x jalan di CPU (lambat di VM, tapi formatnya sama).
import importlib.util as _ilu3
if _ilu3.find_spec("rapidocr") is not None:
    _fx = _fixture_jpg("frame43")
    _arr, _w, _h, _cw, _ch, _gate = g["load_crop"](_fx)
    assert _gate, "frame 43 harus lolos text gate"
    _eng3 = g["get_engine"]()
    _outs = g["ocr_batch"](_eng3, [(_arr, _cw, _ch)])
    assert len(_outs) == 1, _outs
    _txt3, _box3 = _outs[0]
    assert "韩沐宸" in _txt3, _txt3
    assert _box3 and all(0.0 <= v <= 1.0 for v in _box3), _box3
    # Kartu nama (frame 46, detik 46): engine mentah mendeteksi nama +
    # jabatan, tapi ocr_batch harus membuang keduanya (filter per deteksi).
    # Pakai setting colab (ROI 0.55) seperti probe aslinya.
    _old = (g["ROI"], g["MIN_CONF"], g["UPSCALE"])
    g["ROI"], g["MIN_CONF"], g["UPSCALE"] = (0.05, 0.55, 0.95, 0.93), 0.55, 3
    _fx46 = _fixture_jpg("frame46_namecard")
    _arr46, _w46, _h46, _cw46, _ch46, _gate46 = g["load_crop"](_fx46)
    _raw46 = _eng3(_arr46)
    assert any("温薏" in str(t) for t in (_raw46.txts or ())), _raw46.txts
    _outs46 = g["ocr_batch"](_eng3, [(_arr46, _cw46, _ch46)])
    g["ROI"], g["MIN_CONF"], g["UPSCALE"] = _old
    assert _outs46 == [("", None)], _outs46
    print("CELL OCR V3 NAME CARD OK")
    # Frame kosong -> ("", None), bukan error (txts/scores None di 3.x).
    _np = g["np"]
    _blank = g["ocr_batch"](_eng3, [(_np.zeros((200, 300, 3), dtype=_np.uint8), 300, 200)])
    assert _blank == [("", None)], _blank
    print("CELL OCR V3 OK", _txt3, _box3)
    # Bungkam RapidOCR (2026-11-30, log bersih): logger "RapidOCR" harus
    # level ERROR (INFO + WARNING "text detection result is empty" hilang,
    # error asli tetap tampil).
    import logging as _lg
    assert _lg.getLogger("RapidOCR").level == _lg.ERROR, _lg.getLogger("RapidOCR").level
    assert not _lg.getLogger("RapidOCR").isEnabledFor(_lg.WARNING), "logger RapidOCR masih menerima WARNING"
    print("CELL OCR SILENCE OK")
else:
    print("CELL OCR V3 SKIP (rapidocr 3.x tidak terpasang)")

# Whisper cell: butuh fungsi util dari cell OCR (natural_key, write_srt, probe),
# jadi dieksekusi setelah OCR — sama seperti urutan di notebook.
g["MAX_EPISODES"] = 0
exec(compile(open(os.path.join(SRC, "nb_new_whisper.py"), encoding="utf-8").read(), "whisper", "exec"), g)
assert callable(g["fuse_segments"]), "fungsi fusi Whisper tidak terdefinisi"
_ocr = [{"start": 0.0, "end": 2.0, "text_zh": "你好", "bbox": [0.2, 0.66, 0.8, 0.72]}]
_wh = [{"start": 0.2, "end": 1.8, "text": "你好",
        "words": [{"start": 0.2, "end": 1.0, "word": "你"}, {"start": 1.0, "end": 1.8, "word": "好"}]},
       {"start": 3.0, "end": 3.8, "text": "再见", "words": []}]
_fused, _stats = g["fuse_segments"](_ocr, _wh)
assert _fused[0]["start"] == 0.2 and _fused[0]["end"] == 1.8, _fused
assert _stats["whisper_only"] == 1 and len(_fused) == 2, (_stats, _fused)
print("CELL WHISPER FUSE OK")

# Fusi: konflik -> timing OCR dipertahankan, tidak digeser word-time.
_ocr_c = [{"start": 0.0, "end": 2.0, "text_zh": "你好", "bbox": [0.2, 0.66, 0.8, 0.72]}]
_wh_c = [{"start": 0.5, "end": 1.5, "text": "今天天气很好",
          "words": [{"start": 0.5, "end": 1.0, "word": "今天"},
                    {"start": 1.0, "end": 1.5, "word": "天气很好"}]}]
_fused_c, _stats_c = g["fuse_segments"](_ocr_c, _wh_c)
assert _fused_c[0]["start"] == 0.0 and _fused_c[0]["end"] == 2.0, _fused_c
assert _fused_c[0]["conflict"] is True, _fused_c
assert _stats_c["conflict"] == 1 and _stats_c["timing_fixed"] == 0, _stats_c
print("CELL WHISPER FUSE CONFLICT OK")

# Re-scan target: segmen Whisper-only di-OCR ulang dengan sampling rapat.
# Stub engine OCR (tanpa RapidOCR): frame ke-2 menemukan teks, sisanya kosong.
assert callable(g["rescan_misses"]), "fungsi re-scan tidak terdefinisi"
_orig_engine = g.get("get_engine")
_orig_crop = g.get("load_crop")
_orig_batch = g.get("ocr_batch")
_orig_merge = g.get("_merge_boxes")
_old_up = g["UPSCALE"]
g["get_engine"] = lambda: object()
g["load_crop"] = lambda p: (None, 640, 360, 600, 300, True)
_calls = {"n": 0}
def _fake_batch(engine, frames):
    _calls["n"] += 1
    return [("我要睡了", [0.4, 0.66, 0.6, 0.72])] if _calls["n"] == 2 else [("", None)]
g["ocr_batch"] = _fake_batch
g["_merge_boxes"] = lambda boxes: boxes[0]
_fused2 = [
    {"start": 0.0, "end": 0.5, "text_zh": "你好", "bbox": [0.2, 0.66, 0.8, 0.72],
     "source": "ocr", "conflict": False, "timing_unverified": False},
    {"start": 1.0, "end": 1.6, "text_zh": "睡了", "bbox": None,
     "source": "asr", "conflict": False, "timing_unverified": False},
    {"start": 2.0, "end": 2.6, "text_zh": "干杯", "bbox": None,
     "source": "asr", "conflict": False, "timing_unverified": False},
    {"start": 2.8, "end": 2.9, "text_zh": "啊", "bbox": None,
     "source": "asr", "conflict": False, "timing_unverified": False},
]
_out, _rstats, _dropped = g["rescan_misses"](vid, _fused2)
g["get_engine"], g["load_crop"], g["ocr_batch"], g["_merge_boxes"] = (
    _orig_engine, _orig_crop, _orig_batch, _orig_merge)
assert _rstats == {"rescanned": 2, "recovered": 1, "still_missing": 2, "dropped": 2}, _rstats
_rec = [s for s in _out if s["start"] == 1.0][0]
assert _rec["text_zh"] == "我要睡了" and _rec["source"] == "ocr-rescan", _rec
assert _rec["bbox"] == [0.4, 0.66, 0.6, 0.72], _rec
assert not [s for s in _out if s.get("text_zh") in ("干杯", "啊")], _out
assert {d["text_zh"] for d in _dropped} == {"干杯", "啊"}, _dropped
assert all(d["reason"] == "asr_rescan_failed" for d in _dropped), _dropped
assert g["UPSCALE"] == _old_up, g["UPSCALE"]  # upscale dikembalikan setelah re-scan
print("CELL WHISPER RESCAN OK")

# Fingerprint baru (VAD per-chunk + temperature fallback + drop ASR).
_fp = g["_whisper_fingerprint"]()
assert _fp["vad_mode"] == "per-chunk", _fp
assert _fp["temperature"] == [0.0, 0.2, 0.4], _fp
assert _fp["no_speech_max"] == g["NO_SPEECH_MAX"] == 0.5, _fp
assert _fp["drop_repeat_asr"] == g["DROP_REPEAT_ASR"] == 3, _fp
assert _fp["drop_failed_asr"] == 1, _fp
assert _fp["model"] == "small" and _fp["beam_size"] == 1, _fp
print("CELL WHISPER FINGERPRINT OK")

# Fingerprint duplikat cell extract (2026-11-30, skip extract) harus sama
# persis dengan fingerprint cell Whisper — kalau salah satu berubah, tes
# ini gagal dan skip extract ikut salah.
assert _extract_whisper_fp_fn() == _fp, (_extract_whisper_fp_fn(), _fp)
print("CELL EXTRACT WHISPER FP OK")

# Filter ulang: teks ASR sama 3x+ berturut-turut -> simpan pertama saja.
_rep = [{"start": float(i), "end": float(i) + 0.9, "text": t} for i, t in enumerate(
    ["我只想要把你弄得很快", "我只想要把你弄得很快", "我只想要把你弄得很快",
     "我只想要把你弄得很快", "换一句", "换一句", "别的"])]
_kept, _n_rep = g["drop_repeat_asr"](_rep)
assert _n_rep == 3, (_n_rep, _kept)
assert [s["text"] for s in _kept] == ["我只想要把你弄得很快", "换一句", "换一句", "别的"], _kept
print("CELL DROP REPEAT ASR OK")

# _load_wav_array: WAV 16k mono -> float32, tanpa lewat PyAV decode_audio
# (faster-whisper 1.2.1 + PyAV 19 crash di av.open metadata_errors)
import wave as _wave, struct as _struct
_wav = os.path.join(td, "t.wav")
with _wave.open(_wav, "wb") as _wf:
    _wf.setnchannels(1); _wf.setsampwidth(2); _wf.setframerate(16000)
    _wf.writeframes(_struct.pack("<16000h", *([1000] * 16000)))
_arr = g["_load_wav_array"](_wav)
assert _arr.dtype.name == "float32" and _arr.shape == (16000,), _arr.shape
assert abs(float(_arr[0]) - 1000 / 32768.0) < 1e-6
print("CELL WHISPER WAV OK")

# Whisper fallback: model GPU gagal libcublas -> ganti CPU, chunk tetap jadi.
# _transcribe_chunk kini memanggil get_speech_timestamps dulu (per-chunk
# VAD, 2026-11-29); WAV tes berupa nada konstan yang VAD asli anggap
# sunyi -> stub VAD mengembalikan 1 interval selebar audio supaya stub
# model tetap terpanggil. Stub dipulihkan setelah tes per-chunk di bawah.
import faster_whisper.vad as _fw_vad
_orig_gst = _fw_vad.get_speech_timestamps
_fw_vad.get_speech_timestamps = lambda audio, vad_options=None, sampling_rate=16000: [
    {"start": 0, "end": len(audio)}]
import wave as _wave2, struct as _struct2
_fwav = os.path.join(td, "fallback.wav")
with _wave2.open(_fwav, "wb") as _wf:
    _wf.setnchannels(1); _wf.setsampwidth(2); _wf.setframerate(16000)
    _wf.writeframes(_struct2.pack("<16000h", *([1000] * 16000)))
class _GpuModel:
    def transcribe(self, audio, **kw):
        raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
class _CpuModel:
    def transcribe(self, audio, **kw):
        class _W:
            def __init__(self): self.start, self.end, self.word = 0.0, 1.0, "你"
        class _S:
            def __init__(self):
                self.start, self.end, self.text = 0.0, 1.0, "你好"
                self.words = [_W()]
                self.avg_logprob = -0.1
        return [_S()], {}
g["_get_model"] = lambda force_cpu=False: _CpuModel()
_got = g["_transcribe_chunk"](_GpuModel(), _fwav, 0.0, 1.0)
assert len(_got) == 1 and _got[0]["text"] == "你好", _got
assert g["_cpu_model"] is not None
print("CELL WHISPER CUBLAS FALLBACK OK")

# Filter no_speech: segmen ASR dengan no_speech_prob > 0.5 dibuang,
# yang <= 0.5 lolos dan menyimpan nilainya.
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
g["_cpu_model"] = None  # tes fallback di atas mengisi ini; reset supaya stub dipakai
_ns = g["_transcribe_chunk"](_NsModel(), _fwav, 0.0, 1.0)
assert len(_ns) == 1 and _ns[0]["text"] == "再见", _ns
assert _ns[0]["no_speech_prob"] == 0.4, _ns
print("CELL NO SPEECH FILTER OK")

# Per-chunk VAD: tiap interval VAD di-transcribe terpisah (vad_filter
# False), timestamp di-offset ke waktu video; model tidak pernah mendengar
# audio gabungan (monster 24 dtk run 4 tidak bisa terbentuk).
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
g["_cpu_model"] = None
_pc = g["_transcribe_chunk"](_cm, _fwav, 0.0, 1.0)
assert _cm.calls == [8000, 8000], _cm.calls
assert len(_pc) == 2, _pc
assert _pc[0]["start"] == 0.0 and _pc[0]["end"] == 0.5, _pc
assert _pc[1]["start"] == 0.5 and _pc[1]["end"] == 1.0, _pc
_fw_vad.get_speech_timestamps = _orig_gst  # pulihkan VAD asli
print("CELL PER-CHUNK VAD OK")

# Validator cadangan: cell Translate jalan tanpa cell 3b tetap punya validator
g2 = dict(g)
g2.pop("validate_segments", None)
g2.pop("assert_valid_segments", None)
exec(compile(open(os.path.join(SRC, "nb_new_translate.py"), encoding="utf-8").read(), "translate2", "exec"), g2)
assert callable(g2["assert_valid_segments"])
assert g2["validate_segments"]([{"start": 0.5, "end": 1.5, "text_zh": "你好", "text_id": "你好"}]), \
    "validator cadangan harus menolak Mandarin di SRT ID"
_bad = [
    {"start": 2.0, "end": 4.42, "text_zh": "你好吗", "text_id": "Apa kabar kamu hari ini"},
    {"start": 3.64, "end": 5.1, "text_zh": "很好", "text_id": "Aku baik-baik saja, terima kasih"},
    {"start": 10.0, "end": 12.0, "text_zh": "我想去看看那个地方", "text_id": "Aku ingin pergi melihat tempat itu besok pagi"},
]
assert g2["validate_segments"](_bad), "kasus nyata harus ditolak sebelum normalisasi"
_fixed, _ns = g2["normalize_segments"](_bad)
assert g2["validate_segments"](_fixed) == [], g2["validate_segments"](_fixed)
assert all(len(l) <= 42 for s in _fixed for l in (s["text_id"] or "").split("\n"))
print("CELL TRANSLATE NORMALIZE OK", _ns)

# Kartu kredit bukan dialog (2026-11-28 ep 1: '字幕by索兰娅' ikut jadi subtitle).
assert g2["_is_credit_line"]("字幕by索兰娅")
assert g2["_is_credit_line"]("字幕 by 索兰娅")
assert not g2["_is_credit_line"]("你好吗")
_cred = [{"start": 156.0, "end": 158.0, "text_zh": "字幕by索兰娅", "text_id": "Subtitel oleh Solanya"},
         {"start": 1.0, "end": 2.0, "text_zh": "你好", "text_id": "Halo"}]
_fixed_c, _ns_c = g2["normalize_segments"](_cred)
assert len(_fixed_c) == 1 and _fixed_c[0]["text_zh"] == "你好" and _ns_c["dropped"] == 1, (_fixed_c, _ns_c)
print("CELL CREDIT FILTER OK")

g["MAX_EPISODES"] = 200
ep_json = os.path.join(out, "per_episode", stem + "_ocr.json")
segs = [
    {"start": 0.5, "end": 1.5, "text_zh": "ä½ å¥½", "bbox": [0.2, 0.66, 0.8, 0.72]},
    {"start": 2.0, "end": 2.8, "text_zh": "å†è§", "bbox": [0.25, 0.67, 0.75, 0.73]},
]
with open(ep_json, "w", encoding="utf-8") as f:
    json.dump({"episode": stem, "video_file": os.path.basename(vid), "duration": 3.0,
               "width": 640, "height": 360, "segments": segs}, f, ensure_ascii=False)

g["_cache"] = {"ä½ å¥½": "Halo", "å†è§": "Sampai jumpa"}
exec(compile(open(os.path.join(SRC, "nb_new_translate.py"), encoding="utf-8").read(), "tr", "exec"), g)

data = json.load(open(ep_json, encoding="utf-8"))
assert [s.get("text_id") for s in data["segments"]] == ["Halo", "Sampai jumpa"], data["segments"]
assert os.path.exists(os.path.join(out, "per_episode", stem + "_id.srt"))
print("CELL TRANSLATE OK")

# Baris non-Mandarin (sampah OCR latin) harus diteruskan apa adanya,
# bukan memblokir seluruh episode — kasus nyata "ALSURR 120." ep 2.
stem2 = "第000002集"
vid2 = os.path.join(eps, stem2 + ".mp4")
open(vid2, "wb").write(open(vid, "rb").read())
ep_json2 = os.path.join(out, "per_episode", stem2 + "_ocr.json")
segs2 = [
    {"start": 61.92, "end": 62.44, "text_zh": "ALSURR 120.", "bbox": [0.2, 0.66, 0.8, 0.72]},
    {"start": 2.0, "end": 2.8, "text_zh": "你好", "bbox": [0.25, 0.67, 0.75, 0.73]},
]
with open(ep_json2, "w", encoding="utf-8") as f:
    json.dump({"episode": stem2, "video_file": os.path.basename(vid2), "duration": 3.0,
               "width": 640, "height": 360, "segments": segs2}, f, ensure_ascii=False)
g5 = dict(g)
g5["_cache"] = {"你好": "Halo"}
g5["_cache_prov"] = {}
exec(compile(open(os.path.join(SRC, "nb_new_translate.py"), encoding="utf-8").read(), "translate5", "exec"), g5)
data2 = json.load(open(ep_json2, encoding="utf-8"))
# Segmen ditulis terurut waktu: 你好 (2.0s) dulu, baru "ALSURR 120." (61.92s).
assert [s.get("text_id") for s in data2["segments"]] == ["Halo", "ALSURR 120."], data2["segments"]
assert g5["_cache_prov"].get("ALSURR 120.") == "passthrough"
assert os.path.exists(os.path.join(out, "per_episode", stem2 + "_id.srt"))
print("CELL TRANSLATE PASSTHROUGH OK")
# Tes berikutnya (guard, renormalize) mengeksekusi cell Translate lagi di
# namespace g — daftarkan hasil episode 2 di cache g supaya tidak kena
# provider asli (yang di VM kena 429) saat pengujian ulang.
g["_cache"].update({"你好": "Halo", "ALSURR 120.": "ALSURR 120."})
g["_cache_prov"].update({"ALSURR 120.": "passthrough"})

# Guard tidak boleh bolong: kalau cell 3b LAMA yang jalan (validator ada
# tapi normalize belum ada), cell Translate tetap harus mendefinisikan
# normalize_segments, bukan NameError / diam-diam skip.
g3 = dict(g)
g3.pop("normalize_segments", None)
g3["assert_valid_segments"] = lambda segs, where="": True  # validator lama
exec(compile(open(os.path.join(SRC, "nb_new_translate.py"), encoding="utf-8").read(), "translate3", "exec"), g3)
assert callable(g3["normalize_segments"]), "guard harus mendefinisikan normalize walau validator lama ada"
print("CELL TRANSLATE GUARD OK")

# Jalankan lagi cell Translate di g yang sama: episode sudah diterjemah
# dan SRT ID sudah ada — harus dinormalisasi ulang, bukan skip buta.
exec(compile(open(os.path.join(SRC, "nb_new_translate.py"), encoding="utf-8").read(), "translate4", "exec"), g)
assert g["validate_segments"](json.load(open(ep_json, encoding="utf-8"))["segments"]) == []
print("CELL TRANSLATE RENORMALIZE OK")

# Rantai baru (2026-11-29): llama -> Gemini (3.5, 3.1, latest) -> step.
# Stub ketiga provider di namespace g, panggil translate_segments langsung.
_real_llama = g["llama_translate"]
_real_gemini = g["gemini_translate"]
_real_ciprouter = g["ciprouter_translate"]
_calls_chain = {"llama": [], "gemini": [], "step": []}
def _fake_llama_ok(lines):
    _calls_chain["llama"].append(list(lines))
    return ["Halo" if x == "你好" else "Sampai jumpa" for x in lines]
def _fake_gemini_ok(lines, model):
    _calls_chain["gemini"].append((model, list(lines)))
    return ["Halo" if x == "你好" else "Sampai jumpa" for x in lines]
def _fake_step_ok(lines, model):
    _calls_chain["step"].append(list(lines))
    return ["Halo" if x == "你好" else "Sampai jumpa" for x in lines]
def _fake_none_lines(lines):
    _calls_chain["llama"].append(list(lines))
    return None
def _fake_none_gemini(lines, model):
    _calls_chain["gemini"].append((model, list(lines)))
    return None
# llama berhasil -> satu request untuk semua baris, Gemini/step tidak dipanggil.
g["_cache"] = {}
g["_cache_prov"] = {}
_calls_chain = {"llama": [], "gemini": [], "step": []}
g["llama_translate"] = _fake_llama_ok
g["gemini_translate"] = _fake_gemini_ok
g["ciprouter_translate"] = _fake_step_ok
_segs_c = [{"start": 0.5, "end": 1.5, "text_zh": "你好"},
           {"start": 2.0, "end": 2.8, "text_zh": "再见"}]
_buf_tr = _io_cap.StringIO()
with _ctx_cap.redirect_stdout(_buf_tr):
    _segs_c, _failed_c = g["translate_segments"](_segs_c)
assert _failed_c == [], _failed_c
assert "[tr]" not in _buf_tr.getvalue(), _buf_tr.getvalue()
print("CELL TRANSLATE DLOG OK")
assert [_s["text_id"] for _s in _segs_c] == ["Halo", "Sampai jumpa"], _segs_c
assert g["_cache_prov"].get("你好") == "llama", g["_cache_prov"]
assert _calls_chain["llama"] == [["你好", "再见"]], _calls_chain
assert _calls_chain["gemini"] == [] and _calls_chain["step"] == [], _calls_chain
# llama gagal -> Gemini 3.5-flash-lite ambil alih (model pertama dari trio).
g["_cache"] = {}
g["_cache_prov"] = {}
_calls_chain = {"llama": [], "gemini": [], "step": []}
g["llama_translate"] = _fake_none_lines
g["gemini_translate"] = _fake_gemini_ok
g["ciprouter_translate"] = _fake_step_ok
_segs_c2, _failed_c2 = g["translate_segments"]([{"start": 0.5, "end": 1.5, "text_zh": "你好"}])
assert _failed_c2 == [] and _segs_c2[0]["text_id"] == "Halo"
assert g["_cache_prov"].get("你好") == "gemini-3.5-flash-lite", g["_cache_prov"]
assert _calls_chain["llama"] == [["你好"]] and _calls_chain["step"] == [], _calls_chain
assert _calls_chain["gemini"] == [("gemini-3.5-flash-lite", ["你好"])], _calls_chain
# llama + Gemini gagal semua -> step (berbayar) benteng terakhir.
g["_cache"] = {}
g["_cache_prov"] = {}
_calls_chain = {"llama": [], "gemini": [], "step": []}
g["llama_translate"] = _fake_none_lines
g["gemini_translate"] = _fake_none_gemini
g["ciprouter_translate"] = _fake_step_ok
_segs_c3, _failed_c3 = g["translate_segments"]([{"start": 0.5, "end": 1.5, "text_zh": "你好"}])
assert _failed_c3 == [] and _segs_c3[0]["text_id"] == "Halo"
assert g["_cache_prov"].get("你好") == "step", g["_cache_prov"]
assert [m for m, _ in _calls_chain["gemini"]] == list(g["GEMINI_MODELS"]), _calls_chain
assert _calls_chain["step"] == [["你好"]], _calls_chain
# Semua gagal -> baris masuk daftar gagal, text_id kosong.
g["_cache"] = {}
g["_cache_prov"] = {}
g["llama_translate"] = lambda lines: None
g["gemini_translate"] = lambda lines, model: None
g["ciprouter_translate"] = lambda lines, model: None
_segs_c4, _failed_c4 = g["translate_segments"]([{"start": 0.5, "end": 1.5, "text_zh": "你好"}])
assert len(_failed_c4) == 1 and _failed_c4[0]["text_zh"] == "你好", _failed_c4
assert _segs_c4[0]["text_id"] == "", _segs_c4
# Jumlah baris tidak cocok dari llama -> dianggap gagal, Gemini dipanggil.
g["_cache"] = {}
g["_cache_prov"] = {}
_calls_chain = {"llama": [], "gemini": [], "step": []}
def _fake_llama_mismatch(lines):
    _calls_chain["llama"].append(list(lines))
    return ["Halo"]  # 1 baris untuk 2 baris masuk -> tidak cocok
g["llama_translate"] = _fake_llama_mismatch
g["gemini_translate"] = _fake_gemini_ok
g["ciprouter_translate"] = _fake_step_ok
_segs_c5, _failed_c5 = g["translate_segments"]([{"start": 0.5, "end": 1.5, "text_zh": "你好"},
                                                {"start": 2.0, "end": 2.8, "text_zh": "再见"}])
assert _failed_c5 == [], _failed_c5
assert [_s["text_id"] for _s in _segs_c5] == ["Halo", "Sampai jumpa"], _segs_c5
assert g["_cache_prov"].get("你好") == "gemini-3.5-flash-lite", g["_cache_prov"]
assert _calls_chain["gemini"] == [("gemini-3.5-flash-lite", ["你好", "再见"])], _calls_chain
# Kembalikan provider asli supaya tes berikut memakai fungsi nyata.
g["llama_translate"], g["gemini_translate"], g["ciprouter_translate"] = (
    _real_llama, _real_gemini, _real_ciprouter)
print("CELL TRANSLATE CHAIN OK")

# Cap 300: episode 305 baris dipotong jadi 2 request (300 + 5), hasil disambung urut.
g["_cache"] = {}
g["_cache_prov"] = {}
_calls_chain = {"llama": [], "gemini": [], "step": []}
def _fake_llama_all(lines):
    _calls_chain["llama"].append(list(lines))
    return ["OK"] * len(lines)
g["llama_translate"] = _fake_llama_all
g["gemini_translate"] = _fake_gemini_ok
g["ciprouter_translate"] = _fake_step_ok
_segs_big = [{"start": float(i), "end": float(i) + 0.5, "text_zh": f"你好{i}"} for i in range(305)]
_segs_big, _failed_big = g["translate_segments"](_segs_big)
assert _failed_big == [], _failed_big
assert [len(c) for c in _calls_chain["llama"]] == [300, 5], _calls_chain
assert len(_segs_big) == 305 and all(s["text_id"] == "OK" for s in _segs_big)
g["llama_translate"], g["gemini_translate"], g["ciprouter_translate"] = (
    _real_llama, _real_gemini, _real_ciprouter)
print("CELL TRANSLATE CHUNK 300 OK")

# Override nama: teks ZH yang dikirim ke CipRouter sudah diganti
# (韩沐宸 -> Han Muchen) sebelum request — cek payload-nya langsung
# dengan stub urlopen + key env palsu.
import urllib.request as _urlreq
_seen_req = {}
class _FakeResp:
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def read(self):
        return json.dumps({"choices": [{"message": {"content": "1. Halo Han Muchen"}}]}).encode("utf-8")
def _fake_urlopen(req, timeout=None):
    _seen_req["data"] = req.data.decode("utf-8")
    return _FakeResp()
_real_urlopen = _urlreq.urlopen
_real_key = os.environ.get("TIPROUTER_API_KEY")
os.environ["TIPROUTER_API_KEY"] = "test-key"
try:
    _urlreq.urlopen = _fake_urlopen
    _out_ovr = _real_ciprouter(["韩沐宸你好"], "step-3.7-flash")
finally:
    _urlreq.urlopen = _real_urlopen
    if _real_key is None:
        del os.environ["TIPROUTER_API_KEY"]
    else:
        os.environ["TIPROUTER_API_KEY"] = _real_key
assert _out_ovr == ["Halo Han Muchen"], _out_ovr
assert "Han Muchen" in _seen_req["data"] and "韩沐宸" not in _seen_req["data"], _seen_req["data"]
assert g["apply_name_overrides"]("温薏和闺蜜") == "Wen Yi和sahabat"
assert g["apply_name_overrides"]("瘟疫") == "Wen Yi"
print("CELL TRANSLATE NAME OVERRIDE OK")

# Override yang sama jalan di transport llama (shared _translate_via_api),
# plus max_tokens 4096 dan model llama yang benar di payload.
_seen_cf = {}
def _fake_urlopen_cf(req, timeout=None):
    _seen_cf["data"] = req.data.decode("utf-8")
    return _FakeResp()
_real_key_cf = os.environ.get("CF_API_TOKEN")
_real_acc_cf = os.environ.get("CF_ACCOUNT_ID")
os.environ["CF_API_TOKEN"] = "test-cf-key"
os.environ["CF_ACCOUNT_ID"] = "test-cf-account"
_real_cf_url = g.get("CF_API_URL")
# CF_API_URL dibangun saat cell config dieksekusi, jadi set langsung di namespace cell.
g["CF_API_URL"] = ("https://api.cloudflare.com/client/v4/accounts/"
                   "test-cf-account/ai/v1/chat/completions")
try:
    _urlreq.urlopen = _fake_urlopen_cf
    _out_cf = _real_llama(["瘟疫"])
finally:
    _urlreq.urlopen = _real_urlopen
    if _real_key_cf is None:
        del os.environ["CF_API_TOKEN"]
    else:
        os.environ["CF_API_TOKEN"] = _real_key_cf
    if _real_acc_cf is None:
        del os.environ["CF_ACCOUNT_ID"]
    else:
        os.environ["CF_ACCOUNT_ID"] = _real_acc_cf
assert _out_cf == ["Halo Han Muchen"], _out_cf
assert "Wen Yi" in _seen_cf["data"] and "瘟疫" not in _seen_cf["data"], _seen_cf["data"]
_payload_cf = json.loads(_seen_cf["data"])
assert _payload_cf["model"] == g["LLAMA_MODEL"], _payload_cf
assert _payload_cf["max_tokens"] == 4096, _payload_cf
assert _payload_cf["temperature"] == 0, _payload_cf
print("CELL TRANSLATE LLAMA OVERRIDE OK")

# Circuit breaker 429: llama kena 429 -> down sisa sesi, tidak dipanggil lagi.
import urllib.error as _urlerr
_calls_429 = {"n": 0}
def _fake_urlopen_429(req, timeout=None):
    _calls_429["n"] += 1
    raise _urlerr.HTTPError(req.full_url, 429, "Too Many Requests", {}, None)
_real_key_cf2 = os.environ.get("CF_API_TOKEN")
os.environ["CF_API_TOKEN"] = "test-cf-key"
try:
    _urlreq.urlopen = _fake_urlopen_429
    assert _real_llama(["你好"]) is None
    assert _real_llama(["你好"]) is None  # panggilan ke-2 tanpa urlopen
finally:
    _urlreq.urlopen = _real_urlopen
    if _real_key_cf2 is None:
        del os.environ["CF_API_TOKEN"]
    else:
        os.environ["CF_API_TOKEN"] = _real_key_cf2
    g["_DOWN_PROVIDERS"].clear()
assert _calls_429["n"] == 1, _calls_429
print("CELL TRANSLATE 429 BREAKER OK")

# Retry 503: gagal sekali -> retry setelah jeda -> berhasil (jeda diset 0 di tes).
_calls_503 = {"n": 0}
def _fake_urlopen_503(req, timeout=None):
    _calls_503["n"] += 1
    if _calls_503["n"] == 1:
        raise _urlerr.HTTPError(req.full_url, 503, "Service Unavailable", {}, None)
    return _FakeResp()
_old_delay = g["TRANSLATE_RETRY_DELAY"]
g["TRANSLATE_RETRY_DELAY"] = 0
_real_key_cf3 = os.environ.get("CF_API_TOKEN")
os.environ["CF_API_TOKEN"] = "test-cf-key"
try:
    _urlreq.urlopen = _fake_urlopen_503
    _out_503 = _real_llama(["你好"])
finally:
    _urlreq.urlopen = _real_urlopen
    g["TRANSLATE_RETRY_DELAY"] = _old_delay
    if _real_key_cf3 is None:
        del os.environ["CF_API_TOKEN"]
    else:
        os.environ["CF_API_TOKEN"] = _real_key_cf3
    g["CF_API_URL"] = _real_cf_url
assert _out_503 == ["Halo Han Muchen"], _out_503
assert _calls_503["n"] == 2, _calls_503
print("CELL TRANSLATE RETRY 503 OK")

# Spasi aneh (U+202F) dinormalisasi ke spasi biasa sebelum dipakai.
assert g["_clean_id"]("Halo\u202fDunia") == "Halo Dunia"
assert g["_clean_id"]("a\u00a0b") == "a b"
print("CELL TRANSLATE SPACE NORMALIZE OK")

exec(compile(open(os.path.join(SRC, "nb_new_render.py"), encoding="utf-8").read(), "rd", "exec"), g)
hard = os.path.join(out, "episodes_hardsub_id", stem + "_id_hardsub.mp4")
assert os.path.getsize(hard) > 0, "hardsub tidak dibuat"
print("CELL RENDER OK", os.path.getsize(hard), "bytes")

# Output 720p: flag eksplisit True (default baru False = ukuran asli).
# Video 1920x1080 -> 1280x720; jalur filter_complex + scale diuji lewat mode static.
g["OUTPUT_720P"] = True
_big = os.path.join(eps, "big.mp4")
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=1920x1080:rate=24",
                "-t", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p", _big], check=True)
assert g["output_size"](1920, 1080) == (1280, 720)
assert g["output_size"](1080, 1920) == (720, 1280)
assert g["output_size"](640, 360) is None
_segs_big = [{"start": 0.5, "end": 1.5, "text_zh": "你好", "text_id": "Halo", "bbox": [0.2, 0.66, 0.8, 0.72]},
             {"start": 2.0, "end": 3.0, "text_zh": "再见", "text_id": "Sampai jumpa", "bbox": [0.25, 0.67, 0.75, 0.73]}]
_hard_big = os.path.join(out, "episodes_hardsub_id", "big_id_hardsub.mp4")
g["render_hardsub"](_big, _hard_big, _segs_big, 1920, 1080, mode="static")
assert g["probe"](_hard_big)[1:] == (1280, 720), g["probe"](_hard_big)
print("CELL OUTPUT 720P OK")
# Default baru (2026-11-29): OUTPUT_720P False -> ukuran asli (1080p).
g["OUTPUT_720P"] = False
assert g["output_size"](1920, 1080) is None
assert g["output_size"](1080, 1920) is None

# Sub Indo mode=none (V0) harus di bawah video, bukan tengah band Mandarin
# (2026-11-28: margin_v=602 menimpa band 0.63-0.718 di ep 1).
_band1 = (0.169, 0.63, 0.831, 0.718)
_mv_static = g["subtitle_margin_v"]("static", _band1, 1080, 1920, 45)
assert 595 <= _mv_static <= 605, _mv_static  # tengah band (~602 di ep 1)
assert g["subtitle_margin_v"]("dynamic", _band1, 1080, 1920, 45) == _mv_static
assert g["subtitle_margin_v"]("none", _band1, 1080, 1920, 45) == 115
assert g["subtitle_margin_v"]("none", None, 1080, 1920, 45) == 115
_hard_none = os.path.join(out, "episodes_hardsub_id", "big_none_id_hardsub.mp4")
g["render_hardsub"](_big, _hard_none, _segs_big, 1920, 1080, mode="none")
assert g["probe"](_hard_none)[1:] == (1920, 1080), g["probe"](_hard_none)  # default baru: ukuran asli
_ass_none = open(os.path.join(g["WORK_DIR"], "big_none_id_hardsub.ass"), encoding="utf-8").read()
assert ",30,30,64,1" in _ass_none, _ass_none
print("CELL SUB MARGIN NONE OK")

# Kartu nama/peran dibuang di cell Translate (definisi unconditional)
_card = {"start": 119.0, "end": 121.0, "text_zh": "丰宸集团总裁", "bbox": [0.05, 0.50, 0.12, 0.65]}
assert g["is_name_card"](_card["text_zh"], _card["bbox"])
_kept, _n = g["drop_name_cards"]([_card, {"start": 0.5, "end": 1.5, "text_zh": "你好", "bbox": [0.2, 0.66, 0.8, 0.72]}])
assert _n == 1 and len(_kept) == 1
print("CELL NAME CARD OK")

# Blur dynamic: radius/power baru + jendela ber-padding
# (radius 20 di-config, tapi dibatasi setengah tinggi crop: 30px -> 14)
_bsegs = [{"start": 0.5, "end": 1.5, "text_zh": "你好", "bbox": [0.2, 0.66, 0.8, 0.72]}]
_band = g["compute_band"](_bsegs, 360)
_fc, _ = g["build_blur"](_bsegs, _band, 640, 360, "dynamic")
assert "luma_radius=14" in _fc and "luma_power=3" in _fc, _fc
assert "between(t,0.100,1.900)" in _fc, _fc
print("CELL BLUR DYNAMIC OK")

# Blur none (V0, default sejak 2026-11-28): build_blur mengembalikan (None, None)
assert g["build_blur"](_bsegs, _band, 640, 360, "none") == (None, None)
# Default config (tanpa override profil) = none; profil pc juga none (V0,
# sejak 8a59c8a — sebelumnya static).
_cfg_none = open(os.path.join(SRC, "nb_new_config.py"), encoding="utf-8").read()
_cfg_none = _cfg_none.replace('EPISODES_DIR = "/content/drive/MyDrive/duanju/episodes"',
                             f'EPISODES_DIR = r"{eps}"')
_cfg_none = _cfg_none.replace('BASE_OUT_DIR = "/content/drive/MyDrive/duanju/suba_hardsub"',
                             f'BASE_OUT_DIR = r"{out}"')
_gnone = {"__name__": "__main__"}
exec(compile(_cfg_none, "config-none", "exec"), _gnone)
assert _gnone["BLUR_MODE"] == "none", _gnone["BLUR_MODE"]
assert g["BLUR_MODE"] == "none", g["BLUR_MODE"]  # override profil pc (V0)
print("CELL BLUR NONE OK")


# Metode cepat 2026-11-27: Whisper "small" + beam 1 (dari cell config),
# bukan large-v3-turbo beam 5 — itu hanya profil colab sejak 2026-11-29.
# Cell tetap bisa jalan sendiri (default small). FPS 1.0 sejak 2026-11-29
# (akurasi OCR diprioritaskan di atas waktu proses).
assert g["WHISPER_MODEL"] == "small", g["WHISPER_MODEL"]
assert g["WHISPER_BEAM"] == 1, g["WHISPER_BEAM"]
assert g["_whisper_fingerprint"]()["model"] == "small"
assert g["_whisper_fingerprint"]()["beam_size"] == 1
assert g["FPS"] == 1.0, g["FPS"]
print("CELL WHISPER SMALL OK")

# Fingerprint JSON round-trip (bug 2026-11-27, sama seperti lokal):
# roi tuple bikin resume chunk/episode di cell OCR tidak pernah cocok.
import json as _json
_fp = g["fingerprint"]()
assert _json.loads(_json.dumps(_fp)) == _fp, _fp
assert isinstance(_fp["roi"], list), _fp
# Harness pakai profil pc -> mesin OCR 1.2.3 CPU.
assert _fp["ocr"] == "rapidocr1-cpu", _fp
print("CELL FINGERPRINT ROUNDTRIP OK")

# Profil di notebook (2026-11-27): generator menyuntik PROFILES ke cell profil
# tersendiri (pretty-print) + PROFILE ke cell config; judul section jadi
# markdown cell; varian kaggle tanpa mount Drive.
import subprocess as _sp
for _prof, _out in (("colab", "colab-suba-hardsub-v2.ipynb"),
                    ("kaggle", "kaggle-suba-hardsub-v2.ipynb")):
    _r = _sp.run([sys.executable, "notebook/build_colab_nb.py", "--profile", _prof],
                 capture_output=True, text=True, cwd=BASE)
    assert _r.returncode == 0, _r.stderr
    _nb = json.load(open(os.path.join(BASE, "notebook", _out), encoding="utf-8"))
    # colab 28 cell; kaggle 27 (langkah mount Drive jadi 1 cell markdown).
    # +1 dari cell debug log 3c (2026-11-29).
    assert len(_nb["cells"]) == (28 if _prof == "colab" else 27), len(_nb["cells"])
    # Judul section harus markdown cell, bukan code cell berisi komentar.
    _headers = [c for c in _nb["cells"]
                if "".join(c.get("source", [])).startswith("## ")]
    assert _headers, "tidak ada cell judul"
    assert all(c["cell_type"] == "markdown" for c in _headers), [
        "".join(c.get("source", [])).split("\n")[0] for c in _headers
        if c["cell_type"] != "markdown"]
    _srcs = ["".join(c.get("source", [])) for c in _nb["cells"]]
    # Cell profil tersendiri (dict lengkap), cell config tinggal memakai PROFILES.
    _prof_src = next(s for s in _srcs if "PROFILES = {" in s)
    _cfg_src = next(s for s in _srcs if "PROFILES" in s and "EPISODES_DIR" in s)
    assert "PROFILES = {" not in _cfg_src, "config cell masih membawa dict PROFILES"
    assert "globals().get(\"PROFILES\", {})" in _cfg_src, "guard PROFILES hilang"
    _g2 = {"__name__": "__main__"}
    exec(compile(_prof_src, "profiles-" + _prof, "exec"), _g2)
    exec(compile(_cfg_src, "config-" + _prof, "exec"), _g2)
    assert set(_g2["PROFILES"]) == {"colab", "kaggle", "pc", "vm", "instabox"}
    assert "termux" not in _g2["PROFILES"]
    assert _g2["PROFILE"] == _prof
    assert any("drive.mount" in s for s in _srcs) == (_prof == "colab"), _prof
    if _prof == "kaggle":
        assert _g2["EPISODES_DIR"].startswith("/kaggle/input/"), _g2["EPISODES_DIR"]
        assert _g2["BASE_OUT_DIR"].startswith("/kaggle/working/"), _g2["BASE_OUT_DIR"]
        assert _g2["FPS"] == 1.0 and _g2["WHISPER_MODEL"] == "small"
        assert _g2["WHISPER_BEAM"] == 1
    else:
        assert _g2["EPISODES_DIR"].startswith("/content/drive/"), _g2["EPISODES_DIR"]
        assert _g2["FPS"] == 1.0 and _g2["WHISPER_MODEL"] == "large-v3-turbo"
        assert _g2["WHISPER_BEAM"] == 5
    # OCR GPU (2026-11-27): profil notebook pakai RapidOCR 3.x.
    assert _g2["OCR_ENGINE"] == "rapidocr3-gpu", _g2["OCR_ENGINE"]
    assert _g2["PROFILES"][_prof]["ocr_engine"] == "rapidocr3-gpu"
    # Cell install: rapidocr 3.x + onnxruntime-gpu, bukan 1.2.3.
    _install_src = next(s for s in _srcs if "pip install" in s)
    assert "rapidocr" in _install_src and "rapidocr-onnxruntime" not in _install_src, _install_src
    assert "onnxruntime-gpu" in _install_src, _install_src
    # CipRouter (2026-11-28): NLLB dihapus total — transformers +
    # sentencepiece tidak boleh ada di install cell; config harus
    # menyebut model primer step-3.7-flash.
    assert "transformers" not in _install_src and "sentencepiece" not in _install_src, _install_src
    assert "step-3.7-flash" in _cfg_src, _cfg_src
    # Gradio cell 10 (2026-11-29): gradio dipasang, ipywidgets sudah mati
    # (cell Tuning dihapus) — tidak boleh ada lagi di BARIS pip install
    # (komentar boleh menyebutnya sebagai paket yang diganti).
    _pip_lines = [l for l in _install_src.split("\n") if l.startswith("!pip install")]
    assert "gradio==6.32.0" in _install_src, _install_src
    assert not any("ipywidgets" in l for l in _pip_lines), _pip_lines
    # NVENC preset p5 (2026-11-28), bukan p6.
    assert any('"-preset", "p5"' in s for s in _srcs), "preset NVENC harus p5"
    assert not any('"p6"' in s for s in _srcs), "preset p6 tidak boleh tersisa"
    # HEVC 1080p (2026-11-29): NVENC hevc CQ 28, bukan h264 CQ 24.
    assert any('"hevc_nvenc"' in s for s in _srcs), "NVENC harus HEVC"
    assert any('"-cq", "28"' in s for s in _srcs), "CQ NVENC harus 28"
    # Cell debug log 3c (2026-11-29): tee stdout/stderr -> log-colab.txt,
    # ada di kedua profil, SETELAH validator dan SEBELUM stage cells.
    assert any("log-colab.txt" in s for s in _srcs), "cell debug log hilang"
    assert any("def stop_debug_log" in s for s in _srcs), "stop_debug_log hilang"
    _dbg_i = next(i for i, s in enumerate(_srcs) if "log-colab.txt" in s)
    _val_i = next(i for i, s in enumerate(_srcs) if "def validate_segments" in s)
    _ext_i = next(i for i, s in enumerate(_srcs) if "def extract_episode" in s)
    assert _val_i < _dbg_i < _ext_i, (_val_i, _dbg_i, _ext_i)
    # Loading bar tqdm + strip ANSI + skip extract (2026-11-30): tiap stage
    # cell memakai tqdm.auto (5 cell: extract/ocr/whisper/translate/render);
    # install cell memasang tqdm; cell debug log men-strip ANSI.
    assert sum(1 for s in _srcs if "from tqdm.auto import tqdm" in s) == 5, \
        "harus 5 cell stage pakai tqdm"
    assert "tqdm" in _install_src, "tqdm hilang di install cell"
    assert any("_strip_ansi" in s for s in _srcs), "strip ANSI hilang di cell debug log"
    assert any("def _extract_skip" in s for s in _srcs), "skip extract hilang"
    assert any("_silence_rapidocr" in s for s in _srcs), "silence RapidOCR hilang"
    # Progress dynamic + dlog (2026-11-30): tiap cell stage hanya punya SATU
    # print (ringkasan akhir "[stage] selesai ..."); detail per-item lewat
    # dlog (file log saja, format baris sama seperti print lama) dan bar
    # di-update live lewat set_postfix_str. tqdm.write TIDAK dipakai untuk
    # detail (tetap print ke stdout dan membanjiri output).
    import re as _re_src
    _stage_srcs = [s for s in _srcs if "from tqdm.auto import tqdm" in s]
    assert len(_stage_srcs) == 5, len(_stage_srcs)
    for _ss in _stage_srcs:
        assert len(_re_src.findall(r"(?<![A-Za-z0-9_])print\(", _ss)) == 1, \
            "cell stage harus punya tepat 1 print (ringkasan): " + _ss[:80]
        assert "selesai" in _ss, "ringkasan akhir hilang di cell stage"
        assert "dlog(" in _ss, "dlog hilang di cell stage"
        assert "dlog(f\"  [" in _ss, "baris detail dlog (format lama) hilang"
        assert "set_postfix_str" in _ss, "bar tidak di-update live (set_postfix_str)"
        assert "tqdm.write" not in _ss, "tqdm.write tidak boleh dipakai untuk detail"
    if _prof == "colab":
        assert "nvidia-cudnn-cu13" in _install_src and "nvidia-cublas-cu12" in _install_src
        # cudnn-cu12 tidak boleh ada di BARIS pip (komentar boleh menyebutnya
        # sebagai paket yang diganti) — cek barisnya, bukan seluruh cell.
        _pip = [l for l in _install_src.split("\n") if l.startswith("!pip install")]
        assert _pip and "nvidia-cudnn-cu12" not in _pip[0], _pip
        # ORT GPU dipasang terakhir (2026-11-28): faster-whisper menarik
        # onnxruntime CPU yang menimpa file GPU kalau satu baris pip.
        _ort_lines = [l for l in _pip if "onnxruntime-gpu" in l]
        assert _ort_lines and _ort_lines[0] == _pip[-1], _pip
        assert "--force-reinstall" in _ort_lines[0] and "--no-deps" in _ort_lines[0], _ort_lines
        assert "CUDAExecutionProvider" in _install_src, _install_src
print("CELL PROFILE OK")

# apply_notebook_profile: ganti profil dari GUI tanpa re-run cell config.
assert callable(g["apply_notebook_profile"])
_old_blur = g["PROFILES"]["pc"]["blur_mode"]
g["PROFILES"]["pc"]["blur_mode"] = "static"
g["apply_notebook_profile"]("pc")
assert g["BLUR_MODE"] == "static" and g["EPISODES_DIR"] == eps, (g["BLUR_MODE"], g["EPISODES_DIR"])
g["PROFILES"]["pc"]["blur_mode"] = _old_blur
g["apply_notebook_profile"]("pc")
assert g["BLUR_MODE"] == "none", g["BLUR_MODE"]
print("CELL APPLY PROFILE OK")

# Cell Gradio: exec dengan GRADIO_AUTOLAUNCH=False + stub fungsi per-episode;
# build_gradio_app() harus membentuk gr.Blocks tanpa launch; _run_job
# memanggil kelima tahap berurutan.
_gg = {"__name__": "__main__", "GRADIO_AUTOLAUNCH": False}
_gg["EPISODES_DIR"] = eps
_gg["PER_EP_DIR"] = os.path.join(out, "per_episode")
_gg["HARDSUB_EP_DIR"] = os.path.join(out, "episodes_hardsub_id")
_gg["BASE_OUT_DIR"] = out
_gg["PROFILE"] = "colab"
_gg["PROFILES"] = {"colab": {"note": "tes"}, "kaggle": {"note": "tes"}}
_gg["BLUR_MODE"] = "none"
_calls_gradio = []
def _stub_profile(name):
    _calls_gradio.append(("profile", name))
_gg["apply_notebook_profile"] = _stub_profile
for _fn in ("extract_episode", "ocr_episode", "whisper_episode",
            "translate_episode", "render_episode"):
    def _mk(fn):
        def _stub(vid_path, i=None, total=None):
            _calls_gradio.append((fn, os.path.basename(vid_path)))
        return _stub
    _gg[_fn] = _mk(_fn)
exec(compile(open(os.path.join(SRC, "nb_new_gradio.py"), encoding="utf-8").read(), "gradio", "exec"), _gg)
assert callable(_gg["build_gradio_app"])
_demo = _gg["build_gradio_app"]()
assert type(_demo).__name__ == "Blocks", type(_demo)
# _run_job sinkron di thread pemanggil (stub instan): lima tahap berurutan.
_calls_gradio.clear()
_gg["_run_job"]("colab", "static", [stem + ".mp4"], None)
assert _calls_gradio[0] == ("profile", "colab"), _calls_gradio
assert [c[0] for c in _calls_gradio[1:]] == ["extract_episode", "ocr_episode", "whisper_episode",
                                            "translate_episode", "render_episode"], _calls_gradio
assert _gg["BLUR_MODE"] == "static", _gg["BLUR_MODE"]
assert _gg["_job_snapshot"]()["done"] is True
# Tanpa episode -> gagal bersih, bukan exception.
_gg["_run_job"]("colab", "none", [], None)
assert _gg["_job_snapshot"]()["error"] is not None
print("CELL GRADIO OK")

# Cell debug log 3c (2026-11-29): tee stdout/stderr -> log-colab.txt.
# Exec di namespace terpisah dengan BASE_OUT_DIR temp; sys.stdout asli
# WAJIB dipulihkan di finally supaya output tes tidak ikut ter-tee.
import sys as _sys_dbg
_dbg_dir = os.path.join(td, "debug_log")
os.makedirs(_dbg_dir, exist_ok=True)
_dbg_src = open(os.path.join(SRC, "nb_new_debug_log.py"), encoding="utf-8").read()
_dbg_ns = {"__name__": "__main__", "BASE_OUT_DIR": _dbg_dir}
_dbg_stdout, _dbg_stderr = sys.stdout, sys.stderr
try:
    exec(compile(_dbg_src, "debug_log", "exec"), _dbg_ns)
    _log_path = os.path.join(_dbg_dir, "log-colab.txt")
    assert os.path.exists(_log_path), "log-colab.txt tidak dibuat"
    assert sys.stdout is not _dbg_stdout, "tee stdout tidak terpasang"
    print("baris tes debug log", flush=True)  # masuk log + output
    _log_txt = open(_log_path, encoding="utf-8").read()
    assert "sesi debug-log" in _log_txt, _log_txt
    assert "[debug-log] aktif" in _log_txt and "log-colab.txt" in _log_txt
    assert "baris tes debug log" in _log_txt, _log_txt
    # Strip ANSI (2026-11-30, log bersih): kode warna colorlog masuk log
    # sebagai teks polos; tampilkan juga ke stdout untuk cek tampilan asli.
    print("\x1b[32m[INFO] hijau\x1b[0m dan \x1b[33mkuning\x1b[0m", flush=True)
    _log_txt_ansi = open(_log_path, encoding="utf-8").read()
    assert "[INFO] hijau dan kuning" in _log_txt_ansi, _log_txt_ansi
    assert "\x1b[" not in _log_txt_ansi, "log masih berisi kode ANSI"
    assert callable(_dbg_ns["_strip_ansi"]) and _dbg_ns["_strip_ansi"]("\x1b[31mX\x1b[0m") == "X"
    print("CELL DEBUG LOG ANSI OK")
    # Re-run cell: idempotent, tidak menumpuk tee (log tidak ganda).
    exec(compile(_dbg_src, "debug_log", "exec"), _dbg_ns)
    _log_txt2 = open(_log_path, encoding="utf-8").read()
    assert _log_txt2.count("[debug-log] aktif") == 1, _log_txt2
    assert "sudah aktif" in _log_txt2, _log_txt2
    # stop_debug_log: stdout kembali asli, file tertutup, penanda tercatat.
    _dbg_ns["stop_debug_log"]()
    assert sys.stdout is _dbg_stdout, "stdout tidak dipulihkan stop_debug_log"
    assert sys.stderr is _dbg_stderr, "stderr tidak dipulihkan stop_debug_log"
    assert "debug-log berhenti" in open(_log_path, encoding="utf-8").read()
finally:
    sys.stdout, sys.stderr = _dbg_stdout, _dbg_stderr
# Fail-soft: tanpa BASE_OUT_DIR -> peringatan, stdout tidak berubah.
_dbg_ns2 = {"__name__": "__main__"}
exec(compile(_dbg_src, "debug_log", "exec"), _dbg_ns2)
assert sys.stdout is _dbg_stdout and _dbg_ns2.get("_LOG_PATH") is None
print("CELL DEBUG LOG OK")


# dlog (2026-11-30): detail ke file log SAJA, tidak tampil di notebook.
# Exec cell debug di namespace baru; alihkan stream tee ke StringIO supaya
# terlihat apa yang akan tampil di notebook, lalu panggil dlog.
import io as _io_dbg
_dbg_dir3 = os.path.join(td, "debug_log3")
os.makedirs(_dbg_dir3, exist_ok=True)
_dbg_ns3 = {"__name__": "__main__", "BASE_OUT_DIR": _dbg_dir3}
_dbg_stdout3, _dbg_stderr3 = sys.stdout, sys.stderr
try:
    exec(compile(_dbg_src, "debug_log", "exec"), _dbg_ns3)
    _log3 = os.path.join(_dbg_dir3, "log-colab.txt")
    assert callable(_dbg_ns3["dlog"]), "dlog tidak terdefinisi"
    _tee3 = sys.stdout
    _buf3 = _io_dbg.StringIO()
    _tee3._stream = _buf3
    try:
        _dbg_ns3["dlog"]("[extract] chunk 0-600s frames=10 1.2s")
        _dbg_ns3["dlog"]("\x1b[32m[ocr] hijau\x1b[0m")
    finally:
        _tee3._stream = _dbg_stdout3
    _log3_txt = open(_log3, encoding="utf-8").read()
    assert "[extract] chunk 0-600s frames=10 1.2s" in _log3_txt, _log3_txt
    assert "[ocr] hijau" in _log3_txt and "\x1b[" not in _log3_txt, _log3_txt
    assert _buf3.getvalue() == "", "dlog tidak boleh tampil di notebook: " + repr(_buf3.getvalue())
    _dbg_ns3["stop_debug_log"]()
    assert sys.stdout is _dbg_stdout3
finally:
    sys.stdout, sys.stderr = _dbg_stdout3, _dbg_stderr3
# Fail-soft: dlog tanpa tee aktif (cell debug jalan tanpa BASE_OUT_DIR)
# tidak crash dan tidak spam — pakai namespace fail-soft di atas.
_dbg_ns2["dlog"]("[extract] tanpa tee aktif")
assert sys.stdout is _dbg_stdout
print("CELL DLOG OK")
