"""Cell 5b — Whisper timing + fusi (opsional paralel dengan OCR).

Input: video episode + hasil OCR; output: <stem>_ocr.json (terfusi) + _zh.srt.
Detail keputusan VAD per-interval & re-scan: lihat docs/adr/002-whisper-vad-dan-rescan.md.
"""
import difflib
import glob
import json
import os
import re
import shutil
import subprocess
import time
import wave
from concurrent.futures import ThreadPoolExecutor

from tqdm.auto import tqdm

# dlog didefinisikan cell debug log (3c, jalan sebelum cell ini); fallback
# no-op kalau cell itu belum jalan, supaya cell ini tetap bisa jalan sendiri.
if "dlog" not in globals():
    def dlog(msg):
        return None

import numpy as np

# Nilai dari cell config kalau ada; default di sini supaya cell ini tetap
# bisa jalan sendiri (mis. sesi baru yang cell confignya belum diubah).
WHISPER_MODEL = globals().get("WHISPER_MODEL", "small")
WHISPER_BEAM = globals().get("WHISPER_BEAM", 1)
WHISPER_LANG = globals().get("WHISPER_LANG", "zh")
WHISPER_MAX_SHIFT = 1.5  # detik, batas geser timing OCR ke timing Whisper
RESCAN_STEP = globals().get("RESCAN_STEP", 0.25)
RESCAN_PAD = globals().get("RESCAN_PAD", 0.2)
RESCAN_UPSCALE = globals().get("RESCAN_UPSCALE", 4)
RESCAN_MIN_DUR = globals().get("RESCAN_MIN_DUR", 0.2)
WHISPER_TEMPERATURES = [0.0, 0.2, 0.4]  # fallback temperature decode
NO_SPEECH_MAX = 0.5  # buang segmen ASR dengan no_speech_prob di atas ini
# Decoder faster-whisper sendiri sudah membuang segmen dengan
# no_speech_prob > 0.6 (default no_speech_threshold), TAPI segmen itu
# diselamatkan lagi kalau avg_logprob > log_prob_threshold (-1.0, sering
# terpenuhi) — jadi 0.5 di sini lebih ketat dan bukan no-op: menangkap
# segmen borderline 0.5-0.6 yang lolos, biasanya halusinasi/sunyi.
DROP_REPEAT_ASR = 3  # buang rangkaian teks ASR sama >=3x berturut-turut


# @include srt_utils.py


def probe(path):
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height:format=duration", "-of", "json", path],
        capture_output=True, text=True)
    try:
        info = json.loads(r.stdout)
        st = info.get("streams") or [{}]
        return (float(info.get("format", {}).get("duration", 0.0)),
                int(st[0].get("width", 0)), int(st[0].get("height", 0)))
    except Exception:
        return 0.0, 0, 0


def _whisper_fingerprint():
    return {
        "profile": globals().get("PROFILE", "colab"),
        "model": WHISPER_MODEL,
        "lang": WHISPER_LANG,
        "vad_mode": "per-chunk",
        "condition_on_previous_text": False,
        "temperature": WHISPER_TEMPERATURES,
        "beam_size": WHISPER_BEAM,
        "word_timestamps": True,
        "no_speech_max": NO_SPEECH_MAX,
        "drop_repeat_asr": DROP_REPEAT_ASR,
        "drop_failed_asr": 1,
        "chunk_seconds": CHUNK_SECONDS,
        "rescan_step": RESCAN_STEP,
        "rescan_pad": RESCAN_PAD,
        "rescan_upscale": RESCAN_UPSCALE,
        "rescan_min_dur": RESCAN_MIN_DUR,
        "credit_filter": 1,
    }


def _extract_audio(vid_path, wav_path):
    if os.path.exists(wav_path):
        return wav_path
    os.makedirs(os.path.dirname(wav_path), exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", vid_path, "-vn", "-ac", "1",
         "-ar", "16000", wav_path],
        check=True, capture_output=True)
    return wav_path


_cpu_model = None  # diisi saat fallback CPU karena libcublas hilang


def _preload_cublas():
    """Preload libcublas.so.12 dari paket nvidia-cublas-cu12 (kalau ada).

    Di Colab, faster-whisper/ctranslate2 butuh libcublas.so.12 saat encode
    di GPU, tapi library itu tidak selalu ada di image Colab. Kalau tidak
    di-preload, encode gagal: "Library libcublas.so.12 is not found".
    """
    try:
        import ctypes
        import glob as _glob
        import sysconfig
        base = sysconfig.get_paths().get("purelib", "")
        for pat in (os.path.join(base, "nvidia", "cublas", "lib", "libcublas.so.12"),
                    os.path.join(base, "nvidia", "cudnn", "lib", "libcudnn.so.9"),
                    "/usr/local/cuda/lib64/libcublas.so.12"):
            for path in _glob.glob(pat):
                try:
                    ctypes.CDLL(path)
                    return True
                except Exception:
                    continue
    except Exception:
        pass
    return False


def _get_model(force_cpu=False):
    # Unduh model HF berkinerja tinggi via Xet (pengganti hf_transfer).
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    _hf_fn = globals().get("_get_secret")
    if callable(_hf_fn):
        try:
            _hf_tok = _hf_fn("HF_TOKEN")
        except TypeError:
            _hf_tok = _hf_fn("HF_TOKEN", "")
        if _hf_tok:
            os.environ["HF_TOKEN"] = str(_hf_tok).strip()
    elif os.environ.get("HF_TOKEN"):
        os.environ["HF_TOKEN"] = os.environ["HF_TOKEN"].strip()
    _preload_cublas()
    from faster_whisper import WhisperModel
    if force_cpu:
        dlog("  [whisper] pakai CPU int8 (fallback libcublas)")
        return WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    try:
        import torch
        has_cuda = bool(torch.cuda.is_available())
    except Exception:
        has_cuda = False
    if has_cuda:
        return WhisperModel(WHISPER_MODEL, device="cuda", compute_type="float16")
    dlog("  [whisper] GPU tidak tersedia, fallback CPU int8 (lebih lambat)")
    return WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")


def _load_wav_array(path):
    """Baca WAV ke float32 ndarray (mono, -1.0..1.0).

    Jangan serahkan path WAV ke faster-whisper: versi 1.2.1 + PyAV 19
    crash di decode_audio -> av.open(..., metadata_errors="ignore")
    karena PyAV 19 tidak lagi menerima argumen itu. Membaca WAV
    langsung dengan stdlib wave + numpy melewati jalur itu.
    """
    with wave.open(path, "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if sampwidth == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"sampwidth WAV tidak didukung: {sampwidth}")
    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)
    return np.ascontiguousarray(audio, dtype=np.float32)


def _transcribe_intervals(model, audio, start):
    """Transkrip audio per interval VAD (tanpa concat), timestamp di-offset.

    faster-whisper 1.2.1 saat vad_filter=True memanggil
    get_speech_timestamps lalu collect_chunks yang MENGGABUNG semua
    chunk speech tanpa jeda sebelum decode — model tidak bisa dengar
    batas antar-chunk dan menggabung kata di seberang celah VAD jadi
    segmen monster (ep 1 run 4: 24 dtk, celah 23 dtk di tengah segmen;
    tuning VAD tidak bisa memperbaikinya, teruji 2026-11-29).
    Di sini interval speech dihitung sendiri dengan setting yang sama
    persis dengan default internal faster-whisper, lalu tiap interval
    diiris dan di-transcribe terpisah (vad_filter=False) dan timestamp
    segmen + kata di-offset ke waktu video. Teruji di VM 2026-11-29
    (model small, CPU int8): 38 interval -> 37 segmen, maks 2,1 dtk,
    0 segmen >10 dtk, 0 tumpang tindih, 1 segmen 1 kata.

    JANGAN oper clip_timestamps dict ke model.transcribe — method itu
    mengharapkan str/List[float] dan dict akan crash (terbukti di
    eksperimen); iris array + offset seperti di sini yang jalan.
    Return (segmen, n_nospeech_dibuang).
    """
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    opts = VadOptions(threshold=0.5, min_speech_duration_ms=0,
                      max_speech_duration_s=30, min_silence_duration_ms=160,
                      speech_pad_ms=400)
    speech = get_speech_timestamps(audio, vad_options=opts, sampling_rate=16000)
    out = []
    n_nospeech = 0
    for iv in speech:
        s0 = iv["start"] / 16000.0
        chunk = audio[iv["start"]:iv["end"]]
        segments, _info = model.transcribe(
            chunk, language=WHISPER_LANG, vad_filter=False,
            condition_on_previous_text=False, temperature=WHISPER_TEMPERATURES,
            beam_size=WHISPER_BEAM, word_timestamps=True)
        for seg in segments:
            nsp = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
            if nsp > NO_SPEECH_MAX:
                n_nospeech += 1
                continue
            words = []
            for w in (seg.words or []):
                words.append({"start": round(start + s0 + float(w.start), 3),
                              "end": round(start + s0 + float(w.end), 3),
                              "word": str(w.word).strip()})
            out.append({
                "start": round(start + s0 + float(seg.start), 3),
                "end": round(start + s0 + float(seg.end), 3),
                "text": str(seg.text).strip(),
                "words": words,
                "avg_logprob": float(getattr(seg, "avg_logprob", 0.0) or 0.0),
                "no_speech_prob": nsp,
            })
    return out, n_nospeech


def _transcribe_chunk(model, wav_path, start, dur):
    """Transkrip satu chunk audio, timestamp di-offset ke waktu video.

    Kalau encode GPU gagal karena libcublas.so.12 tidak ditemukan,
    otomatis ganti ke model CPU int8 dan coba sekali lagi — cell tidak
    crash, cuma lebih lambat. Model CPU dipakai untuk chunk berikutnya.
    """
    global _cpu_model
    if _cpu_model is not None:
        model = _cpu_model
    tmp = wav_path + f".chunk{int(start)}.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}",
         "-i", wav_path, tmp],
        check=True, capture_output=True)
    try:
        audio = _load_wav_array(tmp)
        try:
            out, n_nospeech = _transcribe_intervals(model, audio, start)
        except RuntimeError as e:
            if "cublas" not in str(e).lower() and "libcublas" not in str(e).lower():
                raise
            dlog("  [whisper] libcublas.so.12 tidak ditemukan di GPU, "
                 "fallback ke CPU int8 (lebih lambat, tapi jalan)")
            _cpu_model = _get_model(force_cpu=True)
            out, n_nospeech = _transcribe_intervals(_cpu_model, audio, start)
        if n_nospeech:
            dlog(f"  [whisper] chunk {start:.0f}s: {n_nospeech} segmen "
                 f"dibuang (no_speech_prob > {NO_SPEECH_MAX})")
        return out
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _overlap(a_start, a_end, b_start, b_end):
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _similarity(a, b):
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def fuse_segments(ocr_segs, whisper_segs):
    """Gabung OCR + Whisper. Return (fused, stats).

    OCR sumber terpercaya; saat konflik, timing OCR dipertahankan.
    Konflik dihitung DULU dari similarity teks, baru geseran timing
    diterapkan — segmen konflik tidak digeser sama sekali, segmen yang
    tidak konflik digeser ke timing kata Whisper seperti sebelumnya.
    """
    fused = []
    used_whisper = set()
    stats = {"timing_fixed": 0, "whisper_only": 0, "conflict": 0, "ocr_only": 0}
    conflict_samples = []

    for o in ocr_segs:
        o_start, o_end = float(o["start"]), float(o["end"])
        overlapping = []
        for wi, w in enumerate(whisper_segs):
            if _overlap(o_start, o_end, float(w["start"]), float(w["end"])) > 0:
                overlapping.append((wi, w))
        if not overlapping:
            fused.append({**o, "source": "ocr", "conflict": False,
                          "timing_unverified": True})
            stats["ocr_only"] += 1
            continue
        for wi, _w in overlapping:
            used_whisper.add(wi)
        # Timing dari word timestamp Whisper di dalam overlap
        word_times = []
        whisper_texts = []
        for _wi, w in overlapping:
            whisper_texts.append(w.get("text", ""))
            for wd in (w.get("words") or []):
                if _overlap(o_start, o_end, wd["start"], wd["end"]) > 0:
                    word_times.append((wd["start"], wd["end"]))
        whisper_text = " ".join(whisper_texts).strip()
        skor_cocok = _similarity(o.get("text_zh", ""), whisper_text) if whisper_text else 1.0
        conflict = False
        if whisper_text and skor_cocok < 0.5:
            conflict = True
            stats["conflict"] += 1
            if len(conflict_samples) < 20:
                conflict_samples.append({
                    "start": round(o_start, 3),
                    "end": round(o_end, 3),
                    "text_zh": o.get("text_zh", ""),
                    "asr_text": whisper_text,
                    "skor_cocok": round(skor_cocok, 3),
                })
        new_start, new_end = o_start, o_end
        if not conflict and word_times:
            ws = min(t[0] for t in word_times)
            we = max(t[1] for t in word_times)
            # Batas geser supaya satu kesalahan Whisper tidak merusak timing
            new_start = max(o_start - WHISPER_MAX_SHIFT, min(o_start + WHISPER_MAX_SHIFT, ws))
            new_end = max(o_end - WHISPER_MAX_SHIFT, min(o_end + WHISPER_MAX_SHIFT, we))
            if new_end - new_start < 0.35:
                new_end = new_start + 0.35
            if abs(new_start - o_start) > 0.05 or abs(new_end - o_end) > 0.05:
                stats["timing_fixed"] += 1
        fused.append({**o, "start": round(new_start, 3), "end": round(new_end, 3),
                      "source": "ocr", "conflict": conflict,
                      "timing_unverified": False})

    for wi, w in enumerate(whisper_segs):
        if wi in used_whisper:
            continue
        if float(w["end"]) - float(w["start"]) < 0.35:
            continue
        if not (w.get("text") or "").strip():
            continue
        fused.append({"start": float(w["start"]), "end": float(w["end"]),
                      "text_zh": w["text"].strip(), "bbox": None,
                      "source": "asr", "conflict": False,
                      "timing_unverified": False})
        stats["whisper_only"] += 1

    fused.sort(key=lambda s: (float(s["start"]), float(s["end"])))
    stats["_conflict_samples"] = conflict_samples
    return fused, stats


def rescan_misses(vid_path, fused):
    """Re-scan target: segmen Whisper-only (suara ada, OCR tidak menemukan
    teks) di-OCR ulang dengan sampling rapat di sekitar intervalnya.
    Return (fused_baru, stats, dropped). Segmen yang pulih jadi
    source="ocr-rescan" (teks dari OCR, timing tetap dari Whisper);
    yang tidak pulih DIBUANG dari fused dan dikumpulkan ke `dropped`
    (termasuk yang terlalu pendek untuk di-rescan, dur < RESCAN_MIN_DUR)
    — pemanggil menulisnya ke file review `<stem>_review_asr.json`
    supaya tidak ada baris yang hilang diam-diam.

    Butuh fungsi OCR dari cell OCR (get_engine/load_crop/ocr_batch/
    _merge_boxes). Kalau cell OCR belum jalan di sesi ini (mis. resume dari
    sesi lama), re-scan dilewati dengan pesan — jalankan cell OCR dulu
    kalau mau re-scan ikut jalan.
    Kasus nyata (ep 1): 睡了 (2 karakter kecil, ~5,5 dtk) dan 干杯
    (transisi 55 dtk) lolos dari sampling 0,5 fps; upscale 3 di frame
    5,5 dtk tidak menemukan apa-apa, jadi re-scan pakai sampling rapat
    0,25 dtk + upscale lebih besar (RESCAN_UPSCALE)."""
    stats = {"rescanned": 0, "recovered": 0, "still_missing": 0, "dropped": 0}
    dropped = []
    need = ("get_engine", "load_crop", "ocr_batch", "_merge_boxes")
    if any(n not in globals() for n in need):
        dlog("  [rescan] fungsi OCR tidak ada di sesi ini, dilewati "
             "(jalankan cell OCR dulu)")
        return fused, stats, dropped
    engine = get_engine()
    tmpd = os.path.join(WORK_DIR, "rescan")
    os.makedirs(tmpd, exist_ok=True)
    out = []
    for s in fused:
        if s.get("source") != "asr":
            out.append(s)
            continue
        dur_s = float(s["end"]) - float(s["start"])
        if dur_s < RESCAN_MIN_DUR:
            dropped.append({"start": round(float(s["start"]), 3),
                            "end": round(float(s["end"]), 3),
                            "text_zh": s.get("text_zh", ""),
                            "reason": "asr_rescan_failed"})
            stats["still_missing"] += 1
            stats["dropped"] += 1
            continue
        stats["rescanned"] += 1
        t0 = max(0.0, float(s["start"]) - RESCAN_PAD)
        t1 = float(s["end"]) + RESCAN_PAD
        times, t = [], t0
        while t <= t1 + 1e-9:
            times.append(round(t, 3))
            t += RESCAN_STEP
        found = {}  # teks -> [bbox...]
        global UPSCALE
        _old_up = globals().get("UPSCALE", 1)
        try:
            UPSCALE = RESCAN_UPSCALE
            for t in times:
                fp = os.path.join(tmpd, "r.png")
                r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}",
                                    "-i", vid_path, "-frames:v", "1", fp],
                                   capture_output=True)
                if r.returncode != 0 or not os.path.exists(fp):
                    continue
                arr, _w, _h, cw, ch, gate = load_crop(fp)[:6]
                if not gate:
                    continue
                txt, box = ocr_batch(engine, [(arr, cw, ch)])[0]
                if txt and box:
                    found.setdefault(txt, []).append(box)
        finally:
            UPSCALE = _old_up
        if not found:
            dropped.append({"start": round(float(s["start"]), 3),
                            "end": round(float(s["end"]), 3),
                            "text_zh": s.get("text_zh", ""),
                            "reason": "asr_rescan_failed"})
            stats["still_missing"] += 1
            stats["dropped"] += 1
            continue
        best = max(found.items(), key=lambda kv: len(kv[1]))[0]
        out.append({**s, "text_zh": best, "bbox": _merge_boxes(found[best]),
                    "source": "ocr-rescan", "conflict": False})
        stats["recovered"] += 1
    shutil.rmtree(tmpd, ignore_errors=True)
    out.sort(key=lambda s: (float(s["start"]), float(s["end"])))
    return out, stats, dropped


def drop_repeat_asr(segs):
    """Buang rangkaian teks ASR yang SAMA >= DROP_REPEAT_ASR kali
    berturut-turut, simpan yang pertama saja.

    Whisper kadang mengulang satu frasa yang sama (halusinasi) di segmen
    berurutan. Hanya yang berurutan dan >=3x; 2x berturut-turut tetap
    dipertahankan (bisa jadi pengulangan asli). Teks dibandingkan
    setelah strip + normalisasi whitespace. Return (segs_baru, n_dibuang).
    """
    out = []
    dropped = 0
    i = 0
    n = len(segs)
    while i < n:
        t = re.sub(r"\s+", " ", (segs[i].get("text") or "").strip())
        j = i + 1
        while j < n:
            tj = re.sub(r"\s+", " ", (segs[j].get("text") or "").strip())
            if tj and tj == t:
                j += 1
            else:
                break
        run = j - i
        if t and run >= DROP_REPEAT_ASR:
            # Rangkaian >=3x: simpan yang PERTAMA saja, buang sisanya.
            out.append(segs[i])
            dropped += run - 1
        else:
            out.extend(segs[i:j])
        i = j
    return out, dropped


# ========================= tahap 5b: Whisper =========================
_whisper_model = None  # cache model antar episode (load sekali per sesi)


def _transcribe_episode_asr(vid_path, stem, dur, tag="", bar=None):
    """Ekstrak audio + transkrip semua chunk Whisper untuk satu episode."""
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = _get_model()
    model = _whisper_model
    wav_path = os.path.join(WORK_DIR, "audio", stem + ".wav")
    _extract_audio(vid_path, wav_path)

    cdir = os.path.join(WORK_DIR, "chunks", stem)
    os.makedirs(cdir, exist_ok=True)
    fp = _whisper_fingerprint()
    whisper_segs = []
    starts, s = [], 0.0
    while s < max(dur, 0.1):
        starts.append(s)
        s += CHUNK_SECONDS
    for start in starts:
        cend = min(start + CHUNK_SECONDS, dur if dur > 0 else start + CHUNK_SECONDS)
        cpath = os.path.join(cdir, f"whisper_chunk_{int(start):06d}.json")
        data = None
        if os.path.exists(cpath):
            try:
                with open(cpath, encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("fingerprint") != fp:
                    data = None
            except Exception:
                data = None
        if data is None:
            got = _transcribe_chunk(model, wav_path, start, cend - start)
            write_json_atomic(cpath, {"start": start, "end": cend,
                                      "fingerprint": fp, "segments": got})
            whisper_segs.extend(got)
        else:
            whisper_segs.extend(data.get("segments", []))
        if bar is not None:
            _max_asr = max((float(seg["end"]) - float(seg["start"])
                            for seg in whisper_segs), default=0.0)
            bar.set_postfix_str(f"{stem} chunk {start:.0f}s "
                                f"{len(whisper_segs)} segmen ASR maks {_max_asr:.1f}s")
    whisper_segs.sort(key=lambda x: float(x["start"]))
    whisper_segs, _n_rep = drop_repeat_asr(whisper_segs)
    if _n_rep:
        dlog(f"[whisper] {tag}{stem}: {_n_rep} segmen ASR berulang "
             f"(>={DROP_REPEAT_ASR}x) dibuang")
    return whisper_segs, fp


def whisper_episode(vid_path, i=None, total=None, bar=None):
    """OCR (jika mode paralel & belum ada) + Whisper + fusi satu episode.
    Return True kalau diproses, False kalau dilewati (belum OCR / sudah fusi)."""
    stem = os.path.splitext(os.path.basename(vid_path))[0]
    ep_json = os.path.join(PER_EP_DIR, f"{stem}_ocr.json")
    whisper_json = os.path.join(PER_EP_DIR, f"{stem}_whisper.json")
    tag = f"{i}/{total} " if i is not None else ""
    dur, vw, vh = probe(vid_path)

    _ocr_stale = True
    if os.path.exists(ep_json):
        try:
            with open(ep_json, encoding="utf-8") as f:
                _old_ep = json.load(f)
            if "fingerprint" in globals() and _old_ep.get("fingerprint") == fingerprint():
                _ocr_stale = False
            elif "fingerprint" not in globals():
                _ocr_stale = False
        except Exception:
            _ocr_stale = True

    need_parallel = (globals().get("PARALLEL_OCR_WHISPER", False)
                     and "ocr_episode" in globals()
                     and _ocr_stale)
    if need_parallel:
        dlog(f"[parallel] {tag}{stem}: mulai OCR + Whisper bersamaan")
        try:
            with ThreadPoolExecutor(max_workers=2) as ex:
                f_ocr = ex.submit(ocr_episode, vid_path, i, total, None)
                f_asr = ex.submit(_transcribe_episode_asr, vid_path, stem, dur, tag, None)
                f_ocr.result()
                whisper_segs, fp = f_asr.result()
        except Exception as e:
            msg = str(e).lower()
            if "out of memory" in msg or "oom" in msg:
                warn = f"  [parallel] WARNING {stem}: {e} -> ulang mode berurutan"
                dlog(warn)
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                ocr_episode(vid_path, i, total, bar=bar)
                whisper_segs, fp = _transcribe_episode_asr(vid_path, stem, dur, tag, bar=bar)
            else:
                raise
        with open(ep_json, encoding="utf-8") as f:
            payload = json.load(f)
        ocr_segs = payload.get("segments", [])
    else:
        if not os.path.exists(ep_json):
            dlog(f"[whisper] {tag}{stem}: skip (belum OCR)")
            if bar is not None:
                bar.set_postfix_str(f"{stem} skip")
            return False
        with open(ep_json, encoding="utf-8") as f:
            payload = json.load(f)
        if payload.get("whisper_applied") and payload.get("whisper_fingerprint") == _whisper_fingerprint():
            dlog(f"[whisper] {tag}{stem}: skip (fusi sudah ada)")
            if bar is not None:
                bar.set_postfix_str(f"{stem} skip")
            return False
        ocr_segs = payload.get("segments", [])
        dlog(f"[whisper] {tag}{stem} | {dur:.1f}s {len(ocr_segs)} segmen OCR")
        if bar is not None:
            bar.set_postfix_str(f"{stem} {dur:.0f}s {len(ocr_segs)} segmen")
        whisper_segs, fp = _transcribe_episode_asr(vid_path, stem, dur, tag, bar=bar)

    _t_fusi0 = time.time()
    fused, stats = fuse_segments(ocr_segs, whisper_segs)
    _dt_fusi = time.time() - _t_fusi0
    if "STAGE_TIMES" in globals():
        STAGE_TIMES["fusi"] = float(STAGE_TIMES.get("fusi", 0.0)) + _dt_fusi
    conflict_samples = stats.pop("_conflict_samples", [])
    if conflict_samples:
        fusi_path = os.path.join(PER_EP_DIR, f"{stem}_review_fusi.json")
        write_json_atomic(fusi_path, {"episode": stem, "conflicts": conflict_samples[:20]})
    _t_rs0 = time.time()
    fused, rstats, dropped = rescan_misses(vid_path, fused)
    _dt_rs = time.time() - _t_rs0
    if "STAGE_TIMES" in globals():
        STAGE_TIMES["rescan"] = float(STAGE_TIMES.get("rescan", 0.0)) + _dt_rs
    globals().setdefault("DROPPED", {})[stem] = len(dropped)
    globals().setdefault("LINES", {})[stem] = len(fused)
    if rstats["rescanned"]:
        dlog(f"[whisper] {tag}{stem}: re-scan {rstats['rescanned']} "
             f"segmen Whisper-only, pulih {rstats['recovered']}, "
             f"tetap hilang {rstats['still_missing']}, "
             f"dibuang {rstats['dropped']}")
    if dropped:
        review_path = os.path.join(PER_EP_DIR, f"{stem}_review_asr.json")
        write_json_atomic(review_path, {"episode": stem, "dropped": dropped})
        dlog(f"[whisper] {tag}{stem}: {len(dropped)} segmen ASR gagal "
             f"re-scan dibuang, lihat {review_path}")
    # Fusi bisa menimbulkan overlap (timing OCR digeser ke timing kata
    # Whisper + segmen Whisper-only disisipkan). Rapikan di sini kalau
    # normalisasi tersedia; kalau tidak (mis. cell 3b lama yang jalan),
    # potong overlap secara sederhana — cell Translate tetap menormalisasi
    # lagi sebelum menulis SRT ID, jadi ini bukan satu-satunya pengaman.
    if "normalize_segments" in globals():
        fused, _nstats = normalize_segments(fused)
        dlog(f"[whisper] {tag}{stem}: normalisasi "
             f"durasi_dipangkas={_nstats['trimmed']} dibuang={_nstats['dropped']} "
             f"dibungkus={_nstats['wrapped']} dipecah={_nstats['split']}")
    else:
        _trimmed = 0
        for _i in range(len(fused) - 1):
            if float(fused[_i]["end"]) > float(fused[_i + 1]["start"]) - 0.04:
                fused[_i] = dict(fused[_i])
                fused[_i]["end"] = round(float(fused[_i + 1]["start"]) - 0.04, 3)
                _trimmed += 1
        if _trimmed:
            dlog(f"[whisper] {tag}{stem}: potong overlap sederhana {_trimmed}")
    payload["segments"] = fused
    payload["whisper_applied"] = True
    payload["whisper_fingerprint"] = fp
    write_json_atomic(ep_json, payload)
    write_json_atomic(whisper_json, {"episode": stem, "model": WHISPER_MODEL,
                                     "segments": whisper_segs})
    write_srt(fused, os.path.join(PER_EP_DIR, f"{stem}_zh.srt"), "text_zh")
    dlog(f"[whisper] {tag}{stem}: timing diperbaiki {stats['timing_fixed']}, "
         f"whisper-only {stats['whisper_only']}, konflik {stats['conflict']}, "
         f"ocr-only {stats['ocr_only']}, rescan={rstats['rescanned']} kali {_dt_rs:.1f}s")
    if bar is not None:
        bar.set_postfix_str(f"{stem} timing {stats['timing_fixed']} "
                            f"asr-only {stats['whisper_only']}")
    return True


exts = (".mp4", ".mkv", ".webm", ".mov", ".avi")
videos = sorted([p for p in glob.glob(os.path.join(EPISODES_DIR, "*")) if p.lower().endswith(exts)],
                key=natural_key)[:MAX_EPISODES]
dlog(f"[whisper] {len(videos)} episode (maks {MAX_EPISODES}) | model {WHISPER_MODEL}")

_t_wh0 = time.time()
_st_ref = globals().get("STAGE_TIMES") if isinstance(globals().get("STAGE_TIMES"), dict) else None
_fusi0 = float(_st_ref.get("fusi", 0.0)) if _st_ref is not None else 0.0
_rs0 = float(_st_ref.get("rescan", 0.0)) if _st_ref is not None else 0.0
_n_wh_proc = 0
_n_wh_skip = 0
_wh_bar = tqdm(videos, desc="[whisper]", total=len(videos))
for i, vid_path in enumerate(_wh_bar, 1):
    _wh_bar.set_postfix_str(os.path.basename(vid_path))
    if whisper_episode(vid_path, i, len(videos), bar=_wh_bar):
        _n_wh_proc += 1
    else:
        _n_wh_skip += 1

_dt_wh = time.time() - _t_wh0
if _st_ref is not None:
    _d_fusi = float(_st_ref.get("fusi", 0.0)) - _fusi0
    _d_rs = float(_st_ref.get("rescan", 0.0)) - _rs0
    _st_ref["whisper"] = max(0.0, _dt_wh - _d_fusi - _d_rs)
print(f"[whisper] selesai: {_n_wh_proc} diproses, {_n_wh_skip} dilewati, {_dt_wh:.1f} dtk", flush=True)
