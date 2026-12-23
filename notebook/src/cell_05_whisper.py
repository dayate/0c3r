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

from tqdm import tqdm

if "dlog" not in globals():
    def dlog(msg):
        return None

import numpy as np

WHISPER_MODEL = globals().get("WHISPER_MODEL", "small")
WHISPER_BEAM = globals().get("WHISPER_BEAM", 1)
WHISPER_LANG = globals().get("WHISPER_LANG", "zh")
WHISPER_MAX_SHIFT = 1.5
RESCAN_STEP = globals().get("RESCAN_STEP", 0.25)
RESCAN_PAD = globals().get("RESCAN_PAD", 0.2)
RESCAN_UPSCALE = globals().get("RESCAN_UPSCALE", 4)
RESCAN_MIN_DUR = globals().get("RESCAN_MIN_DUR", 0.2)
WHISPER_TEMPERATURES = [0.0, 0.2, 0.4]
NO_SPEECH_MAX = 0.5
DROP_REPEAT_ASR = 3


# @include srt_utils.py
# @include media.py
# @include zh_norm.py
# @include drama_context.py
# @include fingerprints.py
# @include funasr_verify.py

_whisper_fingerprint = whisper_fingerprint


def _extract_audio(vid_path, wav_path):
    if os.path.exists(wav_path):
        return wav_path
    os.makedirs(os.path.dirname(wav_path), exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", vid_path, "-vn", "-ac", "1",
         "-ar", "16000", wav_path],
        check=True, capture_output=True)
    return wav_path


_cpu_model = None


def _preload_cublas():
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
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    opts = VadOptions(threshold=0.5, min_speech_duration_ms=0,
                      max_speech_duration_s=30, min_silence_duration_ms=160,
                      speech_pad_ms=400)
    speech = get_speech_timestamps(audio, vad_options=opts, sampling_rate=16000)
    out = []
    n_nospeech = 0
    n_leaks = 0
    _ctx = globals().get("DRAMA_CONTEXT") or {"names": globals().get("GLOSSARY_NAMES") or {}}
    init_prompt = build_whisper_initial_prompt(_ctx)
    for iv in speech:
        s0 = iv["start"] / 16000.0
        chunk = audio[iv["start"]:iv["end"]]
        segments, _info = model.transcribe(
            chunk, language=WHISPER_LANG, vad_filter=False,
            condition_on_previous_text=False, temperature=WHISPER_TEMPERATURES,
            beam_size=WHISPER_BEAM, word_timestamps=True,
            initial_prompt=(init_prompt or None))
        for seg in segments:
            nsp = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
            if nsp > NO_SPEECH_MAX:
                n_nospeech += 1
                continue
            seg_text = str(seg.text).strip()
            if is_whisper_prompt_leak(seg_text, _ctx):
                n_leaks += 1
                continue
            words = []
            for w in (seg.words or []):
                words.append({"start": round(start + s0 + float(w.start), 3),
                              "end": round(start + s0 + float(w.end), 3),
                              "word": str(w.word).strip()})
            out.append({
                "start": round(start + s0 + float(seg.start), 3),
                "end": round(start + s0 + float(seg.end), 3),
                "text": seg_text,
                "words": words,
                "avg_logprob": float(getattr(seg, "avg_logprob", 0.0) or 0.0),
                "no_speech_prob": nsp,
            })
    if n_leaks:
        dlog(f"  [whisper] chunk {start:.0f}s: {n_leaks} segmen prompt-leak dibuang")
    return out, n_nospeech


def _transcribe_chunk(model, wav_path, start, dur):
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
    fused = []
    used_whisper = set()
    stats = {"timing_fixed": 0, "whisper_only": 0, "conflict": 0, "ocr_only": 0}
    conflict_samples = []

    dialog_ocr = [o for o in ocr_segs if (o.get("track") or "dialog") == "dialog"]
    overlay_ocr = [o for o in ocr_segs if (o.get("track") or "dialog") != "dialog"]

    for o in dialog_ocr:
        o_start, o_end = float(o["start"]), float(o["end"])
        overlapping = []
        for wi, w in enumerate(whisper_segs):
            if _overlap(o_start, o_end, float(w["start"]), float(w["end"])) > 0:
                overlapping.append((wi, w))
        if not overlapping:
            if callable(globals().get("is_unverified_single_char_noise")) and is_unverified_single_char_noise(o.get("text_zh", "")):
                continue
            fused.append({**o, "track": o.get("track") or "dialog", "source": "ocr",
                          "conflict": False, "timing_unverified": True})
            stats["ocr_only"] += 1
            continue
        for wi, _w in overlapping:
            used_whisper.add(wi)
        word_times = []
        whisper_texts = []
        for _wi, w in overlapping:
            whisper_texts.append(w.get("text", ""))
            for wd in (w.get("words") or []):
                if _overlap(o_start, o_end, wd["start"], wd["end"]) > 0:
                    word_times.append((wd["start"], wd["end"]))
        whisper_text = " ".join(whisper_texts).strip()
        skor_cocok = zh_match_score(o.get("text_zh", ""), whisper_text) if whisper_text else 1.0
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
            new_start = max(o_start - WHISPER_MAX_SHIFT, min(o_start + WHISPER_MAX_SHIFT, ws))
            new_end = max(o_end - WHISPER_MAX_SHIFT, min(o_end + WHISPER_MAX_SHIFT, we))
            if new_end - new_start < 0.35:
                new_end = new_start + 0.35
            if abs(new_start - o_start) > 0.05 or abs(new_end - o_end) > 0.05:
                stats["timing_fixed"] += 1
        fused.append({**o, "track": o.get("track") or "dialog",
                      "start": round(new_start, 3), "end": round(new_end, 3),
                      "source": "ocr", "conflict": conflict,
                      "timing_unverified": False})

    for ov in overlay_ocr:
        if (ov.get("track") or "") == "secondary":
            ov_start, ov_end = float(ov["start"]), float(ov["end"])
            ov_txt = ov.get("text_zh", "")
            for wi, w in enumerate(whisper_segs):
                if _overlap(ov_start, ov_end, float(w["start"]), float(w["end"])) > 0:
                    w_txt = (w.get("text") or "").strip()
                    if w_txt and zh_match_score(ov_txt, w_txt) >= 0.55:
                        used_whisper.add(wi)
        fused.append({**ov, "source": ov.get("source") or "ocr",
                      "conflict": False, "timing_unverified": True})

    for wi, w in enumerate(whisper_segs):
        if wi in used_whisper:
            continue
        if float(w["end"]) - float(w["start"]) < 0.35:
            continue
        if not (w.get("text") or "").strip():
            continue
        fused.append({"start": float(w["start"]), "end": float(w["end"]),
                      "text_zh": w["text"].strip(), "bbox": None,
                      "track": "dialog", "source": "asr", "conflict": False,
                      "timing_unverified": False})
        stats["whisper_only"] += 1

    fused.sort(key=lambda s: (float(s["start"]), float(s["end"])))
    stats["_conflict_samples"] = conflict_samples
    return fused, stats


def rescan_misses(vid_path, fused):
    stats = {"rescanned": 0, "recovered": 0, "still_missing": 0, "dropped": 0}
    dropped = []
    need = ("get_engine", "load_crop", "ocr_batch", "_merge_boxes", "_frame_shape")
    if any(n not in globals() for n in need):
        dlog("  [rescan] fungsi OCR tidak ada di sesi ini, dilewati "
             "(jalankan cell OCR dulu)")
        return fused, stats, dropped
    engine = get_engine()
    src_vid = resolve_video_path(vid_path)
    w, h = _frame_shape(src_vid)
    nbytes = w * h * 3
    rfps = 1.0 / max(0.05, float(RESCAN_STEP))
    dialog_with_bbox = [
        x for x in fused
        if (x.get("track") or "dialog") == "dialog" and x.get("bbox")
    ]
    db_lo = db_hi = None
    if dialog_with_bbox and callable(globals().get("detect_dialog_band")):
        db_lo, db_hi, _ = detect_dialog_band(dialog_with_bbox, globals().get("DIALOG_BAND", None))
    elif isinstance(globals().get("DIALOG_BAND"), (tuple, list)) and len(globals().get("DIALOG_BAND")) >= 2:
        db_lo, db_hi = float(DIALOG_BAND[0]), float(DIALOG_BAND[1])
    sec_segs = [x for x in fused if (x.get("track") or "dialog") == "secondary"]
    cleaner = globals().get("clean_dialog_ocr_text")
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
        span = max(float(RESCAN_STEP), t1 - t0)
        found = {}
        global UPSCALE
        _old_up = globals().get("UPSCALE", 1)
        cmd = ["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-t", f"{span:.3f}",
               "-i", src_vid, "-vf", f"fps={rfps:.4f}", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "pipe:1"]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            UPSCALE = RESCAN_UPSCALE
            while True:
                raw = p.stdout.read(nbytes)
                if len(raw) < nbytes:
                    break
                frame = np.frombuffer(raw, np.uint8).reshape(h, w, 3)
                arr, _w, _h, cw, ch, gate = load_crop(frame)[:6]
                if not gate:
                    continue
                txt, box = ocr_batch(engine, [(arr, cw, ch)])[0]
                if txt and box:
                    bh = float(box[3]) - float(box[1])
                    if bh > 0.14:
                        continue
                    if db_lo is not None and db_hi is not None:
                        yc = (float(box[1]) + float(box[3])) / 2.0
                        if not (db_lo <= yc <= db_hi):
                            continue
                    if callable(cleaner):
                        txt = cleaner(txt)
                    if not txt:
                        continue
                    found.setdefault(txt, []).append(box)
        finally:
            UPSCALE = _old_up
            p.stdout.close()
            p.wait()
        if not found:
            dropped.append({"start": round(float(s["start"]), 3),
                            "end": round(float(s["end"]), 3),
                            "text_zh": s.get("text_zh", ""),
                            "reason": "asr_rescan_failed"})
            stats["still_missing"] += 1
            stats["dropped"] += 1
            continue
        best = max(found.items(), key=lambda kv: len(kv[1]))[0]
        if any(
            _overlap(float(s["start"]), float(s["end"]), float(sec["start"]), float(sec["end"])) > 0
            and zh_match_score(best, sec.get("text_zh", "")) >= 0.7
            for sec in sec_segs
        ):
            stats["dropped"] += 1
            continue
        out.append({**s, "text_zh": best, "bbox": _merge_boxes(found[best]),
                    "source": "ocr-rescan", "conflict": False})
        stats["recovered"] += 1
    out.sort(key=lambda s: (float(s["start"]), float(s["end"])))
    return out, stats, dropped


def drop_repeat_asr(segs):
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
            out.append(segs[i])
            dropped += run - 1
        else:
            out.extend(segs[i:j])
        i = j
    return out, dropped


_whisper_model = None


def _transcribe_episode_asr(vid_path, stem, dur, tag="", bar=None):
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = _get_model()
    model = _whisper_model
    src_vid = resolve_video_path(vid_path)
    wav_path = os.path.join(scratch_dir("audio"), stem + ".wav")
    _extract_audio(src_vid, wav_path)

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
                                f"{len(whisper_segs)} segmen ASR maks {_max_asr:.1f}s", refresh=False)
    whisper_segs.sort(key=lambda x: float(x["start"]))
    whisper_segs, _n_rep = drop_repeat_asr(whisper_segs)
    if _n_rep:
        dlog(f"[whisper] {tag}{stem}: {_n_rep} segmen ASR berulang "
             f"(>={DROP_REPEAT_ASR}x) dibuang")
    return whisper_segs, fp


def whisper_episode(vid_path, i=None, total=None, bar=None):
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
                bar.set_postfix_str(f"{stem} skip", refresh=False)
            return False
        with open(ep_json, encoding="utf-8") as f:
            payload = json.load(f)
        if payload.get("whisper_applied") and payload.get("whisper_fingerprint") == _whisper_fingerprint():
            dlog(f"[whisper] {tag}{stem}: skip (fusi sudah ada)")
            if bar is not None:
                bar.set_postfix_str(f"{stem} skip", refresh=False)
            return False
        ocr_segs = payload.get("segments", [])
        dlog(f"[whisper] {tag}{stem} | {dur:.1f}s {len(ocr_segs)} segmen OCR")
        if bar is not None:
            bar.set_postfix_str(f"{stem} {dur:.0f}s {len(ocr_segs)} segmen", refresh=False)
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
                            f"asr-only {stats['whisper_only']}", refresh=False)
    return True


videos = list_episode_videos(EPISODES_DIR, MAX_EPISODES)
if globals().get("WHISPER_ENABLED", False):
    dlog(f"[whisper] {len(videos)} episode (maks {MAX_EPISODES}) | model {WHISPER_MODEL}")

    _t_wh0 = time.time()
    _st_ref = globals().get("STAGE_TIMES") if isinstance(globals().get("STAGE_TIMES"), dict) else None
    _fusi0 = float(_st_ref.get("fusi", 0.0)) if _st_ref is not None else 0.0
    _rs0 = float(_st_ref.get("rescan", 0.0)) if _st_ref is not None else 0.0
    _n_wh_proc = 0
    _n_wh_skip = 0
    _wh_bar = tqdm(videos, desc="[whisper]", total=len(videos), mininterval=1.0)
    for i, vid_path in enumerate(_wh_bar, 1):
        _wh_bar.set_postfix_str(os.path.basename(vid_path), refresh=False)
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
elif globals().get("ENABLE_FUNASR_VERIFY", False):
    _n_fa_proc = 0
    _n_fa_skip = 0
    _tot_ver = 0
    _tot_gap = 0
    _t_fa0 = time.time()
    _fa_ver = globals().get("FUNASR_VERSION", "paraformer-zh-v2")
    _fa_pending = []
    for vid_path in videos:
        stem = os.path.splitext(os.path.basename(vid_path))[0]
        ep_json = os.path.join(PER_EP_DIR, f"{stem}_ocr.json")
        if not os.path.exists(ep_json):
            _n_fa_skip += 1
            continue
        with open(ep_json, encoding="utf-8") as f:
            payload = json.load(f)
        if payload.get("funasr_applied") and payload.get("funasr_version") == _fa_ver:
            _n_fa_skip += 1
            continue
        _fa_pending.append((vid_path, stem, ep_json, payload))

    if not _fa_pending:
        _dt_fa = time.time() - _t_fa0
        if isinstance(globals().get("STAGE_TIMES"), dict):
            STAGE_TIMES["whisper"] = float(STAGE_TIMES.get("whisper", 0.0)) + _dt_fa
        print(
            f"[funasr] selesai: 0 diverifikasi (koreksi=0, celah=0), "
            f"{_n_fa_skip} dilewati, {_dt_fa:.1f} dtk",
            flush=True,
        )
    else:
        _funasr_ready = True
        try:
            import gc
            globals()["_engine"] = None
            globals()["_CALIB_ENGINE"] = None
            globals()["_CALIB_ENGINE_KEY"] = None
            gc.collect()
            _get_funasr_model()
        except Exception as _fa_err:
            _funasr_ready = False
            _msg = f"[funasr] PERINGATAN: gagal memuat FunASR ({_fa_err}) — lanjut mode OCR murni"
            dlog(_msg)
            print(_msg, flush=True)

        if _funasr_ready:
            import concurrent.futures as _cf
            _audio_dir = scratch_dir("audio") if callable(globals().get("scratch_dir")) else None
            _ext_wav = globals().get("_extract_wav_16k")
            _use_prefetch = bool(_audio_dir and callable(_ext_wav) and len(_fa_pending) >= 2)

            def _prefetch_one(vp_raw, st_name):
                try:
                    dst_w = os.path.join(_audio_dir, f"{st_name}_funasr.wav")
                    _ext_wav(resolve_video_path(vp_raw), dst_w)
                    return dst_w
                except Exception:
                    return None

            _wav_ex = _cf.ThreadPoolExecutor(max_workers=2) if _use_prefetch else None
            _wav_futs = {}
            try:
                if _wav_ex is not None:
                    for _k in range(min(2, len(_fa_pending))):
                        _wav_futs[_k] = _wav_ex.submit(_prefetch_one, _fa_pending[_k][0], _fa_pending[_k][1])
                _fa_bar = tqdm(_fa_pending, desc="[funasr]", total=len(_fa_pending), mininterval=1.0)
                for _idx_fa, (vid_path, stem, ep_json, payload) in enumerate(_fa_bar):
                    if _wav_ex is not None and (_idx_fa + 2) < len(_fa_pending):
                        _n_k = _idx_fa + 2
                        _wav_futs[_n_k] = _wav_ex.submit(_prefetch_one, _fa_pending[_n_k][0], _fa_pending[_n_k][1])
                    _prefetched_wav = None
                    _pf_fut = _wav_futs.pop(_idx_fa, None)
                    if _pf_fut is not None:
                        _prefetched_wav = _pf_fut.result()

                    dur = float(payload.get("duration") or probe(vid_path)[0])
                    segs_ocr = (
                        [dict(s) for s in payload["segments_ocr"]]
                        if isinstance(payload.get("segments_ocr"), list)
                        else [dict(s) for s in payload.get("segments", []) if s.get("source") != "funasr-gap"]
                    )
                    try:
                        asr_segs = transcribe_episode_funasr_full(
                            resolve_video_path(vid_path),
                            dur,
                            drama_context=globals().get("DRAMA_CONTEXT"),
                            wav_dir=_audio_dir if _use_prefetch else None,
                            log_fn=dlog,
                        )
                        hyb_segs, _fastats = verify_episode_funasr_with_asr(
                            segs_ocr,
                            dur,
                            asr_segs,
                            strict_gaps=True,
                            log_fn=dlog,
                        )
                    except Exception as _ep_err:
                        _wmsg = f"[funasr] {stem}: gagal ({_ep_err}), lanjut OCR apa adanya"
                        dlog(_wmsg)
                        print(_wmsg, flush=True)
                        _n_fa_skip += 1
                        continue
                    finally:
                        if _prefetched_wav and os.path.exists(_prefetched_wav):
                            try:
                                os.remove(_prefetched_wav)
                            except OSError:
                                pass
                    payload["segments_ocr"] = segs_ocr
                    payload["segments_hybrid"] = hyb_segs
                    payload["segments_asr"] = asr_segs
                    payload["segments"] = segs_ocr
                    payload["funasr_applied"] = True
                    payload["funasr_version"] = _fa_ver
                    write_json_atomic(ep_json, payload)
                    write_srt(segs_ocr, os.path.join(PER_EP_DIR, f"{stem}_zh.srt"), "text_zh")
                    _tot_ver += int((_fastats or {}).get("verified", 0))
                    _tot_gap += int((_fastats or {}).get("filled_gaps", 0))
                    _n_fa_proc += 1
            finally:
                if _wav_ex is not None:
                    _wav_ex.shutdown(wait=True)
                    for _rem_fut in _wav_futs.values():
                        try:
                            _rp = _rem_fut.result()
                            if _rp and os.path.exists(_rp):
                                os.remove(_rp)
                        except Exception:
                            pass
            _dt_fa = time.time() - _t_fa0
            if isinstance(globals().get("STAGE_TIMES"), dict):
                STAGE_TIMES["whisper"] = float(STAGE_TIMES.get("whisper", 0.0)) + _dt_fa
            print(
                f"[funasr] selesai: {_n_fa_proc} diverifikasi (koreksi={_tot_ver}, celah={_tot_gap}), "
                f"{_n_fa_skip} dilewati, {_dt_fa:.1f} dtk",
                flush=True,
            )
else:
    dlog("[whisper] dilewati (V3 pure OCR: WHISPER_ENABLED=False, ENABLE_FUNASR_VERIFY=False)")
    print("[whisper] dilewati (mode V3 OCR murni)", flush=True)
