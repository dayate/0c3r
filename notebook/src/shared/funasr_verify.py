from difflib import SequenceMatcher
import contextlib
import io
import logging
import os
import re
import subprocess
import sys
import warnings
import wave

FUNASR_VERSION = "paraformer-zh-v6"

_CJK_FUNASR_RE = re.compile(r"[\u4e00-\u9fff]")
_PUNCT_SPLIT_RE = re.compile(r"[。！？；，、…]")
_EDGE_PUNCT_RE = re.compile(r"^[\s，。！？；：、…,.!?;:\"'“”‘’（）()【】\[\]—\-]+|[\s，。！？；：、…,.!?;:\"'“”‘’（）()【】\[\]—\-]+$")
_ALIGN_SKIP_RE = re.compile(r"[\s，。！？；：、…,.!?;:\"'“”‘’（）()【】\[\]—\-]")
_REPETITIVE_SFX_RE = re.compile(r"([啦啊哦呵哈嘎嗯哼呜哒哎呀哇嘿哟])\1{2,}")
_PHRASE_REPEAT_RE = re.compile(r"([\u4e00-\u9fff]{2,6})\1{3,}")
_FILLER_CHARS = frozenset("啦啊哦呵哈嘎嗯哼呜哒哎呀哇嘿哟喂噢呃")
_WEAK_SHORT_CHARS = frozenset("我你他她它这那谁哪啥的了着过吧呢嘛啊呀嗯哦哈哼一二")
_COMMON_SINGLE_DIALOG = frozenset({
    "对", "好", "行", "是", "不", "滚", "走", "来", "快", "慢",
    "别", "等", "救", "停", "看", "听", "吃", "喝", "睡", "醒",
    "懂", "会", "能", "要", "敢", "怕", "爱", "恨", "死", "活",
    "错", "假", "真",
})
_FUNASR_MODEL = None
_FUNASR_VAD_MODEL = None
_FUNASR_FA_MODEL = None


def build_funasr_hotwords(drama_context):
    ctx = drama_context if isinstance(drama_context, dict) else {}
    seen = set()
    words = []

    def _add(raw):
        w = str(raw or "").strip()
        if not w or w in seen or len(w) > 10 or not _CJK_FUNASR_RE.search(w):
            return
        seen.add(w)
        words.append(w)

    for k in (ctx.get("names") or {}):
        _add(k)
    for k in (ctx.get("terms") or {}):
        _add(k)
    for c in (ctx.get("characters") or ()):
        if isinstance(c, dict):
            _add(c.get("zh"))
    return " ".join(words)


def _detect_funasr_device():
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass
    return "cpu"


def _load_funasr_model_quiet(factory_fn, label):
    if not (os.environ.get("SUBA_CLI_MODE") == "1" and os.environ.get("SUBA_VERBOSE") != "1"):
        return factory_fn()
    print(f"  [funasr] memuat model {label}...", flush=True)
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    logger_names = ("", "funasr", "modelscope", "huggingface_hub", "urllib3")
    saved_levels = {}
    for name in logger_names:
        lg = logging.getLogger(name)
        saved_levels[name] = lg.level
        lg.setLevel(logging.ERROR)
    buf = io.StringIO()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                return factory_fn()
    except Exception:
        tail = [ln for ln in buf.getvalue().splitlines() if ln.strip()][-15:]
        if tail:
            print("\n".join(tail), file=sys.stderr, flush=True)
        raise
    finally:
        for name, lvl in saved_levels.items():
            logging.getLogger(name).setLevel(lvl)


def _get_vad_model():
    global _FUNASR_VAD_MODEL
    if _FUNASR_VAD_MODEL is None:
        if os.environ.get("SUBA_CLI_MODE") == "1" and os.environ.get("SUBA_VERBOSE") != "1":
            warnings.filterwarnings("ignore", category=SyntaxWarning)
        from funasr import AutoModel
        device = _detect_funasr_device()

        def _build():
            for kwargs in (
                {"model": "funasr/fsmn-vad", "hub": "hf", "device": device, "disable_update": True},
                {"model": "fsmn-vad", "device": device, "disable_update": True},
            ):
                try:
                    return AutoModel(**kwargs)
                except Exception:
                    continue
            return None

        _FUNASR_VAD_MODEL = _load_funasr_model_quiet(_build, "fsmn-vad")
    return _FUNASR_VAD_MODEL


def _get_fa_model():
    global _FUNASR_FA_MODEL
    if _FUNASR_FA_MODEL is None:
        if os.environ.get("SUBA_CLI_MODE") == "1" and os.environ.get("SUBA_VERBOSE") != "1":
            warnings.filterwarnings("ignore", category=SyntaxWarning)
        from funasr import AutoModel
        device = _detect_funasr_device()

        def _build():
            for kwargs in (
                {"model": "funasr/fa-zh", "hub": "hf", "device": device, "disable_update": True},
                {"model": "fa-zh", "device": device, "disable_update": True},
            ):
                try:
                    return AutoModel(**kwargs)
                except Exception:
                    continue
            return None

        _FUNASR_FA_MODEL = _load_funasr_model_quiet(_build, "fa-zh")
    return _FUNASR_FA_MODEL


def _align_funasr_timestamps(fa_model, wav_path, text, txt_path):
    if fa_model is None:
        return None
    plain = _ALIGN_SKIP_RE.sub("", str(text or "")).strip()
    if not plain:
        return None
    try:
        os.makedirs(os.path.dirname(os.path.abspath(txt_path)), exist_ok=True)
        with open(txt_path, "w", encoding="utf-8") as fh:
            fh.write(f"{plain}\n")
        try:
            res = fa_model.generate(input=(wav_path, txt_path), data_type=("sound", "text"), disable_pbar=True)
        except TypeError:
            res = fa_model.generate(input=(wav_path, txt_path), data_type=("sound", "text"))
        items = res if isinstance(res, list) else [res]
        for item in items:
            if isinstance(item, dict) and item.get("timestamp"):
                return item.get("timestamp")
    except Exception:
        return None
    return None


def _get_funasr_model():
    global _FUNASR_MODEL
    if _FUNASR_MODEL is None:
        if os.environ.get("SUBA_CLI_MODE") == "1" and os.environ.get("SUBA_VERBOSE") != "1":
            warnings.filterwarnings("ignore", category=SyntaxWarning)
        from funasr import AutoModel
        device = _detect_funasr_device()
        candidates = (
            {"model": "funasr/paraformer-zh", "hub": "hf", "punc_model": "funasr/ct-punc"},
            {"model": "paraformer-zh", "punc_model": "ct-punc"},
        )

        def _build():
            last_err = None
            for cfg in candidates:
                try:
                    return AutoModel(**cfg, device=device, disable_update=True)
                except Exception as exc:
                    last_err = exc
            if last_err is not None:
                raise last_err
            return None

        _FUNASR_MODEL = _load_funasr_model_quiet(_build, "paraformer-zh")
    return _FUNASR_MODEL


def _extract_wav_16k(vid_path, wav_path):
    if os.path.exists(wav_path):
        return wav_path
    os.makedirs(os.path.dirname(os.path.abspath(wav_path)), exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", vid_path, "-vn", "-ac", "1", "-ar", "16000", wav_path],
        check=True,
        capture_output=True,
    )
    return wav_path


def _read_wav_pcm(wav_path):
    with wave.open(wav_path, "rb") as wf:
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        nc = wf.getnchannels()
        pcm = wf.readframes(wf.getnframes())
    return pcm, sr, sw, nc


def _write_wav_slice(dst_path, pcm_bytes, sr, sw, nc, start_s, end_s):
    frame_bytes = int(sw) * int(nc)
    total_frames = len(pcm_bytes) // frame_bytes
    i0 = max(0, min(total_frames, int(round(float(start_s) * sr))))
    i1 = max(i0, min(total_frames, int(round(float(end_s) * sr))))
    if i1 <= i0:
        return False
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    with wave.open(dst_path, "wb") as wf:
        wf.setnchannels(nc)
        wf.setsampwidth(sw)
        wf.setframerate(sr)
        wf.writeframes(pcm_bytes[i0 * frame_bytes:i1 * frame_bytes])
    return True


def _generate_funasr(model, wav_path, hotwords):
    for extra in (
        {"sentence_timestamp": True, "disable_pbar": True},
        {"disable_pbar": True},
        {},
    ):
        try:
            return model.generate(input=wav_path, batch_size_s=300, hotword=hotwords, **extra)
        except TypeError:
            continue
    return model.generate(input=wav_path, batch_size_s=300, hotword=hotwords)


def _clean_asr_text(txt):
    s = re.sub(r"\s+", " ", str(txt or "")).strip()
    return _EDGE_PUNCT_RE.sub("", s).strip()


def _cjk_count(txt):
    return len(_CJK_FUNASR_RE.findall(str(txt or "")))


def _is_valid_asr_segment(txt, dur_s, for_gap=False):
    dur = float(dur_s or 0.0)
    if dur < 0.35:
        return False
    cleaned = _clean_asr_text(txt)
    if not cleaned:
        return False
    cjk_chars = _CJK_FUNASR_RE.findall(cleaned)
    n_cjk = len(cjk_chars)
    if n_cjk == 0:
        return False
    if n_cjk == 1:
        if for_gap:
            return False
        return cleaned in _COMMON_SINGLE_DIALOG
    non_filler = [ch for ch in cjk_chars if ch not in _FILLER_CHARS]
    if not non_filler:
        return False
    if n_cjk <= 3 and len(set(cjk_chars)) == 1:
        return False
    if n_cjk <= 2 and all(ch in (_WEAK_SHORT_CHARS | _FILLER_CHARS) for ch in cjk_chars):
        return False
    if _REPETITIVE_SFX_RE.search(cleaned) and len(non_filler) < 3:
        return False
    if _PHRASE_REPEAT_RE.search("".join(cjk_chars)):
        return False
    if for_gap and n_cjk <= 2 and (dur < 0.55 or dur > 2.5):
        return False
    return True


def _is_adjacent_ocr_duplicate(txt, start_s, end_s, ocr_segs, window_s=0.6):
    cand_cjk = "".join(_CJK_FUNASR_RE.findall(str(txt or "")))
    if not cand_cjk:
        return False
    for s in ocr_segs:
        s0, s1 = float(s.get("start", 0.0)), float(s.get("end", 0.0))
        if s1 < float(start_s) - float(window_s) or s0 > float(end_s) + float(window_s):
            continue
        ocr_cjk = "".join(_CJK_FUNASR_RE.findall(str(s.get("text_zh") or "")))
        if not ocr_cjk:
            continue
        if len(cand_cjk) >= 3 and (cand_cjk in ocr_cjk or ocr_cjk in cand_cjk):
            return True
        if SequenceMatcher(None, cand_cjk, ocr_cjk).ratio() >= 0.65:
            return True
    return False


def _split_long_sentence(text, start_s, end_s, max_chars=20):
    """Split a long sentence without per-token timestamps using punctuation and proportional time."""
    raw = str(text or "").strip()
    if not raw or end_s <= start_s:
        return []
    cjk_n = _cjk_count(raw)
    if cjk_n <= max_chars:
        cleaned = _clean_asr_text(raw)
        if not cleaned:
            return []
        max_reasonable = max(1.8, min(6.0, cjk_n * 0.45 + 0.8)) if cjk_n > 0 else float(end_s - start_s)
        en_clamped = min(float(end_s), float(start_s) + max_reasonable) if cjk_n <= 6 else float(end_s)
        return [{"start": round(start_s, 3), "end": round(en_clamped, 3), "text": cleaned}]

    clauses = []
    cur = []
    for ch in raw:
        cur.append(ch)
        if _PUNCT_SPLIT_RE.match(ch):
            piece = _clean_asr_text("".join(cur))
            if piece:
                clauses.append(piece)
            cur = []
    if cur:
        piece = _clean_asr_text("".join(cur))
        if piece:
            clauses.append(piece)
    if not clauses:
        return []

    packed = []
    buf = ""
    for cl in clauses:
        if buf and (_cjk_count(buf) + _cjk_count(cl)) <= max_chars:
            buf = f"{buf} {cl}"
        else:
            if buf:
                packed.append(buf)
            if _cjk_count(cl) > max_chars:
                sub = []
                for ch in cl:
                    sub.append(ch)
                    if _cjk_count("".join(sub)) >= max_chars:
                        packed.append("".join(sub).strip())
                        sub = []
                buf = "".join(sub).strip()
            else:
                buf = cl
    if buf:
        packed.append(buf)

    weights = [max(1, len(p)) for p in packed]
    total_w = float(sum(weights))
    span = float(end_s - start_s)
    out = []
    t_cur = float(start_s)
    for idx, (p, w) in enumerate(zip(packed, weights)):
        t_next = float(end_s) if idx == len(packed) - 1 else t_cur + span * (w / total_w)
        out.append({"start": round(t_cur, 3), "end": round(t_next, 3), "text": p})
        t_cur = t_next
    return out


def _split_timed_tokens(text, timestamps, max_chars=20, pause_split_s=0.6):
    """Split text + FunASR millisecond timestamps into short readable segments."""
    raw = str(text or "").strip()
    if not raw or not timestamps:
        return []

    tokens = []
    for ch in raw:
        if _ALIGN_SKIP_RE.match(ch):
            if tokens and _PUNCT_SPLIT_RE.match(ch):
                tokens[-1]["punct_after"] = True
            continue
        tokens.append({"ch": ch, "punct_after": False})

    if not tokens:
        return []
    n_pair = min(len(tokens), len(timestamps))
    pairs = []
    for i in range(n_pair):
        ts = timestamps[i]
        if not isinstance(ts, (list, tuple)) or len(ts) < 2:
            continue
        st_s = float(ts[0]) / 1000.0
        en_s = float(ts[1]) / 1000.0
        pairs.append((tokens[i]["ch"], st_s, en_s, tokens[i]["punct_after"]))
    if not pairs:
        return []

    out = []
    buf_chars = []
    seg_start = pairs[0][1]
    prev_end = pairs[0][2]

    for idx, (ch, st_s, en_s, punct_after) in enumerate(pairs):
        if buf_chars and (st_s - prev_end) >= float(pause_split_s):
            txt = _clean_asr_text("".join(buf_chars))
            if txt:
                out.append({"start": round(seg_start, 3), "end": round(prev_end, 3), "text": txt})
            buf_chars = []
            seg_start = st_s

        if not buf_chars:
            seg_start = st_s
        buf_chars.append(ch)
        prev_end = max(prev_end, en_s)

        if punct_after or _cjk_count("".join(buf_chars)) >= int(max_chars):
            txt = _clean_asr_text("".join(buf_chars))
            if txt:
                out.append({"start": round(seg_start, 3), "end": round(prev_end, 3), "text": txt})
            buf_chars = []
            if idx + 1 < len(pairs):
                seg_start = pairs[idx + 1][1]

    if buf_chars:
        txt = _clean_asr_text("".join(buf_chars))
        if txt:
            out.append({"start": round(seg_start, 3), "end": round(prev_end, 3), "text": txt})
    return out


def _parse_funasr_result(res, max_chars=20, pause_split_s=0.45, clip_dur=None):
    segs = []
    items = res if isinstance(res, list) else [res]
    for item in items:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        sent_info = item.get("sentence_info") or []
        if sent_info:
            for s in sent_info:
                st_txt = str(s.get("text") or "").strip()
                if not st_txt:
                    continue
                s_ts = s.get("timestamp") or []
                if s_ts and len(s_ts) >= 1:
                    parsed_toks = _split_timed_tokens(st_txt, s_ts, max_chars=max_chars, pause_split_s=pause_split_s)
                    if parsed_toks:
                        segs.extend(parsed_toks)
                        continue
                st_s = float(s.get("start", 0.0)) / 1000.0
                en_s = float(s.get("end", 0.0)) / 1000.0
                segs.extend(_split_long_sentence(st_txt, st_s, en_s, max_chars=max_chars))
            continue
        ts = item.get("timestamp") or []
        if ts and isinstance(ts[0], (list, tuple)) and len(ts[0]) >= 2:
            parsed_toks = _split_timed_tokens(text, ts, max_chars=max_chars, pause_split_s=pause_split_s)
            if parsed_toks:
                segs.extend(parsed_toks)
                continue
            st = float(ts[0][0]) / 1000.0
            en = float(ts[-1][1]) / 1000.0
            segs.extend(_split_long_sentence(text, st, en, max_chars=max_chars))
        elif clip_dur and float(clip_dur) >= 0.35:
            segs.extend(_split_long_sentence(text, 0.0, float(clip_dur), max_chars=max_chars))
    return segs


def _compute_ocr_gaps(segs, dur, gap_thresh):
    dialog_segs = sorted(
        [s for s in segs if (s.get("track") or "dialog") == "dialog"],
        key=lambda x: (float(x.get("start", 0.0)), float(x.get("end", 0.0))),
    )
    gaps = []
    cur = 0.0
    for s in dialog_segs:
        st = float(s.get("start", 0.0))
        if st - cur >= float(gap_thresh):
            gaps.append((cur, st))
        cur = max(cur, float(s.get("end", 0.0)))
    if float(dur or 0.0) - cur >= float(gap_thresh):
        gaps.append((cur, float(dur)))
    return gaps


def _trim_adjacent_overlaps(out):
    out.sort(key=lambda x: (float(x.get("start", 0.0)), float(x.get("end", 0.0))))
    for i in range(len(out) - 1):
        if float(out[i]["end"]) > float(out[i + 1]["start"]) - 0.04:
            new_end = round(float(out[i + 1]["start"]) - 0.04, 3)
            if new_end > float(out[i]["start"]):
                out[i]["end"] = new_end
    return out


def _extract_vad_speech_intervals(vad_model, slice_path, clip_dur,
                                  pad_s=0.06, merge_gap_s=0.25, min_dur_s=0.30):
    dur = float(clip_dur or 0.0)
    if dur <= 0.0:
        return []
    if vad_model is None:
        return [(0.0, dur)]
    try:
        try:
            res = vad_model.generate(input=slice_path, disable_pbar=True)
        except TypeError:
            res = vad_model.generate(input=slice_path)
    except Exception:
        return [(0.0, dur)]

    raw_pairs = []
    items = res if isinstance(res, list) else [res]
    for item in items:
        if not isinstance(item, dict):
            continue
        vals = item.get("value")
        if not vals:
            continue
        for pair in vals:
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                st = max(0.0, min(dur, float(pair[0]) / 1000.0))
                en = max(st, min(dur, float(pair[1]) / 1000.0))
                if en > st:
                    raw_pairs.append((st, en))

    if not raw_pairs:
        return []

    raw_pairs.sort()
    merged = [raw_pairs[0]]
    for st, en in raw_pairs[1:]:
        prev_st, prev_en = merged[-1]
        if st - prev_en < float(merge_gap_s):
            merged[-1] = (prev_st, max(prev_en, en))
        else:
            merged.append((st, en))

    out = []
    for st, en in merged:
        p0 = max(0.0, st - float(pad_s))
        p1 = min(dur, en + float(pad_s))
        if p1 - p0 >= float(min_dur_s):
            out.append((round(p0, 3), round(p1, 3)))
    return out


def transcribe_episode_funasr_full(vid_path, dur=0.0, drama_context=None,
                                   asr_fn=None, vad_fn=None, wav_dir=None,
                                   log_fn=None, max_chars=20):
    """Run FunASR once over the entire episode audio and return clean ASR-only segments."""
    _log = log_fn or globals().get("dlog") or (lambda _m: None)
    hotwords = build_funasr_hotwords(drama_context)

    if callable(asr_fn):
        raw_segs = asr_fn(vid_path, hotwords=hotwords) or []
        out_asr = []
        for a in raw_segs:
            st = float(a.get("start", 0.0))
            en = float(a.get("end", 0.0))
            txt = _clean_asr_text(a.get("text") if a.get("text") is not None else a.get("text_zh"))
            if not txt or not _CJK_FUNASR_RE.search(txt):
                continue
            if not _is_valid_asr_segment(txt, en - st, for_gap=False):
                continue
            out_asr.append({
                "start": round(st, 3),
                "end": round(en, 3),
                "text_zh": txt,
                "bbox": None,
                "track": "dialog",
                "source": "funasr-asr",
            })
        return _trim_adjacent_overlaps(out_asr)

    stem = os.path.splitext(os.path.basename(vid_path))[0]
    base_dir = wav_dir or (globals().get("scratch_dir")("audio") if callable(globals().get("scratch_dir")) else os.path.dirname(vid_path))
    wav_path = os.path.join(base_dir, f"{stem}_funasr.wav")
    sub_slice_path = os.path.join(base_dir, f"{stem}_funasr_subslice.wav")
    fa_txt_path = os.path.join(base_dir, f"{stem}_funasr_fa.txt")
    created_wav = not os.path.exists(wav_path)
    out_asr = []
    _extract_wav_16k(vid_path, wav_path)
    try:
        pcm_bytes, sr, sw, nc = _read_wav_pcm(wav_path)
        ep_dur = float(dur or 0.0) or (len(pcm_bytes) / float(sr * sw * nc))
        model = _get_funasr_model()
        try:
            vad_model = _get_vad_model()
        except Exception:
            vad_model = None
        try:
            fa_model = _get_fa_model()
        except Exception:
            fa_model = None

        intervals = (
            vad_fn(wav_path, ep_dur)
            if callable(vad_fn)
            else _extract_vad_speech_intervals(vad_model, wav_path, ep_dur)
        )
        for v0, v1 in intervals:
            sub_c0 = max(0.0, min(ep_dur, float(v0)))
            sub_c1 = max(sub_c0, min(ep_dur, float(v1)))
            if sub_c1 - sub_c0 < 0.30:
                continue
            if not _write_wav_slice(sub_slice_path, pcm_bytes, sr, sw, nc, sub_c0, sub_c1):
                continue
            res = _generate_funasr(model, sub_slice_path, hotwords)
            for item in (res if isinstance(res, list) else [res]):
                if isinstance(item, dict) and item.get("text") and not item.get("sentence_info") and not item.get("timestamp"):
                    fa_ts = _align_funasr_timestamps(fa_model, sub_slice_path, item["text"], fa_txt_path)
                    if fa_ts:
                        item["timestamp"] = fa_ts
            parsed = _parse_funasr_result(res, max_chars=max_chars, pause_split_s=0.45, clip_dur=sub_c1 - sub_c0)
            for p in parsed:
                st_f = max(sub_c0, min(sub_c1, sub_c0 + float(p["start"])))
                en_f = max(st_f, min(sub_c1, sub_c0 + float(p["end"])))
                txt = _clean_asr_text(p.get("text"))
                if not _is_valid_asr_segment(txt, en_f - st_f, for_gap=False):
                    continue
                out_asr.append({
                    "start": round(st_f, 3),
                    "end": round(en_f, 3),
                    "text_zh": txt,
                    "bbox": None,
                    "track": "dialog",
                    "source": "funasr-asr",
                })
    finally:
        for p_rm in (fa_txt_path, sub_slice_path, wav_path if created_wav else None):
            if p_rm and os.path.exists(p_rm):
                try:
                    os.remove(p_rm)
                except OSError:
                    pass

    _trim_adjacent_overlaps(out_asr)
    if out_asr:
        _log(f"[funasr-full] {stem}: {len(out_asr)} segmen ASR")
    return out_asr


def verify_episode_funasr_with_asr(segs_ocr, dur, asr_segs,
                                   conf_thresh=0.75, gap_thresh=1.0,
                                   strict_gaps=True, log_fn=None):
    """Build hybrid OCR+ASR segments from immutable OCR segments and precomputed ASR segments."""
    _log = log_fn or globals().get("dlog") or (lambda _m: None)
    out = [dict(s) for s in (segs_ocr or ())]
    ocr_snapshot = [dict(s) for s in (segs_ocr or ())]
    verified = 0
    filled_gaps = 0
    eff_gap_thresh = max(float(gap_thresh), 1.2) if strict_gaps else float(gap_thresh)

    norm_asr = []
    for a in (asr_segs or ()):
        txt = _clean_asr_text(a.get("text") if a.get("text") is not None else a.get("text_zh"))
        if not txt:
            continue
        norm_asr.append({
            "start": float(a.get("start", 0.0)),
            "end": float(a.get("end", 0.0)),
            "text": txt,
        })
    if not norm_asr:
        return out, {"verified": 0, "filled_gaps": 0}

    for s in out:
        conf = float(s.get("conf", 1.0))
        if conf >= float(conf_thresh):
            continue
        s0, s1 = float(s.get("start", 0.0)), float(s.get("end", 0.0))
        ocr_dur = max(0.2, s1 - s0)
        ov = [a for a in norm_asr if min(s1, a["end"]) - max(s0, a["start"]) > 0.1]
        if not ov:
            continue
        ov_total = sum(min(s1, a["end"]) - max(s0, a["start"]) for a in ov)
        if ov_total < 0.45 * ocr_dur:
            continue
        cand = " ".join(a["text"] for a in ov if a["text"])
        if not cand or not _CJK_FUNASR_RE.search(cand):
            continue
        ocr_cjk = _cjk_count(s.get("text_zh"))
        cand_cjk = _cjk_count(cand)
        if ocr_cjk > 0 and not (0.4 <= (cand_cjk / float(ocr_cjk)) <= 2.5):
            continue
        if cand != s.get("text_zh"):
            s["text_zh"] = cand
            s["source"] = "funasr-verify"
            verified += 1

    gaps = _compute_ocr_gaps(out, dur, eff_gap_thresh)
    for a in norm_asr:
        a0, a1 = a["start"], a["end"]
        a_dur = max(0.35, a1 - a0)
        txt = a["text"]
        if not _CJK_FUNASR_RE.search(txt):
            continue
        best_gap = None
        best_ov = 0.0
        for g0, g1 in gaps:
            left_b = g0 + 0.04 if g0 > 0.0 else g0
            right_b = g1 - 0.04 if (float(dur or 0.0) <= 0.0 or g1 < float(dur)) else g1
            ov = min(right_b, a1) - max(left_b, a0)
            if ov > best_ov:
                best_ov = ov
                best_gap = (max(left_b, a0), min(right_b, a1))
        if not best_gap or best_ov < 0.5 * a_dur:
            continue
        st_f, en_f = best_gap
        seg_dur = en_f - st_f
        if strict_gaps:
            if seg_dur < 0.45:
                continue
            if _cjk_count(txt) < 3:
                continue
        if not _is_valid_asr_segment(txt, seg_dur, for_gap=True):
            continue
        if _is_adjacent_ocr_duplicate(txt, st_f, en_f, ocr_snapshot):
            continue
        out.append({
            "start": round(st_f, 3),
            "end": round(en_f, 3),
            "text_zh": txt,
            "bbox": None,
            "track": "dialog",
            "source": "funasr-gap",
        })
        filled_gaps += 1

    _trim_adjacent_overlaps(out)
    if verified or filled_gaps:
        _log(f"[funasr] verifikasi={verified}, isi_celah={filled_gaps}")
    return out, {"verified": verified, "filled_gaps": filled_gaps}


def verify_episode_funasr(vid_path, segs, dur, drama_context=None,
                          conf_thresh=0.75, gap_thresh=1.0,
                          asr_fn=None, vad_fn=None, wav_dir=None, log_fn=None,
                          max_chars=20, strict_gaps=False):
    _log = log_fn or globals().get("dlog") or (lambda _m: None)
    hotwords = build_funasr_hotwords(drama_context)
    out = [dict(s) for s in segs]
    ocr_snapshot = list(out)
    verified = 0
    filled_gaps = 0

    if callable(asr_fn):
        asr_segs = asr_fn(vid_path, hotwords=hotwords) or []
        return verify_episode_funasr_with_asr(
            segs, dur, asr_segs,
            conf_thresh=conf_thresh,
            gap_thresh=gap_thresh,
            strict_gaps=strict_gaps,
            log_fn=_log,
        )

    # Real FunASR path: slice audio per low-conf OCR segment and per OCR gap
    low_conf_items = [s for s in out if float(s.get("conf", 1.0)) < float(conf_thresh)]
    gaps = _compute_ocr_gaps(out, dur, gap_thresh)
    gap_windows = []
    for g0, g1 in gaps:
        c0 = g0 + 0.08 if g0 > 0.0 else 0.0
        c1 = g1 - 0.08 if (float(dur or 0.0) > 0.0 and g1 < float(dur)) else g1
        if c1 - c0 >= 0.50:
            gap_windows.append((c0, c1))

    if not low_conf_items and not gap_windows:
        return list(segs), {"verified": 0, "filled_gaps": 0}

    stem = os.path.splitext(os.path.basename(vid_path))[0]
    base_dir = wav_dir or (globals().get("scratch_dir")("audio") if callable(globals().get("scratch_dir")) else os.path.dirname(vid_path))
    wav_path = os.path.join(base_dir, f"{stem}_funasr.wav")
    slice_path = os.path.join(base_dir, f"{stem}_funasr_slice.wav")
    sub_slice_path = os.path.join(base_dir, f"{stem}_funasr_subslice.wav")
    fa_txt_path = os.path.join(base_dir, f"{stem}_funasr_fa.txt")
    created_wav = not os.path.exists(wav_path)
    _extract_wav_16k(vid_path, wav_path)
    try:
        pcm_bytes, sr, sw, nc = _read_wav_pcm(wav_path)
        ep_dur = float(dur or 0.0) or (len(pcm_bytes) / float(sr * sw * nc))
        model = _get_funasr_model()
        try:
            vad_model = _get_vad_model()
        except Exception:
            vad_model = None
        try:
            fa_model = _get_fa_model()
        except Exception:
            fa_model = None

        for s in low_conf_items:
            s0, s1 = float(s.get("start", 0.0)), float(s.get("end", 0.0))
            c0 = max(0.0, s0 - 0.1)
            c1 = min(ep_dur, s1 + 0.1)
            if not _write_wav_slice(slice_path, pcm_bytes, sr, sw, nc, c0, c1):
                continue
            res = _generate_funasr(model, slice_path, hotwords)
            parsed = _parse_funasr_result(res, max_chars=max_chars, clip_dur=c1 - c0)
            cand = " ".join(_clean_asr_text(p.get("text")) for p in parsed if _clean_asr_text(p.get("text")))
            if not cand or not _CJK_FUNASR_RE.search(cand):
                continue
            ocr_cjk = _cjk_count(s.get("text_zh"))
            cand_cjk = _cjk_count(cand)
            if ocr_cjk > 0 and not (0.4 <= (cand_cjk / float(ocr_cjk)) <= 2.5):
                continue
            if cand != s.get("text_zh"):
                s["text_zh"] = cand
                s["source"] = "funasr-verify"
                verified += 1

        for c0, c1 in gap_windows:
            if not _write_wav_slice(slice_path, pcm_bytes, sr, sw, nc, c0, c1):
                continue
            clip_dur = c1 - c0
            intervals = vad_fn(slice_path, clip_dur) if callable(vad_fn) else _extract_vad_speech_intervals(vad_model, slice_path, clip_dur)
            for v0, v1 in intervals:
                sub_c0 = max(c0, min(c1, c0 + float(v0)))
                sub_c1 = max(sub_c0, min(c1, c0 + float(v1)))
                if sub_c1 - sub_c0 < 0.30:
                    continue
                if not _write_wav_slice(sub_slice_path, pcm_bytes, sr, sw, nc, sub_c0, sub_c1):
                    continue
                res = _generate_funasr(model, sub_slice_path, hotwords)
                for item in (res if isinstance(res, list) else [res]):
                    if isinstance(item, dict) and item.get("text") and not item.get("sentence_info") and not item.get("timestamp"):
                        fa_ts = _align_funasr_timestamps(fa_model, sub_slice_path, item["text"], fa_txt_path)
                        if fa_ts:
                            item["timestamp"] = fa_ts
                parsed = _parse_funasr_result(res, max_chars=max_chars, pause_split_s=0.45, clip_dur=sub_c1 - sub_c0)
                for p in parsed:
                    st_f = max(sub_c0, min(sub_c1, sub_c0 + float(p["start"])))
                    en_f = max(st_f, min(sub_c1, sub_c0 + float(p["end"])))
                    txt = _clean_asr_text(p.get("text"))
                    if not _is_valid_asr_segment(txt, en_f - st_f, for_gap=True):
                        continue
                    if _is_adjacent_ocr_duplicate(txt, st_f, en_f, ocr_snapshot):
                        continue
                    out.append({
                        "start": round(st_f, 3),
                        "end": round(en_f, 3),
                        "text_zh": txt,
                        "bbox": None,
                        "track": "dialog",
                        "source": "funasr-gap",
                    })
                    filled_gaps += 1
    finally:
        for p_rm in (fa_txt_path, sub_slice_path, slice_path, wav_path if created_wav else None):
            if p_rm and os.path.exists(p_rm):
                try:
                    os.remove(p_rm)
                except OSError:
                    pass

    _trim_adjacent_overlaps(out)
    if verified or filled_gaps:
        _log(f"[funasr] verifikasi={verified}, isi_celah={filled_gaps}")
    return out, {"verified": verified, "filled_gaps": filled_gaps}
