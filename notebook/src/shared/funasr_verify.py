import os
import re
import subprocess

_CJK_FUNASR_RE = re.compile(r"[\u4e00-\u9fff]")
_FUNASR_MODEL = None


def build_funasr_hotwords(drama_context):
    ctx = drama_context if isinstance(drama_context, dict) else {}
    names = [str(k).strip() for k in (ctx.get("names") or {}) if str(k).strip()]
    return " ".join(names)


def _get_funasr_model():
    global _FUNASR_MODEL
    if _FUNASR_MODEL is None:
        from funasr import AutoModel
        _FUNASR_MODEL = AutoModel(
            model="paraformer-zh",
            vad_model="fsmn-vad",
            punc_model="ct-punc",
        )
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


def _parse_funasr_result(res):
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
                segs.append({
                    "start": round(float(s.get("start", 0.0)) / 1000.0, 3),
                    "end": round(float(s.get("end", 0.0)) / 1000.0, 3),
                    "text": st_txt,
                })
            continue
        ts = item.get("timestamp") or []
        if ts and isinstance(ts[0], (list, tuple)) and len(ts[0]) >= 2:
            st = round(float(ts[0][0]) / 1000.0, 3)
            en = round(float(ts[-1][1]) / 1000.0, 3)
            segs.append({"start": st, "end": en, "text": text})
    return segs


def verify_episode_funasr(vid_path, segs, dur, drama_context=None,
                          conf_thresh=0.75, gap_thresh=1.0,
                          asr_fn=None, wav_dir=None, log_fn=None):
    _log = log_fn or globals().get("dlog") or (lambda _m: None)
    hotwords = build_funasr_hotwords(drama_context)

    if callable(asr_fn):
        asr_segs = asr_fn(vid_path, hotwords=hotwords) or []
    else:
        stem = os.path.splitext(os.path.basename(vid_path))[0]
        base_dir = wav_dir or (globals().get("scratch_dir")("audio") if callable(globals().get("scratch_dir")) else os.path.dirname(vid_path))
        wav_path = os.path.join(base_dir, f"{stem}_funasr.wav")
        _extract_wav_16k(vid_path, wav_path)
        model = _get_funasr_model()
        res = model.generate(input=wav_path, hotword=hotwords)
        asr_segs = _parse_funasr_result(res)

    if not asr_segs:
        return list(segs), {"verified": 0, "filled_gaps": 0}

    out = [dict(s) for s in segs]
    verified = 0
    filled_gaps = 0

    for s in out:
        conf = float(s.get("conf", 1.0))
        if conf >= float(conf_thresh):
            continue
        s0, s1 = float(s.get("start", 0.0)), float(s.get("end", 0.0))
        ov = [a for a in asr_segs if min(s1, float(a["end"])) - max(s0, float(a["start"])) > 0.1]
        if ov:
            cand = " ".join(str(a["text"]).strip() for a in ov if str(a.get("text") or "").strip())
            if cand and _CJK_FUNASR_RE.search(cand) and cand != s.get("text_zh"):
                s["text_zh"] = cand
                s["source"] = "funasr-verify"
                verified += 1

    dialog_segs = sorted(
        [s for s in out if (s.get("track") or "dialog") == "dialog"],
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

    for g0, g1 in gaps:
        for a in asr_segs:
            a0, a1 = float(a["start"]), float(a["end"])
            txt = str(a.get("text") or "").strip()
            if not txt or not _CJK_FUNASR_RE.search(txt):
                continue
            ov_start = max(g0, a0)
            ov_end = min(g1, a1)
            if ov_end - ov_start >= 0.35:
                out.append({
                    "start": round(ov_start, 3),
                    "end": round(ov_end, 3),
                    "text_zh": txt,
                    "bbox": None,
                    "track": "dialog",
                    "source": "funasr-gap",
                })
                filled_gaps += 1

    out.sort(key=lambda x: (float(x.get("start", 0.0)), float(x.get("end", 0.0))))
    if verified or filled_gaps:
        _log(f"[funasr] verifikasi={verified}, isi_celah={filled_gaps}")
    return out, {"verified": verified, "filled_gaps": filled_gaps}

