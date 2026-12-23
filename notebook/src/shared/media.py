import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess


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


def has_nvenc():
    if not shutil.which("nvidia-smi"):
        return False
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
        if r.returncode != 0 or "GPU" not in r.stdout:
            return False
        enc = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                             capture_output=True, text=True).stdout
        return "h264_nvenc" in enc
    except Exception:
        return False


_SHAPE_CACHE = {}


def _frame_shape(vid_path):
    if vid_path in _SHAPE_CACHE:
        return _SHAPE_CACHE[vid_path]
    _, w, h = probe(vid_path)
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", vid_path, "-frames:v", "1",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                       capture_output=True)
    n = len(r.stdout)
    if w and h and w * h * 3 == n:
        shape = (w, h)
    elif w and h and h * w * 3 == n:
        shape = (h, w)
    else:
        raise RuntimeError(f"ukuran frame tidak dikenali ({n} bytes): {vid_path}")
    _SHAPE_CACHE[vid_path] = shape
    return shape


def series_local_slug(drama_name):
    """Build deterministic filesystem-safe slug for per-series local disk isolation."""
    name = str(drama_name or "").strip()
    if not name:
        return ""
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")[:48] or "series"
    digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]
    return f"{safe}_{digest}"


def local_episodes_dir(local_dir=None, drama_name=None):
    """Return isolated local episodes directory per series (flat when DRAMA_NAME is empty)."""
    ld = local_dir if local_dir is not None else globals().get("LOCAL_DIR", "/content/suba_local")
    dn = drama_name if drama_name is not None else globals().get("DRAMA_NAME", "")
    slug = series_local_slug(dn)
    return os.path.join(ld, "episodes", slug) if slug else os.path.join(ld, "episodes")


def cleanup_local_episodes(local_dir=None, drama_name=None):
    """Remove only the isolated local episode cache for a given series."""
    ld = local_dir if local_dir is not None else globals().get("LOCAL_DIR", "/content/suba_local")
    dn = drama_name if drama_name is not None else globals().get("DRAMA_NAME", "")
    slug = series_local_slug(dn)
    if not ld or not slug:
        return False, 0
    parent = os.path.abspath(os.path.join(ld, "episodes"))
    target = os.path.abspath(os.path.join(parent, slug))
    if os.path.dirname(target) != parent or not os.path.isdir(target):
        return False, 0
    freed = 0
    for root, _dirs, files in os.walk(target):
        for fn in files:
            try:
                freed += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    shutil.rmtree(target, ignore_errors=True)
    return (not os.path.exists(target)), freed


def resolve_video_path(vid_path):
    fn = globals().get("local_episode_path")
    if callable(fn):
        try:
            cand = fn(vid_path)
            if cand and os.path.exists(cand):
                return cand
        except Exception:
            pass
    return vid_path


def scratch_dir(*parts):
    local_base = globals().get("LOCAL_DIR")
    work_base = globals().get("WORK_DIR") or "."
    for base in (local_base, work_base):
        if not base:
            continue
        target = os.path.join(base, *parts) if parts else base
        try:
            os.makedirs(target, exist_ok=True)
            return target
        except OSError:
            continue
    return work_base


def uniform_audio_args(bitrate="96k", sample_rate=44100, channels=2):
    """Return canonical AAC-LC ffmpeg arguments so merged episodes share one AudioSpecificConfig."""
    return [
        "-c:a", "aac",
        "-profile:a", "aac_low",
        "-ar", str(sample_rate or 44100),
        "-ac", str(channels or 2),
        "-b:a", str(bitrate or "96k"),
    ]


def probe_streams(path):
    """Probe video/audio stream metadata needed for concat uniformity checks."""
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "stream=codec_type,codec_name,width,height,r_frame_rate,time_base,sample_rate,channels,pix_fmt,profile,level,has_b_frames,extradata_size,bit_rate",
        "-of", "json", path])
    return json.loads(out)["streams"]


def stream_sig(streams):
    """Build comparable (video_sig, audio_sig) tuple; keeps audio profile and ignores video profile."""
    v = next((s for s in streams if s.get("codec_type") == "video" or "width" in s), None)
    a = next((s for s in streams if s.get("codec_type") == "audio" or ("sample_rate" in s and "width" not in s)), None)
    v_sig = (
        v.get("codec_name"), v.get("width"), v.get("height"),
        v.get("pix_fmt"), v.get("r_frame_rate"),
    ) if v else None
    a_sig = (
        a.get("codec_name"), a.get("profile"), a.get("sample_rate"), a.get("channels"),
    ) if a else None
    return (v_sig, a_sig)


def softsub_video_sig(streams):
    """Build decoder-compatibility signature for MKV softsub VFR stream copy (ignores r_frame_rate and time_base)."""
    v = next((s for s in streams if s.get("codec_type") == "video" or "width" in s), None)
    if not v:
        return None
    return (
        v.get("codec_name"), v.get("width"), v.get("height"),
        v.get("pix_fmt"), v.get("level"), v.get("has_b_frames"),
        v.get("extradata_size"),
    )


def pick_merge_target_sig(paths, probe_fn=None):
    """Pick target (video_sig, audio_sig) for merging; forces canonical AAC-LC when audio differs."""
    _probe = probe_fn or probe_streams
    if probe_fn is None and len(paths) >= 4:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(paths))) as ex:
            probed_list = list(ex.map(_probe, paths))
    else:
        probed_list = [_probe(p) for p in paths]

    sig_by_path = {}
    streams_by_path = {}
    v_counts, v_first = {}, {}
    sr_ch_counts, sr_ch_first = {}, {}

    for idx, (p, st) in enumerate(zip(paths, probed_list)):
        sig = stream_sig(st)
        streams_by_path[p] = st
        sig_by_path[p] = sig
        v_sig, a_sig = sig
        v_counts[v_sig] = v_counts.get(v_sig, 0) + 1
        v_first.setdefault(v_sig, idx)
        if a_sig is not None:
            key = (a_sig[2], a_sig[3])
            sr_ch_counts[key] = sr_ch_counts.get(key, 0) + 1
            sr_ch_first.setdefault(key, idx)

    non_none_v = [vs for vs in v_counts if vs is not None]
    v_candidates = non_none_v or list(v_counts.keys())
    v_tgt = max(v_candidates, key=lambda s: (v_counts[s], -v_first[s])) if v_candidates else None

    aud_sigs = {sig_by_path[p][1] for p in paths}
    if len(aud_sigs) <= 1:
        a_tgt = next(iter(aud_sigs)) if aud_sigs else None
    else:
        if sr_ch_counts:
            tgt_sr, tgt_ch = max(sr_ch_counts, key=lambda k: (sr_ch_counts[k], -sr_ch_first[k]))
        else:
            tgt_sr, tgt_ch = "44100", 2
        a_tgt = ("aac", "LC", tgt_sr or "44100", tgt_ch or 2)

    return (v_tgt, a_tgt), sig_by_path, streams_by_path


def plan_softsub_merge(paths, probe_fn=None):
    """Plan MKV softsub concat normalization without mixing incompatible CodecPrivate headers or MP4 timebases."""
    target_sig, sig_by_path, streams_by_path = pick_merge_target_sig(paths, probe_fn=probe_fn)
    v_mkv_sigs = {p: softsub_video_sig(streams_by_path[p]) for p in paths}
    raw_counts = {}
    for sig in v_mkv_sigs.values():
        raw_counts[sig] = raw_counts.get(sig, 0) + 1
    v_mkv_sig_counts = dict(sorted(raw_counts.items(), key=lambda kv: (-kv[1], str(kv[0]))))

    v_timebases = {}
    bitrates_k = []
    for p in paths:
        v_st = next(
            (s for s in streams_by_path[p] if s.get("codec_type") == "video" or "width" in s),
            None,
        )
        v_timebases[p] = v_st.get("time_base") if v_st else None
        if v_st:
            br_raw = v_st.get("bit_rate")
            if br_raw is not None:
                try:
                    br_val = int(br_raw) // 1000
                    if br_val > 0:
                        bitrates_k.append(br_val)
                except (TypeError, ValueError):
                    pass

    t_codec = target_sig[0][0] if (target_sig and target_sig[0]) else "hevc"
    if bitrates_k:
        med_k = sorted(bitrates_k)[len(bitrates_k) // 2]
        if t_codec == "hevc":
            series_maxrate_k = max(750, min(2200, int(round(med_k * 1.25))))
        else:
            series_maxrate_k = max(900, min(2500, int(round(med_k * 1.25))))
    else:
        series_maxrate_k = 1400 if t_codec == "hevc" else 1800

    reencode_all_video = len(set(v_mkv_sigs.values())) > 1
    aud_sigs = {sig_by_path[p][1] for p in paths}
    v_tbs = {tb for tb in v_timebases.values() if tb}
    need_mkv_units = reencode_all_video or (len(v_tbs) > 1) or (len(aud_sigs) > 1)
    return {
        "reencode_all_video": reencode_all_video,
        "need_mkv_units": need_mkv_units,
        "target_sig": target_sig,
        "sig_by_path": sig_by_path,
        "v_mkv_sigs": v_mkv_sigs,
        "v_mkv_sig_counts": v_mkv_sig_counts,
        "series_maxrate_k": series_maxrate_k,
        "v_timebases": v_timebases,
    }


def normalize_video_for_merge(src_path, dst_path, src_sig, target_sig,
                              crf=26, audio_bitrate="96k", use_nvenc=None,
                              copy_video=None, maxrate_k=None):
    """Normalize a single clip to target_sig; uses fast -c:v copy when only audio/container differs."""
    v_src, a_src = src_sig
    v_tgt, a_tgt = target_sig
    if not v_tgt:
        return False
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    is_mkv = os.path.splitext(dst_path)[1].lower() == ".mkv"
    container_flags = [] if is_mkv else ["-movflags", "+faststart"]

    if a_tgt is None:
        in_extra = []
        map_aud = []
        aud_flags = ["-an"]
        extra_tail = []
    elif a_src is None:
        sr = str(a_tgt[2] or 44100)
        ch = int(a_tgt[3] or 2)
        cl = "mono" if ch == 1 else "stereo"
        in_extra = ["-f", "lavfi", "-i", f"anullsrc=r={sr}:cl={cl}"]
        map_aud = ["-map", "1:a:0"]
        aud_flags = uniform_audio_args(bitrate=audio_bitrate, sample_rate=sr, channels=ch)
        extra_tail = ["-shortest"]
    elif a_src == a_tgt:
        in_extra = []
        map_aud = ["-map", "0:a:0"]
        aud_flags = ["-c:a", "copy"]
        extra_tail = []
    else:
        sr = str(a_tgt[2] or 44100)
        ch = int(a_tgt[3] or 2)
        in_extra = []
        map_aud = ["-map", "0:a:0"]
        aud_flags = uniform_audio_args(bitrate=audio_bitrate, sample_rate=sr, channels=ch)
        extra_tail = []

    use_v_copy = (v_src == v_tgt) if copy_video is None else bool(copy_video)
    if use_v_copy:
        cmd = (
            ["ffmpeg", "-y", "-v", "error", "-i", src_path]
            + in_extra
            + ["-map", "0:v:0"]
            + map_aud
            + ["-c:v", "copy"]
            + aud_flags
            + extra_tail
            + container_flags
            + [dst_path]
        )
        r = subprocess.run(cmd)
        if r.returncode == 0 and os.path.exists(dst_path) and os.path.getsize(dst_path) > 0:
            return True
        if os.path.exists(dst_path):
            try:
                os.remove(dst_path)
            except OSError:
                pass
        return False

    t_codec, tw, th, tpix, tfps = v_tgt
    s_w, s_h, s_pix, s_fps = (
        (v_src[1], v_src[2], v_src[3], v_src[4])
        if (v_src and len(v_src) >= 5)
        else (None, None, None, None)
    )
    vf_parts = []
    if (s_w, s_h) != (tw, th) and tw and th:
        vf_parts.append(
            f"scale={tw}:{th}:force_original_aspect_ratio=decrease,"
            f"pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2"
        )
    if tfps and s_fps != tfps:
        vf_parts.append(f"fps={tfps}")
    if tpix and s_pix != tpix:
        vf_parts.append(f"format={tpix}")

    _crf = str(crf)
    _use_nvenc = has_nvenc() if use_nvenc is None else bool(use_nvenc)
    if maxrate_k is not None:
        try:
            mr_k = int(maxrate_k)
        except (TypeError, ValueError):
            mr_k = 0
    else:
        mr_k = 0
    if mr_k <= 0:
        mr_k = 1400 if t_codec == "hevc" else 1800
    buf_k = mr_k * 2

    cuda_pre = ["-hwaccel", "cuda"] + (["-hwaccel_output_format", "cuda"] if not vf_parts else [])
    variants = []
    if t_codec == "hevc":
        if _use_nvenc:
            nv_flags = ["-c:v", "hevc_nvenc", "-preset", "p4", "-rc", "vbr",
                        "-cq", "34", "-b:v", "0", "-maxrate", f"{mr_k}k", "-bufsize", f"{buf_k}k"]
            variants.append((cuda_pre, nv_flags))
            variants.append(([], nv_flags))
        variants.append(([], ["-c:v", "libx265", "-preset", "fast", "-crf", "28"]))
        variants.append(([], ["-c:v", "libx264", "-preset", "veryfast", "-crf", _crf]))
    else:
        if _use_nvenc:
            nv_flags = ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr",
                        "-cq", "28", "-b:v", "0", "-maxrate", f"{mr_k}k", "-bufsize", f"{buf_k}k"]
            variants.append((cuda_pre, nv_flags))
            variants.append(([], nv_flags))
        variants.append(([], ["-c:v", "libx264", "-preset", "veryfast", "-crf", _crf]))

    vf_tail = ["-vf", ",".join(vf_parts)] if vf_parts else []
    for pre_in, vflags in variants:
        cmd = (
            ["ffmpeg", "-y", "-v", "error"]
            + pre_in
            + ["-i", src_path]
            + in_extra
            + ["-map", "0:v:0"]
            + map_aud
            + vf_tail
            + vflags
            + aud_flags
            + extra_tail
            + container_flags
            + [dst_path]
        )
        r = subprocess.run(cmd)
        if r.returncode == 0 and os.path.exists(dst_path) and os.path.getsize(dst_path) > 0:
            return True
        if os.path.exists(dst_path):
            try:
                os.remove(dst_path)
            except OSError:
                pass
    return False


def probe_exact_duration(path):
    """Return accurate media duration in seconds for chapter/subtitle offset alignment."""
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            text=True,
        ).strip()
        if out and out != "N/A":
            val = float(out)
            if val > 0:
                return val
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            text=True,
        ).strip()
        if out and out != "N/A":
            return float(out)
    except Exception:
        pass
    return 0.0


def find_noto_sans_fonts():
    """Locate Noto Sans Regular/Bold TTF files to embed into softsub MKV containers."""
    search_roots = [
        "/usr/share/fonts/truetype/noto",
        "/usr/share/fonts",
        "/usr/local/share/fonts",
        os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts"),
    ]
    preferred = ("notosans-regular.ttf", "notosans-bold.ttf")
    found = {}
    fallback = []
    for root_dir in search_roots:
        if not root_dir or not os.path.isdir(root_dir):
            continue
        for cur, _dirs, files in os.walk(root_dir):
            for fn in files:
                low = fn.lower()
                if not low.endswith((".ttf", ".otf")):
                    continue
                if low in preferred and low not in found:
                    found[low] = os.path.join(cur, fn)
                elif "notosans" in low and ("regular" in low or "bold" in low) and len(fallback) < 2:
                    fallback.append(os.path.join(cur, fn))
        if len(found) == len(preferred):
            break
    out = [found[k] for k in preferred if k in found]
    if not out:
        out = fallback[:2]
    return out


def build_ffmetadata_chapters(episode_entries):
    """Build FFMETADATA1 chapter text from a list of (title, duration_sec) tuples."""
    lines = [";FFMETADATA1"]
    cur_ms = 0
    for title, dur_s in episode_entries:
        dur_ms = max(1, int(round(max(0.0, float(dur_s or 0.0)) * 1000.0)))
        end_ms = cur_ms + dur_ms
        esc_title = str(title or "").replace("\\", "\\\\").replace("=", "\\=").replace(";", "\\;").replace("#", "\\#").replace("\n", " ")
        lines.extend([
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            f"START={cur_ms}",
            f"END={end_ms}",
            f"title={esc_title}",
        ])
        cur_ms = end_ms
    return "\n".join(lines) + "\n"


def mux_softsub_mkv(video_input_args, out_mkv, tracks, chapter_meta_path=None,
                    font_paths=None, sub_codec="srt"):
    """Mux video/audio stream(s), multiple SRT/ASS subtitle tracks, chapters, and font attachments into MKV."""
    os.makedirs(os.path.dirname(os.path.abspath(out_mkv)), exist_ok=True)
    sc = str(sub_codec or "srt").lower()
    ff_sub_codec = "subrip" if sc == "srt" else "ass"
    cmd = ["ffmpeg", "-y", "-v", "error"] + list(video_input_args)
    for sub_path, _title, _is_def in tracks:
        cmd += ["-i", sub_path]
    meta_idx = None
    if chapter_meta_path and os.path.isfile(chapter_meta_path):
        meta_idx = 1 + len(tracks)
        cmd += ["-i", chapter_meta_path]

    cmd += ["-map", "0:v:0", "-map", "0:a?"]
    for idx in range(len(tracks)):
        cmd += ["-map", f"{idx + 1}:0"]
    if meta_idx is not None:
        cmd += ["-map_metadata", str(meta_idx), "-map_chapters", str(meta_idx)]

    cmd += ["-c:v", "copy", "-c:a", "copy", "-c:s", ff_sub_codec]
    for idx, (_sub_path, title, is_def) in enumerate(tracks):
        cmd += [
            f"-metadata:s:s:{idx}", "language=ind",
            f"-metadata:s:s:{idx}", f"title={title}",
            f"-disposition:s:{idx}", "default" if is_def else "0",
        ]

    if sc == "ass":
        for att_idx, fp in enumerate(font_paths or ()):
            if fp and os.path.isfile(fp):
                cmd += [
                    "-attach", fp,
                    f"-metadata:s:t:{att_idx}", "mimetype=application/x-truetype-font",
                ]

    cmd += ["-reserve_index_space", "500k", out_mkv]
    r = subprocess.run(cmd, capture_output=True, text=True)
    ok = r.returncode == 0 and os.path.exists(out_mkv) and os.path.getsize(out_mkv) > 0
    return ok, (r.stderr or "").strip()
