import glob, json, os, re, shutil, subprocess

if "dlog" not in globals():
    def dlog(msg):
        return None

MERGE_ALL_VIDEOS = True

# @include srt_utils.py
# @include media.py


def probe_streams(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels,pix_fmt,profile",
        "-of", "json", path])
    return json.loads(out)["streams"]


def _stream_sig(streams):
    v = next((s for s in streams if s.get("codec_type") == "video" or "width" in s), None)
    a = next((s for s in streams if s.get("codec_type") == "audio" or ("sample_rate" in s and "width" not in s)), None)
    v_sig = (
        v.get("codec_name"), v.get("width"), v.get("height"),
        v.get("pix_fmt"), v.get("r_frame_rate"),
    ) if v else None
    a_sig = (
        a.get("codec_name"), a.get("sample_rate"), a.get("channels"),
    ) if a else None
    return (v_sig, a_sig)


def _pick_majority_sig(paths):
    counts = {}
    first_idx = {}
    sig_by_path = {}
    streams_by_path = {}
    for idx, p in enumerate(paths):
        st = probe_streams(p)
        sig = _stream_sig(st)
        streams_by_path[p] = st
        sig_by_path[p] = sig
        counts[sig] = counts.get(sig, 0) + 1
        first_idx.setdefault(sig, idx)
    maj_sig = max(counts, key=lambda s: (counts[s], -first_idx[s]))
    return maj_sig, sig_by_path, streams_by_path


def _normalize_outlier_video(src_path, dst_path, src_sig, target_sig):
    v_src, a_src = src_sig
    v_tgt, a_tgt = target_sig
    if not v_tgt:
        return False
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    t_codec, tw, th, tpix, tfps = v_tgt
    s_w, s_h = (v_src[1], v_src[2]) if v_src else (None, None)
    vf_parts = []
    if (s_w, s_h) != (tw, th) and tw and th:
        vf_parts.append(
            f"scale={tw}:{th}:force_original_aspect_ratio=decrease,"
            f"pad={tw}:{th}:(ow-iw)/2:(oh-ih)/2"
        )
    if tfps:
        vf_parts.append(f"fps={tfps}")
    if tpix:
        vf_parts.append(f"format={tpix}")
    cmd_base = ["ffmpeg", "-y", "-v", "error", "-i", src_path]
    if vf_parts:
        cmd_base += ["-vf", ",".join(vf_parts)]

    if a_tgt:
        if a_src == a_tgt:
            aud_flags = ["-c:a", "copy"]
        else:
            aud_flags = ["-c:a", a_tgt[0] or "aac", "-ar", str(a_tgt[1] or 44100),
                         "-ac", str(a_tgt[2] or 2), "-b:a", "64k"]
    else:
        aud_flags = ["-an"]

    _crf = str(globals().get("CRF", 26))
    use_nvenc = has_nvenc()
    variants = []
    if t_codec == "hevc":
        if use_nvenc:
            variants.append(["-c:v", "hevc_nvenc", "-preset", "p5", "-rc", "vbr",
                             "-cq", "32", "-b:v", "0", "-maxrate", "2500k", "-bufsize", "5000k"])
        variants.append(["-c:v", "libx265", "-preset", "fast", "-crf", "28"])
        variants.append(["-c:v", "libx264", "-preset", "veryfast", "-crf", _crf])
    else:
        if use_nvenc:
            variants.append(["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr",
                             "-cq", "26", "-b:v", "0", "-maxrate", "2500k", "-bufsize", "5000k"])
        variants.append(["-c:v", "libx264", "-preset", "veryfast", "-crf", _crf])

    for vflags in variants:
        r = subprocess.run(cmd_base + vflags + aud_flags + ["-movflags", "+faststart", dst_path])
        if r.returncode == 0 and os.path.exists(dst_path) and os.path.getsize(dst_path) > 0:
            return True
        if os.path.exists(dst_path):
            try:
                os.remove(dst_path)
            except OSError:
                pass
    return False


def seragam(paths):
    if len(paths) <= 1:
        return True
    ref = _stream_sig(probe_streams(paths[0]))
    diff = [p for p in paths[1:] if _stream_sig(probe_streams(p)) != ref]
    if diff:
        dlog("[merge] parameter tidak seragam, encode ulang: "
             + ", ".join(os.path.basename(p) for p in diff))
        return False
    return True


def _write_concat_list(list_path, paths):
    with open(list_path, "w", encoding="utf-8") as f:
        for p in paths:
            f.write("file '" + p.replace("'", "'\\''") + "'\n")


if globals().get("MAX_EPISODES", 200) != 0 and callable(globals().get("require_series_selected")):
    require_series_selected("merge_vid")

if MERGE_ALL_VIDEOS:
    hard_vids = list_rendered_hardsub_videos(HARDSUB_EP_DIR, MAX_EPISODES)
    if hard_vids:
        out_merged_mp4 = merged_output_paths(
            MERGED_DIR,
            resolve_series_title(globals().get("DRAMA_CONTEXT"), globals().get("DRAMA_NAME", "")),
        )["video"]
        _skip_merged = False
        if (not globals().get("FORCE_MERGE_VID", False)
                and os.path.isfile(out_merged_mp4)
                and os.path.getsize(out_merged_mp4) > 0):
            try:
                _skip_merged = os.path.getmtime(out_merged_mp4) >= max(os.path.getmtime(p) for p in hard_vids)
            except OSError:
                _skip_merged = False
        if _skip_merged:
            print("[merge-vid] Video maraton hardsub sudah ada (skip):", out_merged_mp4)
            if callable(globals().get("sync_active_series_done")):
                sync_active_series_done("merge_vid")
        else:
            os.makedirs(WORK_DIR, exist_ok=True)
            os.makedirs(MERGED_DIR, exist_ok=True)
            list_path = os.path.join(WORK_DIR, "hardsub_concat.txt")
            _write_concat_list(list_path, hard_vids)
            concat_done = False
            if seragam(hard_vids):
                print(f"[merge] concat copy {len(hard_vids)} episode (seragam)...", flush=True)
                _rc_c = subprocess.run([
                    "ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
                    "-i", list_path, "-c", "copy", "-movflags", "+faststart", out_merged_mp4,
                ])
                concat_done = (_rc_c.returncode == 0 and os.path.exists(out_merged_mp4)
                               and os.path.getsize(out_merged_mp4) > 0)
                if not concat_done:
                    maj_sig, sig_by_path, _ = _pick_majority_sig(hard_vids)
            else:
                maj_sig, sig_by_path, _ = _pick_majority_sig(hard_vids)
                outliers = [p for p in hard_vids if sig_by_path[p] != maj_sig]
                norm_dir = os.path.join(WORK_DIR, "merge_norm")
                mapped_paths = []
                norm_ok = bool(outliers) and len(outliers) < len(hard_vids)
                if norm_ok:
                    _nmsg = f"[merge] normalisasi {len(outliers)} outlier agar cocok mayoritas ({maj_sig[0]})"
                    dlog(_nmsg)
                    print(_nmsg, flush=True)
                    for p in hard_vids:
                        if sig_by_path[p] == maj_sig:
                            mapped_paths.append(p)
                        else:
                            dst = os.path.join(norm_dir, os.path.basename(p))
                            if _normalize_outlier_video(p, dst, sig_by_path[p], maj_sig):
                                mapped_paths.append(dst)
                            else:
                                norm_ok = False
                                break
                if norm_ok:
                    _write_concat_list(list_path, mapped_paths)
                    _rc_c = subprocess.run([
                        "ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
                        "-i", list_path, "-c", "copy", "-movflags", "+faststart", out_merged_mp4,
                    ])
                    concat_done = (_rc_c.returncode == 0 and os.path.exists(out_merged_mp4)
                                   and os.path.getsize(out_merged_mp4) > 0)
            if not concat_done:
                print(f"[merge] fallback re-encode penuh ({len(hard_vids)} episode)...", flush=True)
                _write_concat_list(list_path, hard_vids)
                _crf = str(globals().get("CRF", 26))
                _codec = str(globals().get("VIDEO_CODEC", "hevc")).lower()
                _aud_sigs = {sig_by_path[p][1] for p in hard_vids if sig_by_path[p][1] is not None}
                _aud_flags = ["-c:a", "copy"] if len(_aud_sigs) <= 1 else ["-c:a", "aac", "-b:a", "64k"]
                _base = ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", list_path]
                _done = False
                if has_nvenc():
                    _nv = "hevc_nvenc" if _codec == "hevc" else "h264_nvenc"
                    _cq = "32" if _codec == "hevc" else "26"
                    _r = subprocess.run(
                        _base + ["-c:v", _nv, "-preset", "p5", "-rc", "vbr",
                                 "-cq", _cq, "-b:v", "0", "-maxrate", "2500k", "-bufsize", "5000k"]
                        + _aud_flags + ["-movflags", "+faststart", out_merged_mp4]
                    )
                    _done = _r.returncode == 0
                if not _done:
                    subprocess.run(
                        _base + ["-c:v", "libx264", "-preset", "veryfast", "-crf", _crf]
                        + _aud_flags + ["-movflags", "+faststart", out_merged_mp4],
                        check=True,
                    )
            print("[merge-vid] Video maraton hardsub selesai:", out_merged_mp4)
            if callable(globals().get("sync_active_series_done")):
                sync_active_series_done("merge_vid")
