import glob, json, os, re, shutil, subprocess

if "dlog" not in globals():
    def dlog(msg):
        return None

MERGE_ALL_VIDEOS = True

# @include srt_utils.py
# @include media.py

_stream_sig = stream_sig


def _pick_majority_sig(paths):
    return pick_merge_target_sig(paths, probe_fn=probe_streams)


def _normalize_outlier_video(src_path, dst_path, src_sig, target_sig):
    return normalize_video_for_merge(
        src_path,
        dst_path,
        src_sig,
        target_sig,
        crf=globals().get("CRF", 26),
        audio_bitrate=str(globals().get("AUDIO_BITRATE", "96k") or "96k"),
    )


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
            mapped_paths = []
            norm_ok = False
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
                norm_ok = bool(outliers)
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
                fallback_paths = mapped_paths if (norm_ok and mapped_paths) else hard_vids
                _write_concat_list(list_path, fallback_paths)
                _crf = str(globals().get("CRF", 26))
                _codec = str(globals().get("VIDEO_CODEC", "hevc")).lower()
                if norm_ok and mapped_paths:
                    _aud_flags = ["-c:a", "copy"] if maj_sig[1] else ["-an"]
                else:
                    _aud_sigs = {sig_by_path[p][1] for p in hard_vids}
                    if len(_aud_sigs) <= 1:
                        _aud_flags = ["-c:a", "copy"] if any(_aud_sigs) else ["-an"]
                    else:
                        _aud_flags = uniform_audio_args(bitrate=str(globals().get("AUDIO_BITRATE", "96k") or "96k"))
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
