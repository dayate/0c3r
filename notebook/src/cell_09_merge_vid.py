import concurrent.futures, glob, json, os, re, shutil, subprocess, time

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

if "dlog" not in globals():
    def dlog(msg):
        return None

MERGE_ALL_VIDEOS = True

# @include srt_utils.py
# @include media.py
# @include multisub.py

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


def _compute_ocr_band(segs, vh):
    boxes = [
        s["bbox"] for s in (segs or ())
        if s.get("bbox") and len(s["bbox"]) >= 4 and (s.get("track") or "dialog") == "dialog"
    ]
    if not boxes:
        r = globals().get("ROI")
        if isinstance(r, (list, tuple)) and len(r) == 4:
            return (float(r[0]), float(r[1]), float(r[2]), float(r[3]))
        return None
    ys0 = sorted(float(b[1]) for b in boxes)
    ys1 = sorted(float(b[3]) for b in boxes)
    y0 = ys0[len(ys0) // 2]
    y1 = ys1[len(ys1) // 2]
    if (y1 - y0) * max(1, vh) < 16:
        return None
    return (0.04, y0, 0.96, y1)


def _merge_softsub_mkv():
    ep_dir = globals().get("EPISODES_DIR") or ""
    per_ep_dir = globals().get("PER_EP_DIR") or ""
    src_vids = list_episode_videos(ep_dir, globals().get("MAX_EPISODES", 200))
    if not src_vids:
        print("[merge-vid] Tidak ada video sumber untuk softsub MKV.", flush=True)
        return
    series_title = resolve_series_title(globals().get("DRAMA_CONTEXT"), globals().get("DRAMA_NAME", ""))
    out_merged_mkv = merged_output_paths(MERGED_DIR, series_title)["video_mkv"]
    src_resolved = [resolve_video_path(v) for v in src_vids]
    ep_jsons = [
        os.path.join(per_ep_dir, f"{os.path.splitext(os.path.basename(v))[0]}_ocr.json")
        for v in src_vids
    ]
    _skip_merged = False
    if (not globals().get("FORCE_MERGE_VID", False)
            and os.path.isfile(out_merged_mkv)
            and os.path.getsize(out_merged_mkv) > 0):
        try:
            ref_mt = max(
                [os.path.getmtime(p) for p in src_resolved if os.path.exists(p)]
                + [os.path.getmtime(j) for j in ep_jsons if os.path.exists(j)]
            )
            _skip_merged = os.path.getmtime(out_merged_mkv) >= ref_mt
        except (OSError, ValueError):
            _skip_merged = False
    if _skip_merged:
        print("[merge-vid] Video maraton softsub MKV sudah ada (skip):", out_merged_mkv)
        if callable(globals().get("sync_active_series_done")):
            sync_active_series_done("merge_vid")
        return

    os.makedirs(WORK_DIR, exist_ok=True)
    os.makedirs(MERGED_DIR, exist_ok=True)
    sub_dir = scratch_dir("merge_sub")
    norm_dir = scratch_dir("merge_norm")
    os.makedirs(sub_dir, exist_ok=True)
    os.makedirs(norm_dir, exist_ok=True)

    concat_paths = list(src_resolved)
    norm_temp_files = []
    if len(src_resolved) > 1:
        plan = plan_softsub_merge(src_resolved, probe_fn=probe_streams)
        if plan["need_mkv_units"]:
            maj_sig = plan["target_sig"]
            sig_by_path = plan["sig_by_path"]
            reenc_vid = plan["reencode_all_video"]
            _use_nvenc = has_nvenc() if reenc_vid else False
            _mr_k = plan.get("series_maxrate_k")
            n_aud_reenc = sum(1 for p in src_resolved if sig_by_path[p][1] != maj_sig[1])
            if reenc_vid:
                sig_counts = plan.get("v_mkv_sig_counts") or {}
                sig_detail = " | ".join(f"{k}={v}ep" for k, v in sig_counts.items())
                _nmsg = (
                    f"[merge] softsub video tidak kompatibel ({len(sig_counts)} varian: {sig_detail}) "
                    f"-> re-encode seragam {len(src_resolved)}/{len(src_resolved)} episode ke MKV "
                    f"({maj_sig}, maxrate={_mr_k}k, nvenc={'ON' if _use_nvenc else 'OFF'})"
                )
            else:
                _nmsg = (
                    f"[merge] softsub remux seragam {len(src_resolved)}/{len(src_resolved)} "
                    f"episode ke MKV (video=copy, audio-reenc={n_aud_reenc}, "
                    f"audio-copy={len(src_resolved) - n_aud_reenc}) -> {maj_sig[1]}"
                )
            dlog(_nmsg)
            print(_nmsg, flush=True)

            norm_jobs = [
                (
                    idx_p,
                    p,
                    os.path.join(norm_dir, f"{idx_p:04d}_{os.path.splitext(os.path.basename(p))[0]}.mkv"),
                    sig_by_path[p],
                )
                for idx_p, p in enumerate(src_resolved)
            ]

            max_workers = (3 if _use_nvenc else 2) if reenc_vid else 4
            max_workers = max(1, min(max_workers, len(norm_jobs)))
            pbar = tqdm(total=len(norm_jobs), desc="[merge-norm]", mininterval=1.0) if tqdm is not None else None
            _crf = globals().get("CRF", 26)
            _abr = str(globals().get("AUDIO_BITRATE", "96k") or "96k")
            total_jobs = len(norm_jobs)
            done_cnt = 0
            t_norm0 = time.monotonic()
            last_log_t = t_norm0
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                    fut_map = {
                        ex.submit(
                            normalize_video_for_merge,
                            p, dst, src_sig, maj_sig,
                            crf=_crf, audio_bitrate=_abr,
                            use_nvenc=_use_nvenc,
                            copy_video=(not reenc_vid),
                            maxrate_k=_mr_k,
                        ): (idx_p, p, dst)
                        for idx_p, p, dst, src_sig in norm_jobs
                    }
                    for fut in concurrent.futures.as_completed(fut_map):
                        idx_p, p, dst = fut_map[fut]
                        if not fut.result():
                            raise RuntimeError(f"normalisasi video softsub gagal: {os.path.basename(p)}")
                        concat_paths[idx_p] = dst
                        norm_temp_files.append(dst)
                        done_cnt += 1
                        if pbar is not None:
                            pbar.update(1)
                            pbar.set_postfix_str(os.path.basename(p)[:24], refresh=False)
                        now_t = time.monotonic()
                        if done_cnt % 10 == 0 or done_cnt == total_jobs or (now_t - last_log_t) >= 30.0:
                            el_s = max(0.0, now_t - t_norm0)
                            eta_s = (el_s / done_cnt) * (total_jobs - done_cnt) if done_cnt > 0 else 0.0
                            pct = int(round(done_cnt * 100.0 / total_jobs))
                            print(
                                f"[merge-norm] {done_cnt}/{total_jobs} ({pct}%) | "
                                f"elapsed {el_s:.0f}s | ETA {eta_s:.0f}s",
                                flush=True,
                            )
                            last_log_t = now_t
            finally:
                if pbar is not None:
                    pbar.close()

    _norm_fn = globals().get("normalize_segments")
    merged_ocr, merged_hyb, merged_asr = [], [], []
    chapter_entries = []
    if len(concat_paths) >= 4:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(concat_paths))) as ex:
            durs = list(ex.map(probe_exact_duration, concat_paths))
    else:
        durs = [probe_exact_duration(p) for p in concat_paths]
    offset = 0.0
    for idx, (vp, norm_p, jp, dur) in enumerate(zip(src_vids, concat_paths, ep_jsons, durs), 1):
        if dur <= 0.0:
            dur = float(probe(norm_p)[0] or 0.0)
        ep_num = episode_number_prefix(os.path.splitext(os.path.basename(vp))[0], index=idx)
        chapter_entries.append((f"Episode {ep_num}" if ep_num else f"Episode {idx:02d}", dur))
        if os.path.isfile(jp):
            with open(jp, encoding="utf-8") as fh:
                payload = json.load(fh)
            for bucket, raw in (
                (merged_ocr, payload.get("segments_ocr") if isinstance(payload.get("segments_ocr"), list) else payload.get("segments", [])),
                (merged_hyb, payload.get("segments_hybrid") if isinstance(payload.get("segments_hybrid"), list) else []),
                (merged_asr, payload.get("segments_asr") if isinstance(payload.get("segments_asr"), list) else []),
            ):
                if not raw:
                    continue
                if callable(_norm_fn):
                    raw, _ = _norm_fn(raw)
                for s in raw:
                    if not (s.get("text_id") or "").strip():
                        continue
                    ns_seg = dict(s)
                    ns_seg["start"] = round(offset + float(s.get("start", 0.0)), 3)
                    ns_seg["end"] = round(offset + float(s.get("end", 0.0)), 3)
                    bucket.append(ns_seg)
        offset += dur

    _, vw, vh = probe(concat_paths[0])
    if vw <= 0 or vh <= 0:
        vw, vh = 1080, 1920
    sub_codec = str(globals().get("SOFTSUB_CODEC", "srt") or "srt").lower()
    if sub_codec != "ass":
        sub_codec = "srt"

    tracks = []
    if sub_codec == "srt":
        for key, title, is_def, segs_list in (
            ("ocr", "Indonesian (OCR)", True, merged_ocr),
            ("hybrid", "Indonesian (OCR+ASR)", False, merged_hyb),
            ("asr", "Indonesian (ASR)", False, merged_asr),
        ):
            if not segs_list and key != "ocr":
                continue
            srt_p = os.path.join(sub_dir, f"merged_{key}.srt")
            write_srt(segs_list, srt_p, "text_id")
            tracks.append((srt_p, title, is_def))
    else:
        font_name = str(globals().get("FONT_NAME", "Noto Sans") or "Noto Sans")
        # Clean ASS bottom 9% (no \an8\pos) so MX Player / Nova / VLC Android render cleanly below Mandarin
        font_size = max(24, round(vw * 0.048))
        margin_v = int(vh * 0.09)
        band = _compute_ocr_band(merged_ocr, vh)
        for key, title, is_def, segs_list in (
            ("ocr", "Indonesian (OCR)", True, merged_ocr),
            ("hybrid", "Indonesian (OCR+ASR)", False, merged_hyb),
            ("asr", "Indonesian (ASR)", False, merged_asr),
        ):
            if not segs_list and key != "ocr":
                continue
            ass_p = os.path.join(sub_dir, f"merged_{key}.ass")
            content = build_ass_content(
                segs_list, vw, vh, font_name, font_size, margin_v,
                blur_mode="none", band=band, sub_pos_mode="bottom", outline=3,
            )
            with open(ass_p, "w", encoding="utf-8") as af:
                af.write(content)
            tracks.append((ass_p, title, is_def))

    ffmeta_path = os.path.join(sub_dir, "chapters.ffmeta")
    with open(ffmeta_path, "w", encoding="utf-8") as cf:
        cf.write(build_ffmetadata_chapters(chapter_entries))

    list_path = os.path.join(sub_dir, "softsub_concat.txt")
    _write_concat_list(list_path, concat_paths)
    fonts = find_noto_sans_fonts() if sub_codec == "ass" else None
    print(f"[merge] mux softsub MKV {len(concat_paths)} episode, {len(tracks)} track {sub_codec.upper()}, {len(chapter_entries)} chapter...", flush=True)
    ok_mux, mux_err = mux_softsub_mkv(
        ["-f", "concat", "-safe", "0", "-i", list_path],
        out_merged_mkv,
        tracks,
        chapter_meta_path=ffmeta_path,
        font_paths=fonts,
        sub_codec=sub_codec,
    )
    if not ok_mux:
        raise RuntimeError(f"mux softsub MKV gagal: {mux_err[-400:]}")
    for tmp_p in norm_temp_files:
        try:
            if os.path.isfile(tmp_p):
                os.remove(tmp_p)
        except OSError:
            pass
    print("[merge-vid] Video maraton softsub MKV selesai:", out_merged_mkv)
    if callable(globals().get("sync_active_series_done")):
        sync_active_series_done("merge_vid")


if globals().get("MAX_EPISODES", 200) != 0 and callable(globals().get("require_series_selected")):
    require_series_selected("merge_vid")

if MERGE_ALL_VIDEOS:
    _out_fmt = str(globals().get("OUTPUT_FORMAT", "hardsub") or "hardsub").lower()
    if _out_fmt == "softsub":
        _merge_softsub_mkv()
    else:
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
                    norm_dir = scratch_dir("merge_norm")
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
