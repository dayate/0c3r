import json
import os
import re
import shutil

if "list_episode_videos" not in globals() or "sanitize_title_name" not in globals():
    from shared.srt_utils import (
        VIDEO_EXTS,
        episode_number_prefix,
        list_episode_videos,
        natural_key,
        rendered_episode_filename,
        resolve_existing_path,
        sanitize_title_name,
    )

INPUT_BUCKETS = ("WAITING", "ON-PROGRESS", "DONE")
OUTPUT_BUCKETS = ("ON-PROGRESS", "DONE")
STATUS_ORDER = {"ON-PROGRESS": 0, "WAITING": 1, "DONE": 2}
SERIES_PLACEHOLDER = "__UNSELECTED__"


def _is_bucket_name(name):
    return str(name or "").strip().upper() in INPUT_BUCKETS


def _has_direct_video_files(directory):
    if not directory or not os.path.isdir(directory):
        return False
    try:
        for entry in os.listdir(directory):
            if entry.startswith("."):
                continue
            p = os.path.join(directory, entry)
            if os.path.isfile(p) and entry.lower().endswith(VIDEO_EXTS):
                return True
    except OSError:
        return False
    return False


def _payload_has_incomplete_tr(payload):
    if not isinstance(payload, dict):
        return True
    for seg in payload.get("segments", []):
        if seg.get("drop"):
            continue
        zh = (seg.get("text_zh") or "").strip()
        if zh and not (seg.get("text_id") or "").strip():
            return True
    return False


def _has_incomplete_tr_json(ep_json):
    try:
        with open(ep_json, encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return True
    return _payload_has_incomplete_tr(payload)


def _scan_dir_files(directory):
    all_names = set()
    nonempty_names = set()
    if not directory or not os.path.isdir(directory):
        return all_names, nonempty_names
    try:
        with os.scandir(directory) as it:
            for entry in it:
                try:
                    if not entry.is_file():
                        continue
                    name = entry.name
                    all_names.add(name)
                    if entry.stat().st_size > 0:
                        nonempty_names.add(name)
                except OSError:
                    continue
    except OSError:
        pass
    return all_names, nonempty_names


def _nonempty_file(path):
    try:
        return os.path.isfile(path) and os.path.getsize(path) > 0
    except OSError:
        return False


def _output_has_work_artifacts(out_dir):
    if not out_dir or not os.path.isdir(out_dir):
        return False
    for fn in ("drama_context.yaml", "roi_preview.jpg", "translation_cache.json", "translation_cache_prov.json"):
        if _nonempty_file(os.path.join(out_dir, fn)):
            return True
    per_ep = os.path.join(out_dir, "per_episode")
    if os.path.isdir(per_ep):
        try:
            for fn in os.listdir(per_ep):
                if fn.endswith(("_ocr.json", "_zh.srt", "_id.srt", "_review.json")) and _nonempty_file(os.path.join(per_ep, fn)):
                    return True
        except OSError:
            pass
    hard_dir = os.path.join(out_dir, "episodes_hardsub_id")
    if os.path.isdir(hard_dir):
        try:
            for fn in os.listdir(hard_dir):
                if fn.lower().endswith(".mp4") and not fn.startswith(".") and _nonempty_file(os.path.join(hard_dir, fn)):
                    return True
        except OSError:
            pass
    merged_dir = os.path.join(out_dir, "merged")
    if os.path.isdir(merged_dir):
        try:
            for fn in os.listdir(merged_dir):
                if _nonempty_file(os.path.join(merged_dir, fn)):
                    return True
        except OSError:
            pass
    chunks_dir = os.path.join(out_dir, "work", "chunks")
    if os.path.isdir(chunks_dir):
        try:
            for _root, _dirs, files in os.walk(chunks_dir):
                for fn in files:
                    if fn.endswith(".json"):
                        return True
        except OSError:
            pass
    return False


def _read_context_field(out_dir, field):
    if not out_dir or not field:
        return ""
    ctx_path = os.path.join(out_dir, "drama_context.yaml")
    if not os.path.isfile(ctx_path):
        return ""
    try:
        import yaml
        with open(ctx_path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if isinstance(data, dict):
            return str(data.get(field) or "").strip()
    except Exception:
        pass
    try:
        txt = open(ctx_path, encoding="utf-8", errors="replace").read()
        m = re.search(rf"(?m)^{re.escape(field)}\s*:\s*(.+)$", txt)
        if m:
            return m.group(1).strip().strip("'\"")
    except OSError:
        pass
    return ""


def inspect_series_progress(input_dir, output_dir, videos=None, fast_done=False):
    vids = list(videos) if videos is not None else (
        list_episode_videos(input_dir, max_episodes=None) if input_dir and os.path.isdir(input_dir) else []
    )
    total_eps = len(vids)
    has_artifacts = _output_has_work_artifacts(output_dir)

    if not output_dir or not os.path.isdir(output_dir) or not has_artifacts:
        return {
            "status": "WAITING",
            "total_eps": total_eps,
            "ocr_done": 0,
            "tr_done": 0,
            "render_done": 0,
            "review_count": 0,
            "merged_srt": False,
            "merged_video": False,
            "has_artifacts": False,
        }

    per_ep = os.path.join(output_dir, "per_episode")
    hard_dir = os.path.join(output_dir, "episodes_hardsub_id")
    merged_dir = os.path.join(output_dir, "merged")

    per_ep_all, per_ep_nonempty = _scan_dir_files(per_ep)
    _, hard_nonempty = _scan_dir_files(hard_dir)
    _, merged_nonempty = _scan_dir_files(merged_dir)

    merged_srt = (
        ("merged_all_id.srt" in merged_nonempty)
        or any(fn.endswith((" - Full ID.srt", " - Full ID (OCR).srt")) for fn in merged_nonempty)
    )
    merged_video_softsub = (
        ("merged_all_episodes_id_softsub.mkv" in merged_nonempty)
        or any(fn.endswith((" - Full ID Softsub.mkv", "_id_softsub.mkv")) for fn in merged_nonempty)
    )
    merged_video_hardsub = (
        ("merged_all_episodes_id_hardsub.mp4" in merged_nonempty)
        or any(fn.endswith((" - Full ID Hardsub.mp4", "_id_hardsub.mp4")) for fn in merged_nonempty)
    )
    merged_video = merged_video_softsub or merged_video_hardsub
    merged_complete = merged_video_softsub or (merged_srt and merged_video_hardsub)

    ctx_title = sanitize_title_name(
        _read_context_field(output_dir, "title_id")
        or _read_context_field(output_dir, "title_zh")
        or os.path.basename(os.path.abspath(output_dir))
    )

    def _has_rendered(stem, idx):
        if merged_video_softsub:
            return True
        if f"{stem}_id_hardsub.mp4" in hard_nonempty or f"{stem}_id_softsub.mkv" in hard_nonempty:
            return True
        if ctx_title and rendered_episode_filename(stem, title=ctx_title, index=idx) in hard_nonempty:
            return True
        ep_num = episode_number_prefix(stem, index=idx)
        if ep_num:
            prefix = f"{ep_num} - "
            if any(fn.startswith(prefix) and fn.lower().endswith((".mp4", ".mkv")) for fn in hard_nonempty):
                return True
        return False

    stems = [os.path.splitext(os.path.basename(vp))[0] for vp in vids]
    if fast_done and total_eps > 0 and merged_complete:
        if all(
            f"{stem}_ocr.json" in per_ep_nonempty
            and f"{stem}_id.srt" in per_ep_nonempty
            and _has_rendered(stem, idx)
            and f"{stem}_review.json" not in per_ep_all
            for idx, stem in enumerate(stems, 1)
        ):
            return {
                "status": "DONE",
                "total_eps": total_eps,
                "ocr_done": total_eps,
                "tr_done": total_eps,
                "render_done": total_eps,
                "review_count": 0,
                "merged_srt": merged_srt,
                "merged_video": True,
                "has_artifacts": True,
            }

    ocr_done = tr_done = render_done = review_count = 0
    for idx, stem in enumerate(stems, 1):
        ep_json_name = f"{stem}_ocr.json"
        id_srt_name = f"{stem}_id.srt"
        rev_json_name = f"{stem}_review.json"

        payload = None
        ocr_ok = ep_json_name in per_ep_nonempty
        if ocr_ok:
            try:
                with open(os.path.join(per_ep, ep_json_name), encoding="utf-8") as f:
                    payload = json.load(f)
            except Exception:
                ocr_ok = False
        if ocr_ok:
            ocr_done += 1

        has_rev = rev_json_name in per_ep_all
        if has_rev:
            review_count += 1
        if ocr_ok and not has_rev and (id_srt_name in per_ep_nonempty) and not _payload_has_incomplete_tr(payload):
            tr_done += 1

        if _has_rendered(stem, idx):
            render_done += 1

    is_done = (
        total_eps > 0
        and ocr_done == total_eps
        and tr_done == total_eps
        and render_done == total_eps
        and review_count == 0
        and merged_complete
    )
    status = "DONE" if is_done else "ON-PROGRESS"
    return {
        "status": status,
        "total_eps": total_eps,
        "ocr_done": ocr_done,
        "tr_done": tr_done,
        "render_done": render_done,
        "review_count": review_count,
        "merged_srt": merged_srt,
        "merged_video": merged_video,
        "has_artifacts": True,
    }


def format_series_label(entry):
    st = entry.get("status", "WAITING")
    name = entry.get("name", "")
    tot = int(entry.get("total_eps") or 0)
    prefix = "[KONFLIK] " if entry.get("conflict") else ""
    if st == "DONE":
        return f"{prefix}[DONE] {name} ({tot}/{tot} ep · merged)"
    if st == "WAITING":
        return f"{prefix}[WAITING] {name} ({tot} ep)"
    ocr_d = int(entry.get("ocr_done") or 0)
    tr_d = int(entry.get("tr_done") or 0)
    rn_d = int(entry.get("render_done") or 0)
    return f"{prefix}[ON-PROGRESS] {name} ({tot} ep | OCR {ocr_d} · TR {tr_d} · RN {rn_d})"


def find_bucketed_series_dir(root, name, buckets=INPUT_BUCKETS):
    if not root or not name:
        return None
    root = resolve_existing_path(root)
    if not os.path.isdir(root):
        return None
    low = name.strip().lower()
    for b in buckets:
        bdir = os.path.join(root, b)
        if not os.path.isdir(bdir):
            continue
        try:
            for e in os.listdir(bdir):
                p = os.path.join(bdir, e)
                if os.path.isdir(p) and e.lower() == low:
                    return p
        except OSError:
            continue
    return None


def _find_output_candidates(output_root, name):
    out_root = resolve_existing_path(output_root)
    if not out_root or not os.path.isdir(out_root) or not name:
        return []
    low = name.strip().lower()
    hits = []
    for bucket in ("ON-PROGRESS", "DONE", "WAITING"):
        bdir = os.path.join(out_root, bucket)
        if not os.path.isdir(bdir):
            continue
        try:
            for e in os.listdir(bdir):
                p = os.path.join(bdir, e)
                if os.path.isdir(p) and e.lower() == low:
                    hits.append((bucket, p))
        except OSError:
            continue
    try:
        for e in os.listdir(out_root):
            if _is_bucket_name(e):
                continue
            p = os.path.join(out_root, e)
            if os.path.isdir(p) and e.lower() == low:
                hits.append(("ROOT", p))
    except OSError:
        pass
    if not hits:
        for bucket in ("ON-PROGRESS", "DONE"):
            bdir = os.path.join(out_root, bucket)
            if not os.path.isdir(bdir):
                continue
            try:
                for e in os.listdir(bdir):
                    p = os.path.join(bdir, e)
                    if os.path.isdir(p) and _read_context_field(p, "source_folder").lower() == low:
                        hits.append((bucket, p))
            except OSError:
                continue
    return hits


def _find_input_series_entries(input_root, kaggle_mode=False):
    in_root = resolve_existing_path(input_root)
    if not in_root or not os.path.isdir(in_root):
        return []

    raw = []
    if kaggle_mode:
        try:
            top_dirs = sorted(
                (d for d in os.listdir(in_root)
                 if not d.startswith(".") and os.path.isdir(os.path.join(in_root, d))),
                key=lambda s: s.lower(),
            )
        except OSError:
            top_dirs = []
        sub_candidates = []
        for slug in top_dirs:
            slug_dir = os.path.join(in_root, slug)
            if _has_direct_video_files(slug_dir):
                vids = list_episode_videos(slug_dir, max_episodes=None)
                if vids:
                    raw.append({
                        "name": slug,
                        "key": slug,
                        "input_dir": slug_dir,
                        "input_bucket": "KAGGLE",
                        "videos": vids,
                        "slug": slug,
                    })
                continue
            try:
                subs = sorted(
                    (s for s in os.listdir(slug_dir)
                     if not s.startswith(".") and os.path.isdir(os.path.join(slug_dir, s))),
                    key=lambda s: s.lower(),
                )
            except OSError:
                subs = []
            for sub in subs:
                sub_dir = os.path.join(slug_dir, sub)
                vids = list_episode_videos(sub_dir, max_episodes=None)
                if vids:
                    sub_candidates.append({
                        "name": sub,
                        "slug": slug,
                        "input_dir": sub_dir,
                        "input_bucket": "KAGGLE",
                        "videos": vids,
                    })
        name_counts = {}
        for item in sub_candidates:
            k = item["name"].lower()
            name_counts[k] = name_counts.get(k, 0) + 1
        for item in sub_candidates:
            if name_counts.get(item["name"].lower(), 0) > 1:
                disp = f"{item['slug']}/{item['name']}"
                item["name"] = disp
                item["key"] = disp
            else:
                item["key"] = item["name"]
            raw.append(item)
        return raw

    by_key = {}
    for bucket in INPUT_BUCKETS:
        bdir = os.path.join(in_root, bucket)
        if not os.path.isdir(bdir):
            continue
        try:
            subs = sorted(
                (s for s in os.listdir(bdir)
                 if not s.startswith(".") and os.path.isdir(os.path.join(bdir, s))),
                key=lambda s: s.lower(),
            )
        except OSError:
            subs = []
        for sub in subs:
            sdir = os.path.join(bdir, sub)
            vids = list_episode_videos(sdir, max_episodes=None)
            if not vids:
                continue
            by_key.setdefault(sub.lower(), []).append({
                "name": sub,
                "key": sub,
                "input_dir": sdir,
                "input_bucket": bucket,
                "videos": vids,
            })

    try:
        root_subs = sorted(
            (s for s in os.listdir(in_root)
             if not s.startswith(".") and not _is_bucket_name(s) and os.path.isdir(os.path.join(in_root, s))),
            key=lambda s: s.lower(),
        )
    except OSError:
        root_subs = []
    for sub in root_subs:
        sdir = os.path.join(in_root, sub)
        vids = list_episode_videos(sdir, max_episodes=None)
        if not vids:
            continue
        by_key.setdefault(sub.lower(), []).append({
            "name": sub,
            "key": sub,
            "input_dir": sdir,
            "input_bucket": "ROOT",
            "videos": vids,
        })

    for _k, cands in by_key.items():
        if len(cands) == 1:
            cands[0]["input_conflict"] = False
            raw.append(cands[0])
        else:
            pri = {"ON-PROGRESS": 0, "DONE": 1, "WAITING": 2, "ROOT": 3}
            cands_sorted = sorted(cands, key=lambda x: pri.get(x["input_bucket"], 9))
            chosen = dict(cands_sorted[0])
            chosen["input_conflict"] = True
            chosen["conflict_paths"] = [c["input_dir"] for c in cands_sorted]
            raw.append(chosen)
    return raw


def discover_series(input_root, output_root, kaggle_mode=False, target_names=None):
    in_entries = _find_input_series_entries(input_root, kaggle_mode=kaggle_mode)
    if target_names:
        targets = {str(t).lower() for t in target_names}
        in_entries = [
            e for e in in_entries
            if e["name"].lower() in targets or e["key"].lower() in targets
        ]
    out_root = resolve_existing_path(output_root)
    results = []

    for item in in_entries:
        name = item["name"]
        out_cands = _find_output_candidates(out_root, name)
        out_conflict = len(out_cands) > 1
        out_dir = ""
        out_bucket = ""
        if out_cands:
            pri_o = {"ON-PROGRESS": 0, "DONE": 1, "ROOT": 2, "WAITING": 3}
            best_b, best_p = sorted(out_cands, key=lambda x: pri_o.get(x[0], 9))[0]
            out_bucket, out_dir = best_b, best_p

        is_done_bucket = (item.get("input_bucket") == "DONE" and out_bucket == "DONE")
        prog = inspect_series_progress(
            item["input_dir"], out_dir, videos=item["videos"], fast_done=is_done_bucket
        )
        conflict = bool(item.get("input_conflict") or out_conflict)
        entry = {
            "name": name,
            "key": item["key"],
            "input_dir": item["input_dir"],
            "input_bucket": item["input_bucket"],
            "output_dir": out_dir,
            "output_bucket": out_bucket,
            "conflict": conflict,
            "conflict_paths": list(item.get("conflict_paths") or []) + (
                [p for _, p in out_cands] if out_conflict else []
            ),
            **prog,
        }
        entry["label"] = format_series_label(entry)
        results.append(entry)

    results.sort(key=lambda e: (STATUS_ORDER.get(e["status"], 9), e["name"].lower()))
    return results


def filter_series_entries(entries, status_filter="Semua"):
    sf = str(status_filter or "Semua").strip()
    if sf.startswith("Aktif"):
        return [e for e in entries if e.get("status") in ("ON-PROGRESS", "WAITING")]
    if sf in ("ON-PROGRESS", "WAITING", "DONE"):
        return [e for e in entries if e.get("status") == sf]
    return list(entries)


def _safe_move_dir(src, dst):
    if not src or not dst:
        return False
    src_abs = os.path.abspath(src)
    dst_abs = os.path.abspath(dst)
    if src_abs == dst_abs:
        return False
    if not os.path.isdir(src_abs) or os.path.exists(dst_abs):
        return False
    os.makedirs(os.path.dirname(dst_abs), exist_ok=True)
    shutil.move(src_abs, dst_abs)
    return True


def sync_series_buckets(input_root, output_root, kaggle_mode=False,
                        move_input=True, move_output=True, log_fn=None, target_names=None):
    _log = log_fn or (lambda _m: None)
    in_root = resolve_existing_path(input_root)
    out_root = resolve_existing_path(output_root)

    if move_input and not kaggle_mode and in_root and os.path.isdir(in_root):
        for b in INPUT_BUCKETS:
            os.makedirs(os.path.join(in_root, b), exist_ok=True)
    if move_output and out_root:
        for b in OUTPUT_BUCKETS:
            os.makedirs(os.path.join(out_root, b), exist_ok=True)

    entries = discover_series(in_root, out_root, kaggle_mode=kaggle_mode, target_names=target_names)
    targets = {t.lower() for t in target_names} if target_names else None
    moved_input, moved_output, conflicts = [], [], []

    for ent in entries:
        if targets is not None and ent["name"].lower() not in targets and ent["key"].lower() not in targets:
            continue
        if ent.get("conflict"):
            msg = f"[sync] KONFLIK '{ent['name']}': ada di >1 bucket ({ent.get('conflict_paths')}), dilewati"
            _log(msg)
            conflicts.append(ent["name"])
            continue

        st = ent["status"]
        name = ent["name"]

        if move_input and not kaggle_mode and in_root and os.path.isdir(in_root):
            want_in = os.path.join(in_root, st, name)
            cur_in = ent["input_dir"]
            if os.path.abspath(cur_in) != os.path.abspath(want_in):
                if _safe_move_dir(cur_in, want_in):
                    _log(f"[sync] input '{name}': {ent['input_bucket']} -> {st}")
                    moved_input.append((name, ent["input_bucket"], st))
                else:
                    _log(f"[sync] input '{name}' gagal pindah ke {st} (target sudah ada), dilewati")
                    conflicts.append(name)

        if move_output and out_root:
            cur_out = ent.get("output_dir") or ""
            if st in OUTPUT_BUCKETS and cur_out and os.path.isdir(cur_out):
                want_out = os.path.join(out_root, st, name)
                if os.path.abspath(cur_out) != os.path.abspath(want_out):
                    if _safe_move_dir(cur_out, want_out):
                        _log(f"[sync] output '{name}': {ent.get('output_bucket') or 'ROOT'} -> {st}")
                        moved_output.append((name, ent.get("output_bucket") or "ROOT", st))
                    else:
                        _log(f"[sync] output '{name}' gagal pindah ke {st} (target sudah ada), dilewati")
                        conflicts.append(name)

    refreshed = (
        discover_series(in_root, out_root, kaggle_mode=kaggle_mode, target_names=target_names)
        if (moved_input or moved_output)
        else entries
    )
    return {
        "entries": refreshed,
        "moved_input": moved_input,
        "moved_output": moved_output,
        "conflicts": conflicts,
    }


def promote_series_to_on_progress(name, input_root, output_root, input_dir, output_dir,
                                  kaggle_mode=False, log_fn=None):
    _log = log_fn or (lambda _m: None)
    in_root = resolve_existing_path(input_root)
    out_root = resolve_existing_path(output_root)
    cur_in = resolve_existing_path(input_dir)
    cur_out = output_dir
    moved_in = False

    if not kaggle_mode and name and in_root and os.path.isdir(in_root) and cur_in and os.path.isdir(cur_in):
        parent_name = os.path.basename(os.path.dirname(os.path.abspath(cur_in))).upper()
        if parent_name in ("WAITING", os.path.basename(os.path.abspath(in_root)).upper()):
            want_in = os.path.join(in_root, "ON-PROGRESS", name)
            os.makedirs(os.path.dirname(want_in), exist_ok=True)
            if _safe_move_dir(cur_in, want_in):
                _log(f"[sync] '{name}': input {parent_name} -> ON-PROGRESS")
                cur_in = want_in
                moved_in = True

    if name and out_root:
        done_cand = find_bucketed_series_dir(out_root, name, buckets=("DONE",))
        if done_cand and os.path.isdir(done_cand):
            cur_out = done_cand
        else:
            on_prog_dir = find_bucketed_series_dir(out_root, name, buckets=("ON-PROGRESS",))
            if on_prog_dir:
                cur_out = on_prog_dir
            else:
                legacy_root = os.path.join(out_root, name)
                want_out = os.path.join(out_root, "ON-PROGRESS", name)
                if os.path.isdir(legacy_root) and os.path.abspath(legacy_root) != os.path.abspath(want_out):
                    os.makedirs(os.path.dirname(want_out), exist_ok=True)
                    if _safe_move_dir(legacy_root, want_out):
                        _log(f"[sync] '{name}': output ROOT -> ON-PROGRESS")
                        cur_out = want_out
                if not cur_out or not os.path.isdir(cur_out):
                    os.makedirs(want_out, exist_ok=True)
                    cur_out = want_out

    return cur_in, cur_out, moved_in


def _name_taken_elsewhere(cand_name, input_root, output_root, cur_in_abs, cur_out_abs):
    low = cand_name.lower()
    if input_root and os.path.isdir(input_root):
        for b in INPUT_BUCKETS:
            bdir = os.path.join(input_root, b)
            if not os.path.isdir(bdir):
                continue
            try:
                for e in os.listdir(bdir):
                    p = os.path.abspath(os.path.join(bdir, e))
                    if os.path.isdir(p) and e.lower() == low and p != cur_in_abs:
                        return True
            except OSError:
                pass
    if output_root and os.path.isdir(output_root):
        for b in ("ON-PROGRESS", "DONE", "WAITING"):
            bdir = os.path.join(output_root, b)
            if not os.path.isdir(bdir):
                continue
            try:
                for e in os.listdir(bdir):
                    p = os.path.abspath(os.path.join(bdir, e))
                    if os.path.isdir(p) and e.lower() == low and p != cur_out_abs:
                        return True
            except OSError:
                pass
    return False


def rename_series_dirs(old_name, new_name, input_root, output_root, input_dir, output_dir,
                       kaggle_mode=False, log_fn=None):
    """Safely rename both input and output series folders to the resolved title."""
    _log = log_fn or (lambda _m: None)
    old_s = str(old_name or "").strip()
    clean = sanitize_title_name(new_name)
    if not clean or clean.lower() == old_s.lower():
        return old_s, input_dir, output_dir, False

    in_root = resolve_existing_path(input_root) if input_root else ""
    out_root = resolve_existing_path(output_root) if output_root else ""
    cur_in_abs = os.path.abspath(input_dir) if input_dir else ""
    cur_out_abs = os.path.abspath(output_dir) if output_dir else ""

    final_name = clean
    suffix_n = 2
    while _name_taken_elsewhere(final_name, in_root, out_root, cur_in_abs, cur_out_abs):
        final_name = sanitize_title_name(f"{clean} ({suffix_n})")
        suffix_n += 1

    new_in = input_dir
    new_out = output_dir
    moved_out = False

    if cur_out_abs and os.path.isdir(cur_out_abs):
        cand_out = os.path.join(os.path.dirname(cur_out_abs), final_name)
        if os.path.abspath(cand_out) != cur_out_abs:
            if not _safe_move_dir(cur_out_abs, cand_out):
                return old_s, input_dir, output_dir, False
            new_out = cand_out
            moved_out = True
    elif cur_out_abs:
        new_out = os.path.join(os.path.dirname(cur_out_abs), final_name)

    if not kaggle_mode and cur_in_abs and os.path.isdir(cur_in_abs):
        cand_in = os.path.join(os.path.dirname(cur_in_abs), final_name)
        if os.path.abspath(cand_in) != cur_in_abs:
            if not _safe_move_dir(cur_in_abs, cand_in):
                if moved_out:
                    _safe_move_dir(new_out, cur_out_abs)
                return old_s, input_dir, output_dir, False
            new_in = cand_in

    _log(f"[rename] '{old_s}' -> '{final_name}'")
    return final_name, new_in, new_out, True


