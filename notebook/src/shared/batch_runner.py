import contextlib
import json
import os
import threading
import time

if "list_episode_videos" not in globals() or "find_rendered_episode_path" not in globals():
    from shared.srt_utils import (
        find_rendered_episode_path,
        list_episode_videos,
        resolve_series_title,
    )
if "cleanup_local_episodes" not in globals():
    from shared.media import cleanup_local_episodes

BATCH_ALL_STAGES = ("calibrate", "ocr", "translate", "render", "merge_srt", "merge_vid")
BATCH_DEFAULT_STAGES = BATCH_ALL_STAGES
BATCH_VALID_ORDERS = ("series_first", "stage_first")


def normalize_batch_stages(stages):
    """Validate and normalize stage selection into canonical pipeline order."""
    if stages is None:
        return list(BATCH_DEFAULT_STAGES)
    if isinstance(stages, str):
        raw_items = [s.strip().lower() for s in stages.split(",") if s.strip()]
    else:
        raw_items = [str(s or "").strip().lower() for s in stages if str(s or "").strip()]
    if not raw_items:
        return []
    invalid = [s for s in raw_items if s not in BATCH_ALL_STAGES]
    if invalid:
        raise ValueError(
            f"Stage batch tidak valid: {', '.join(invalid)} "
            f"(pilihan: {', '.join(BATCH_ALL_STAGES)})"
        )
    wanted = set(raw_items)
    return [s for s in BATCH_ALL_STAGES if s in wanted]


def resolve_batch_queue(entries, selection, include_done=False):
    """Resolve user batch selection against discovered series entries."""
    warnings = []
    valid_entries = [e for e in (entries or ()) if not e.get("conflict")]
    conflict_warnings = [
        f"lewati '{e.get('name') or e.get('key')}': konflik bucket"
        for e in (entries or ())
        if e.get("conflict")
    ]

    if selection is None or (isinstance(selection, str) and selection.strip().upper() == "ALL_ACTIVE"):
        chosen = [
            e for e in valid_entries
            if include_done or e.get("status") in ("ON-PROGRESS", "WAITING")
        ]
        return chosen, conflict_warnings

    if isinstance(selection, str) and selection.strip().upper() == "ALL_WAITING":
        chosen = [
            e for e in valid_entries
            if e.get("status") == "WAITING"
        ]
        return chosen, conflict_warnings

    if isinstance(selection, str) and selection.strip().upper() == "ALL":
        return list(valid_entries), conflict_warnings

    req_list = [selection] if isinstance(selection, str) else list(selection or ())
    by_lookup = {}
    for e in valid_entries:
        for k in (e.get("key"), e.get("name")):
            if k:
                by_lookup[str(k).strip().lower()] = e
    conflicted_lookup = {
        str(k).strip().lower(): e
        for e in (entries or ())
        if e.get("conflict")
        for k in (e.get("key"), e.get("name"))
        if k
    }

    chosen = []
    seen_keys = set()
    for raw in req_list:
        token = str(raw or "").strip()
        if not token:
            continue
        low = token.lower()
        if low in conflicted_lookup:
            warnings.append(f"lewati '{token}': konflik bucket")
            continue
        hit = by_lookup.get(low)
        if not hit:
            warnings.append(f"series '{token}' tidak ditemukan")
            continue
        k = (hit.get("key") or hit.get("name") or "").lower()
        if k not in seen_keys:
            seen_keys.add(k)
            chosen.append(hit)
    return chosen, warnings


def reset_series_transient_state(ns):
    """Reset per-series counters and caches in the notebook namespace."""
    ns["STAGE_TIMES"] = {
        "extract": 0.0,
        "ocr": 0.0,
        "whisper": 0.0,
        "rescan": 0.0,
        "fusi": 0.0,
        "translate": 0.0,
        "render": 0.0,
    }
    ns["_PIPELINE_T0"] = time.time()
    ns["DROPPED"] = {}
    ns["LINES"] = {}
    ns["FAILED_EPISODES"] = []
    if isinstance(ns.get("_SHAPE_CACHE"), dict):
        ns["_SHAPE_CACHE"].clear()


def _ep_has_missing_translation(ep_json):
    try:
        with open(ep_json, encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return True
    if not isinstance(payload, dict):
        return True
    for seg in payload.get("segments", []):
        if seg.get("drop"):
            continue
        zh = (seg.get("text_zh") or "").strip()
        if zh and not (seg.get("text_id") or "").strip():
            return True
    return False


def check_series_completeness(ns, require_ocr=True, require_translate=True, require_render=True):
    """Verify per-episode artifacts for the currently selected series."""
    ep_dir = ns.get("EPISODES_DIR") or ""
    per_ep_dir = ns.get("PER_EP_DIR") or ""
    hardsub_dir = ns.get("HARDSUB_EP_DIR") or ""
    max_eps = ns.get("MAX_EPISODES", 200)
    videos = list_episode_videos(ep_dir, max_eps) if ep_dir else []
    if not videos:
        return {
            "ok": False,
            "total": 0,
            "missing_ocr": [],
            "missing_translate": [],
            "missing_render": [],
            "reason": "no_videos",
        }

    _title = resolve_series_title(ns.get("DRAMA_CONTEXT"), ns.get("DRAMA_NAME", ""))
    missing_ocr, missing_tr, missing_render = [], [], []
    for idx, vp in enumerate(videos, 1):
        stem = os.path.splitext(os.path.basename(vp))[0]
        ep_json = os.path.join(per_ep_dir, f"{stem}_ocr.json")
        id_srt = os.path.join(per_ep_dir, f"{stem}_id.srt")
        rev_json = os.path.join(per_ep_dir, f"{stem}_review.json")

        ocr_bad = not os.path.isfile(ep_json)
        if not ocr_bad:
            try:
                with open(ep_json, encoding="utf-8") as f:
                    json.load(f)
            except Exception:
                ocr_bad = True
        if ocr_bad:
            if require_ocr:
                missing_ocr.append(vp)
            continue

        if require_translate:
            if os.path.exists(rev_json) or not os.path.isfile(id_srt) or _ep_has_missing_translation(ep_json):
                missing_tr.append(vp)
                continue

        if require_render:
            out_fmt = str(ns.get("OUTPUT_FORMAT", "hardsub") or "hardsub").lower()
            keep_ep_mkv = bool(ns.get("KEEP_PER_EPISODE_MKV", False))
            if out_fmt == "softsub" and not keep_ep_mkv:
                sub_codec = str(ns.get("SOFTSUB_CODEC", "srt") or "srt").lower()
                req_sub = os.path.join(per_ep_dir, f"{stem}_id.ass") if sub_codec == "ass" else id_srt
                if not os.path.isfile(req_sub):
                    missing_render.append(vp)
            elif not find_rendered_episode_path(hardsub_dir, stem, title=_title, index=idx):
                missing_render.append(vp)

    ok = (
        (not missing_ocr if require_ocr else True)
        and (not missing_tr if require_translate else True)
        and (not missing_render if require_render else True)
    )
    return {
        "ok": ok,
        "total": len(videos),
        "missing_ocr": missing_ocr,
        "missing_translate": missing_tr,
        "missing_render": missing_render,
        "reason": "" if ok else "incomplete_episodes",
    }


def _write_batch_summary_atomic(path, payload):
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _fmt_bytes(num_bytes):
    b = float(num_bytes or 0)
    if b <= 0:
        return "0 B"
    for unit in ("B", "KB", "MB", "GB"):
        if b < 1024.0 or unit == "GB":
            return f"{b:.1f} {unit}" if unit != "B" else f"{int(b)} B"
        b /= 1024.0
    return f"{int(num_bytes)} B"


def _fmt_dur(sec):
    s = max(0.0, float(sec or 0.0))
    if s < 60.0:
        return f"{s:.1f}s"
    total_s = int(round(s))
    m, rem_s = divmod(total_s, 60)
    if m < 60:
        return f"{m}m {rem_s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {rem_s:02d}s"


def _print_batch_summary(summary):
    print("\n" + "=" * 70, flush=True)
    print("RINGKASAN BATCH MODE", flush=True)
    print(
        f"Order: {summary.get('order')} | Stages: {', '.join(summary.get('stages') or ())} | "
        f"Total waktu: {_fmt_dur(summary.get('elapsed_s', 0.0))}",
        flush=True,
    )
    print("=" * 70, flush=True)
    for w in summary.get("warnings") or ():
        print(f"[batch] PERINGATAN: {w}", flush=True)
    headers = ("Series", "Status", "Stages", "Waktu", "Local Freed", "Catatan")
    rows = []
    for rec in summary.get("series") or ():
        note = rec.get("error") or ""
        if not note and rec.get("status") == "INCOMPLETE":
            rem = rec.get("retry_remaining") or {}
            note = f"sisa ocr={rem.get('ocr', 0)}, tr={rem.get('translate', 0)}, render={rem.get('render', 0)}"
        elif rec.get("retry_ran") and not note:
            note = "auto-retry OK"
        rows.append((
            str(rec.get("name") or "-"),
            str(rec.get("status") or "-"),
            ",".join(rec.get("stages_done") or ()) or "-",
            _fmt_dur(rec.get("elapsed_s", 0.0)),
            _fmt_bytes(rec.get("freed_local_bytes", 0)),
            note or "-",
        ))
    widths = [max([len(headers[i])] + [len(r[i]) for r in rows]) for i in range(len(headers))]
    fmt_row = lambda cols: " | ".join(cols[i].ljust(widths[i]) if i not in (3, 4) else cols[i].rjust(widths[i]) for i in range(len(headers)))
    print(fmt_row(headers), flush=True)
    print("-+-".join("-" * w for w in widths), flush=True)
    for r in rows:
        print(fmt_row(r), flush=True)


_SUBA_TQDM_PREFIXES = ("[extract]", "[ocr]", "[whisper]", "[funasr]", "[tr]", "[render", "[retry-", "[uji]")


class _BatchTqdm:
    """In-place progress proxy replacing tqdm stderr output during Batch UI runs."""

    def __init__(self, iterable=None, desc="", total=None, mininterval=1.0, on_progress=None, **_kw):
        self._iterable = iterable
        self.desc = str(desc or "")
        if total is None and iterable is not None and hasattr(iterable, "__len__"):
            try:
                total = len(iterable)
            except Exception:
                total = None
        self.total = int(total) if total is not None else 0
        self.n = 0
        self.postfix = ""
        self._mininterval = max(0.5, float(mininterval or 0.5)) if mininterval is None or float(mininterval) > 0 else 0.0
        self._on_progress = on_progress
        self._t0 = time.monotonic()
        self._last_emit = 0.0
        self._closed = False
        self._lock = threading.Lock()
        if self.total > 0:
            self._emit(force=True, done=False)

    def _emit(self, force=False, done=False):
        cb = self._on_progress
        if not callable(cb):
            return
        now = time.monotonic()
        if not force and not done and self._mininterval > 0.0 and (now - self._last_emit) < self._mininterval:
            return
        self._last_emit = now
        elapsed = max(0.0, now - self._t0)
        rate = (self.n / elapsed) if (elapsed > 0.0 and self.n > 0) else 0.0
        rem = max(0, self.total - self.n) if self.total > 0 else 0
        eta = (rem / rate) if (rate > 0.0 and rem > 0) else 0.0
        try:
            cb({
                "desc": self.desc,
                "n": self.n,
                "total": self.total,
                "postfix": self.postfix,
                "elapsed": elapsed,
                "eta": eta,
                "rate": rate,
                "done": bool(done),
            })
        except Exception:
            pass

    def __iter__(self):
        if self._iterable is None:
            return iter(())
        try:
            for item in self._iterable:
                yield item
                self.update(1)
        finally:
            self.close()

    def update(self, n=1):
        with self._lock:
            self.n += int(n or 0)
            self._emit(force=False, done=False)

    def set_postfix_str(self, s="", refresh=False):
        with self._lock:
            self.postfix = str(s or "")
            if refresh:
                self._emit(force=False, done=False)

    def close(self):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._emit(force=True, done=True)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


@contextlib.contextmanager
def _patch_tqdm_for_batch(ns, progress_cb):
    if progress_cb is None:
        yield
        return
    try:
        import tqdm as _tqdm_mod
    except Exception:
        yield
        return

    orig_cls = _tqdm_mod.tqdm
    had_ns_tqdm = "tqdm" in ns
    orig_ns_tqdm = ns.get("tqdm")

    # Pengganti harus berupa kelas, bukan fungsi: library lain (mis.
    # huggingface_hub.file_download) mengevaluasi anotasi `base_tqdm | None`
    # saat import, dan fungsi | None meledak dengan TypeError.
    class _BatchBar(_BatchTqdm):
        def __init__(self, *args, **kwargs):
            desc = kwargs.get("desc")
            if desc is None and len(args) >= 2:
                desc = args[1]
            if str(desc or "").strip().startswith(_SUBA_TQDM_PREFIXES):
                kwargs.setdefault("on_progress", progress_cb)
            else:
                kwargs["on_progress"] = None
            super().__init__(*args, **kwargs)

    _tqdm_mod.tqdm = _BatchBar
    if had_ns_tqdm:
        ns["tqdm"] = _BatchBar
    try:
        yield
    finally:
        _tqdm_mod.tqdm = orig_cls
        if had_ns_tqdm:
            ns["tqdm"] = orig_ns_tqdm
        else:
            ns.pop("tqdm", None)


def _emit_status(status_cb, payload):
    if callable(status_cb):
        try:
            status_cb(payload)
        except Exception:
            pass


def _stop_active_debug_log(ns):
    stop_fn = ns.get("stop_debug_log")
    if callable(stop_fn):
        try:
            stop_fn(quiet=True)
        except TypeError:
            try:
                stop_fn()
            except Exception:
                pass
        except Exception:
            pass


def run_batch_pipeline(
    ns,
    selection="ALL_ACTIVE",
    order="series_first",
    stages=None,
    auto_retry=True,
    clean_local=True,
    include_done=False,
    stage_runner=None,
    cleanup_fn=None,
    summary_path=None,
    progress_cb=None,
    status_cb=None,
    print_summary=True,
    emit_done=True,
    series_index_offset=0,
    series_total_override=None,
):
    """Run selected Suba pipeline stages across multiple series sequentially."""
    if order not in BATCH_VALID_ORDERS:
        raise ValueError(f"BATCH_ORDER tidak valid: '{order}' (pilihan: {', '.join(BATCH_VALID_ORDERS)})")
    stage_list = normalize_batch_stages(stages)

    if not ns.get("_SERIES_ENTRIES") and callable(ns.get("sync_all_series")):
        ns["sync_all_series"](quiet=True)
    entries = ns.get("_SERIES_ENTRIES") or []
    queue, warnings = resolve_batch_queue(entries, selection, include_done=include_done)

    t_batch0 = time.time()
    if not queue:
        print("[batch] Tidak ada series yang dipilih/ditemukan untuk dijalankan.", flush=True)
        for w in warnings:
            print(f"[batch] PERINGATAN: {w}", flush=True)
        return {
            "order": order,
            "stages": stage_list,
            "series": [],
            "warnings": warnings,
            "elapsed_s": 0.0,
        }

    if stage_runner is None:
        import nb_runtime
        stage_runner = nb_runtime.run_stage
    if cleanup_fn is None:
        cleanup_fn = ns.get("cleanup_local_episodes") or cleanup_local_episodes

    records = []
    rec_by_key = {}
    for entry in queue:
        rec = {
            "name": entry.get("name") or entry.get("key"),
            "key": entry.get("key") or entry.get("name"),
            "status": "PENDING",
            "stages_done": [],
            "retry_ran": False,
            "retry_remaining": {},
            "freed_local_bytes": 0,
            "elapsed_s": 0.0,
            "error": "",
            "_cleaned_local": False,
        }
        records.append(rec)
        rec_by_key[rec["key"]] = rec

    def _prepare_series(entry):
        if callable(ns.get("select_series")):
            ns["select_series"](entry["key"])
        reset_series_transient_state(ns)

    def _sync_renamed_entry(entry, rec, gate_map=None):
        new_dn = str(ns.get("DRAMA_NAME") or "").strip()
        old_key = rec.get("key")
        if new_dn and old_key and new_dn != old_key:
            entry["name"] = new_dn
            entry["key"] = new_dn
            rec["name"] = new_dn
            rec["key"] = new_dn
            rec_by_key.pop(old_key, None)
            rec_by_key[new_dn] = rec
            if gate_map is not None and old_key in gate_map:
                gate_map[new_dn] = gate_map.pop(old_key)

    def _maybe_clean_local(entry, rec):
        if clean_local and not rec.get("_cleaned_local"):
            _removed, freed = cleanup_fn(ns.get("LOCAL_DIR"), ns.get("DRAMA_NAME") or entry["name"])
            rec["freed_local_bytes"] += int(freed or 0)
            rec["_cleaned_local"] = True

    def _maybe_retry_and_gate_merge(entry, rec, req_stages):
        need_render = ("render" in req_stages or "merge_vid" in req_stages)
        need_tr = ("translate" in req_stages or "merge_srt" in req_stages or "merge_vid" in req_stages)
        need_ocr = ("ocr" in req_stages or need_tr)
        comp = check_series_completeness(
            ns,
            require_ocr=need_ocr,
            require_translate=need_tr,
            require_render=need_render,
        )
        if not comp["ok"] and auto_retry and comp.get("total", 0) > 0:
            print(f"[batch] {entry['name']}: ditemukan episode belum lengkap — menjalankan auto-retry 1x", flush=True)
            rec["retry_ran"] = True
            stage_runner(ns, "retry")
            comp = check_series_completeness(
                ns,
                require_ocr=need_ocr,
                require_translate=need_tr,
                require_render=need_render,
            )
        rec["retry_remaining"] = {
            "ocr": len(comp["missing_ocr"]),
            "translate": len(comp["missing_translate"]),
            "render": len(comp["missing_render"]),
        }
        if not comp["ok"]:
            rec["status"] = "INCOMPLETE"
            print(
                f"[batch] {entry['name']}: masih belum lengkap setelah retry — "
                "lewati merge_vid dan pertahankan di ON-PROGRESS",
                flush=True,
            )
            return False
        return True

    if summary_path is None and callable(ns.get("_get_series_roots")):
        try:
            _in_r, out_r, _kag = ns["_get_series_roots"]()
            if out_r:
                summary_path = os.path.join(out_r, "batch_summary.json")
        except Exception:
            summary_path = None

    def _build_and_save_summary(in_progress=False):
        clean_records = [
            {k: v for k, v in rec.items() if k != "_cleaned_local"}
            for rec in records
        ]
        payload = {
            "order": order,
            "stages": stage_list,
            "series": clean_records,
            "warnings": warnings,
            "elapsed_s": round(time.time() - t_batch0, 3),
            "in_progress": bool(in_progress),
        }
        if summary_path:
            try:
                _write_batch_summary_atomic(summary_path, payload)
            except OSError:
                pass
        return payload

    prev_non_interactive = ns.get("_BATCH_NON_INTERACTIVE", False)
    ns["_BATCH_NON_INTERACTIVE"] = True
    try:
        with _patch_tqdm_for_batch(ns, progress_cb):
            if order == "series_first":
                disp_tot = int(series_total_override or len(queue))
                for idx, entry in enumerate(queue, 1):
                    disp_idx = int(series_index_offset or 0) + idx
                    rec = rec_by_key[entry["key"]]
                    t_s0 = time.time()
                    _stop_active_debug_log(ns)
                    bar = "=" * 70
                    print(f"\n{bar}\n[{disp_idx}/{disp_tot}] Series: {entry['name']}\n{bar}", flush=True)
                    try:
                        _prepare_series(entry)
                        merge_checked = False
                        merge_ok = True
                        for stg in stage_list:
                            if stg in ("merge_srt", "merge_vid") and not merge_checked:
                                merge_checked = True
                                merge_ok = _maybe_retry_and_gate_merge(entry, rec, stage_list)
                                if "render" in stage_list:
                                    _maybe_clean_local(entry, rec)
                            if stg == "merge_vid" and not merge_ok:
                                continue
                            _emit_status(status_cb, {
                                "series_idx": disp_idx,
                                "series_total": disp_tot,
                                "series": entry["name"],
                                "stage": stg,
                                "order": order,
                            })
                            stage_runner(ns, stg)
                            _sync_renamed_entry(entry, rec)
                            rec["stages_done"].append(stg)
                            if stg == "render" and "merge_srt" not in stage_list and "merge_vid" not in stage_list:
                                _maybe_clean_local(entry, rec)
                        if rec["status"] == "PENDING":
                            rec["status"] = "DONE"
                    except Exception as exc:
                        rec["status"] = "ERROR"
                        rec["error"] = f"{type(exc).__name__}: {exc}"
                        print(f"[batch] ERROR pada series '{entry['name']}': {rec['error']}", flush=True)
                    finally:
                        rec["elapsed_s"] = round(time.time() - t_s0, 3)
                        _build_and_save_summary(in_progress=True)
            else:
                merge_gate = {}
                failed_keys = set()
                for stg in stage_list:
                    _stop_active_debug_log(ns)
                    print(f"\n[batch] === Stage: {stg} ({len(queue)} series) ===", flush=True)
                    for idx, entry in enumerate(queue, 1):
                        key = entry["key"]
                        if key in failed_keys:
                            continue
                        rec = rec_by_key[key]
                        t_s0 = time.time()
                        try:
                            _prepare_series(entry)
                            if stg in ("merge_srt", "merge_vid") and key not in merge_gate:
                                merge_gate[key] = _maybe_retry_and_gate_merge(entry, rec, stage_list)
                                if "render" in stage_list:
                                    _maybe_clean_local(entry, rec)
                            if stg == "merge_vid" and not merge_gate.get(key, True):
                                continue
                            _emit_status(status_cb, {
                                "series_idx": idx,
                                "series_total": len(queue),
                                "series": entry["name"],
                                "stage": stg,
                                "order": order,
                            })
                            print(f"[batch] [{stg}] ({idx}/{len(queue)}) {entry['name']}", flush=True)
                            stage_runner(ns, stg)
                            _sync_renamed_entry(entry, rec, gate_map=merge_gate)
                            rec["stages_done"].append(stg)
                            if stg == "render":
                                rn_comp = check_series_completeness(
                                    ns,
                                    require_ocr=False,
                                    require_translate=False,
                                    require_render=True,
                                )
                                if rn_comp["ok"]:
                                    _maybe_clean_local(entry, rec)
                        except Exception as exc:
                            rec["status"] = "ERROR"
                            rec["error"] = f"{type(exc).__name__}: {exc}"
                            failed_keys.add(key)
                            print(f"[batch] ERROR pada series '{entry['name']}' ({stg}): {rec['error']}", flush=True)
                        finally:
                            rec["elapsed_s"] = round(rec["elapsed_s"] + (time.time() - t_s0), 3)
                            _build_and_save_summary(in_progress=True)

                for rec in records:
                    if rec["status"] == "PENDING":
                        rec["status"] = "DONE"
    finally:
        ns["_BATCH_NON_INTERACTIVE"] = prev_non_interactive
        if emit_done:
            _emit_status(status_cb, {"series_idx": len(queue), "series_total": len(queue), "series": "", "stage": "done", "order": order})

    _stop_active_debug_log(ns)
    summary = _build_and_save_summary(in_progress=False)
    if print_summary:
        _print_batch_summary(summary)
    return summary
