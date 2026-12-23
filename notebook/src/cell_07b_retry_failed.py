import glob, json, os, time

from tqdm import tqdm

if "dlog" not in globals():
    def dlog(msg):
        return None

RETRY_OCR = True
RETRY_TRANSLATE = True
RETRY_RENDER = True

# @include srt_utils.py


def _ep_stem(vid_path):
    return os.path.splitext(os.path.basename(vid_path))[0]


def _has_incomplete_translation(ep_json):
    try:
        with open(ep_json, encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return True
    for s in payload.get("segments", []):
        if s.get("drop"):
            continue
        zh = (s.get("text_zh") or "").strip()
        if zh and not (s.get("text_id") or "").strip():
            return True
    return False


def find_failed_episodes(videos, per_ep_dir, hardsub_dir,
                         check_ocr=True, check_translate=True, check_render=True,
                         force_render=False, series_title=""):
    need_ocr, need_tr, need_render = [], [], []
    any_rendered = bool(force_render)
    if not any_rendered and hardsub_dir and os.path.isdir(hardsub_dir):
        any_rendered = bool(list_rendered_hardsub_videos(hardsub_dir))

    _title = series_title or resolve_series_title(globals().get("DRAMA_CONTEXT"), globals().get("DRAMA_NAME", ""))
    for idx, vp in enumerate((videos or ()), 1):
        stem = _ep_stem(vp)
        ep_json = os.path.join(per_ep_dir, f"{stem}_ocr.json")
        id_srt = os.path.join(per_ep_dir, f"{stem}_id.srt")
        rev_json = os.path.join(per_ep_dir, f"{stem}_review.json")

        ocr_missing = False
        if not os.path.exists(ep_json):
            ocr_missing = True
        else:
            try:
                with open(ep_json, encoding="utf-8") as f:
                    json.load(f)
            except Exception:
                ocr_missing = True

        if ocr_missing:
            if check_ocr:
                need_ocr.append(vp)
            continue

        tr_needed = (
            os.path.exists(rev_json)
            or not os.path.exists(id_srt)
            or _has_incomplete_translation(ep_json)
        )
        if tr_needed:
            if check_translate:
                need_tr.append(vp)
            continue

        if check_render and any_rendered and os.path.exists(id_srt):
            out_fmt = str(globals().get("OUTPUT_FORMAT", "hardsub") or "hardsub").lower()
            keep_ep_mkv = bool(globals().get("KEEP_PER_EPISODE_MKV", False))
            if out_fmt == "softsub" and not keep_ep_mkv:
                sub_codec = str(globals().get("SOFTSUB_CODEC", "srt") or "srt").lower()
                if sub_codec == "ass" and not os.path.exists(os.path.join(per_ep_dir, f"{stem}_id.ass")):
                    need_render.append(vp)
            elif not find_rendered_episode_path(hardsub_dir, stem, title=_title, index=idx):
                need_render.append(vp)

    return {"ocr": need_ocr, "translate": need_tr, "render": need_render, "any_rendered": any_rendered}


def run_retry_failed(videos=None):
    if callable(globals().get("ensure_series_on_progress")):
        ensure_series_on_progress("retry")
    for dname in ("_DOWN_UNTIL", "_COUNT_429"):
        obj = globals().get(dname)
        if isinstance(obj, dict):
            obj.clear()
    globals()["FAILED_EPISODES"] = []

    vids = list(videos) if videos is not None else list_episode_videos(EPISODES_DIR, MAX_EPISODES)
    plan = find_failed_episodes(
        vids, PER_EP_DIR, HARDSUB_EP_DIR,
        check_ocr=bool(RETRY_OCR),
        check_translate=bool(RETRY_TRANSLATE),
        check_render=bool(RETRY_RENDER),
    )

    done_ocr = done_tr = done_rn = 0
    if plan["ocr"]:
        ocr_fn = globals().get("ocr_episode")
        if not callable(ocr_fn):
            raise RuntimeError("Fungsi ocr_episode belum dimuat — jalankan cell OCR dulu")
        dlog(f"[retry] OCR ulang {len(plan['ocr'])} episode gagal/hilang")
        for idx, vp in enumerate(tqdm(plan["ocr"], desc="[retry-ocr]", mininterval=1.0), 1):
            ocr_fn(vp, idx, len(plan["ocr"]))
            done_ocr += 1
        plan = find_failed_episodes(
            vids, PER_EP_DIR, HARDSUB_EP_DIR,
            check_ocr=False,
            check_translate=bool(RETRY_TRANSLATE),
            check_render=bool(RETRY_RENDER),
        )

    if plan["translate"]:
        tr_fn = globals().get("translate_episode")
        if not callable(tr_fn):
            raise RuntimeError("Fungsi translate_episode belum dimuat — jalankan cell Translate dulu")
        dlog(f"[retry] Translate ulang {len(plan['translate'])} episode gagal/belum lengkap")
        for idx, vp in enumerate(tqdm(plan["translate"], desc="[retry-tr]", mininterval=1.0), 1):
            if tr_fn(vp, idx, len(plan["translate"])):
                done_tr += 1
        plan = find_failed_episodes(
            vids, PER_EP_DIR, HARDSUB_EP_DIR,
            check_ocr=False,
            check_translate=False,
            check_render=bool(RETRY_RENDER),
        )

    if plan["render"]:
        rn_fn = globals().get("render_episode")
        if not callable(rn_fn):
            raise RuntimeError("Fungsi render_episode belum dimuat — jalankan cell Render dulu")
        dlog(f"[retry] Render ulang {len(plan['render'])} episode belum lengkap")
        for idx, vp in enumerate(tqdm(plan["render"], desc="[retry-render]", mininterval=1.0), 1):
            if rn_fn(vp, idx, len(plan["render"])) is not None:
                done_rn += 1

    rem = find_failed_episodes(vids, PER_EP_DIR, HARDSUB_EP_DIR)
    summary = {
        "ocr": done_ocr,
        "translate": done_tr,
        "render": done_rn,
        "remaining_ocr": len(rem["ocr"]),
        "remaining_translate": len(rem["translate"]),
        "remaining_render": len(rem["render"]),
    }
    if not any((done_ocr, done_tr, done_rn, rem["ocr"], rem["translate"], rem["render"])):
        print("[retry] Semua episode sudah lengkap — tidak ada yang perlu diulang.", flush=True)
    else:
        print(
            f"[retry] selesai: ocr={done_ocr}, translate={done_tr}, render={done_rn} | "
            f"sisa gagal: ocr={len(rem['ocr'])}, translate={len(rem['translate'])}, render={len(rem['render'])}",
            flush=True,
        )
    return summary


if __name__ == "__main__" and globals().get("MAX_EPISODES", 200) != 0:
    run_retry_failed()
