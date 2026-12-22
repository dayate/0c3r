import glob, json, os, re, statistics, time

if "dlog" not in globals():
    def dlog(msg):
        return None

# @include require.py
# @include srt_utils.py
# @include qa_density.py
require("normalize_segments", "Validator SRT")
require("assert_valid_segments", "Validator SRT")


def fmt_hms(t):
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


if globals().get("MAX_EPISODES", 200) != 0 and callable(globals().get("require_series_selected")):
    require_series_selected("merge_srt")

json_files = list_files_by_suffix(PER_EP_DIR, ("_ocr.json",))[:MAX_EPISODES]
merged_segs, merged_hyb, merged_asr, chapters, ep_density, offset = [], [], [], [], [], 0.0
has_hyb = has_asr = False

for jf in json_files:
    with open(jf, encoding="utf-8") as f:
        data = json.load(f)
    ep_name = data.get("episode", os.path.basename(jf))
    dur = float(data.get("duration", 0.0))
    ocr_raw = data.get("segments_ocr") if isinstance(data.get("segments_ocr"), list) else data.get("segments", [])
    segs, _ = normalize_segments(ocr_raw)
    assert_valid_segments(segs, ep_name)
    ep_density.append((ep_name, len(segs), dur))
    chapters.append(f"{fmt_hms(offset)} - {ep_name}")
    for seg in segs:
        merged_segs.append({
            "start": round(offset + float(seg["start"]), 3),
            "end": round(offset + float(seg["end"]), 3),
            "text_zh": seg.get("text_zh", ""),
            "text_id": seg.get("text_id", ""),
        })
    if isinstance(data.get("segments_hybrid"), list) and data["segments_hybrid"]:
        has_hyb = True
        h_norm, _ = normalize_segments(data["segments_hybrid"])
        for seg in h_norm:
            merged_hyb.append({
                "start": round(offset + float(seg["start"]), 3),
                "end": round(offset + float(seg["end"]), 3),
                "text_id": seg.get("text_id", ""),
            })
    if isinstance(data.get("segments_asr"), list) and data["segments_asr"]:
        has_asr = True
        a_norm, _ = normalize_segments(data["segments_asr"])
        for seg in a_norm:
            merged_asr.append({
                "start": round(offset + float(seg["start"]), 3),
                "end": round(offset + float(seg["end"]), 3),
                "text_id": seg.get("text_id", ""),
            })
    offset += dur

_mpaths = merged_output_paths(
    MERGED_DIR,
    resolve_series_title(globals().get("DRAMA_CONTEXT"), globals().get("DRAMA_NAME", "")),
)
merged_id_srt = _mpaths["srt_id"]
merged_zh_srt = _mpaths["srt_zh"]
chapter_txt = _mpaths["chapters"]

with open(merged_id_srt, "w", encoding="utf-8") as f_id, open(merged_zh_srt, "w", encoding="utf-8") as f_zh:
    idx_id = idx_zh = 1
    for seg in merged_segs:
        ts = f"{fmt_srt_time(seg['start'])} --> {fmt_srt_time(seg['end'])}"
        if seg["text_id"].strip():
            f_id.write(f"{idx_id}\n{ts}\n{seg['text_id'].strip()}\n\n")
            idx_id += 1
        if seg["text_zh"].strip():
            f_zh.write(f"{idx_zh}\n{ts}\n{seg['text_zh'].strip()}\n\n")
            idx_zh += 1

write_srt(merged_segs, _mpaths["srt_id_ocr"], "text_id")
if has_hyb:
    write_srt(merged_hyb, _mpaths["srt_id_hybrid"], "text_id")
if has_asr:
    write_srt(merged_asr, _mpaths["srt_id_asr"], "text_id")

with open(chapter_txt, "w", encoding="utf-8") as fc:
    fc.write("\n".join(chapters))

print(f"[merge-srt] Total durasi: {fmt_hms(offset)} | Total baris: {len(merged_segs)}")
print("[merge-srt] SRT ID:", merged_id_srt)
if has_hyb:
    print("[merge-srt] SRT ID (OCR+ASR):", _mpaths["srt_id_hybrid"])
if has_asr:
    print("[merge-srt] SRT ID (ASR):", _mpaths["srt_id_asr"])
print("[merge-srt] SRT ZH:", merged_zh_srt)


def print_summary(stage_times, wall_total):
    dlog("=== ringkasan tahap ===")
    for k, v in stage_times.items():
        dlog(f"  {k:<10} {v:7.1f}s")
    dlog(f"  wall total {wall_total:7.1f}s")

    dropped_map = globals().get("DROPPED") or {}
    lines_map = globals().get("LINES") or {}
    if dropped_map or lines_map:
        total_dibuang = sum(dropped_map.values())
        total_baris = sum(lines_map.values())
        denom = max(1, total_baris + total_dibuang)
        pct = 100.0 * total_dibuang / denom
        dlog(f"[qa] baris dibuang total {total_dibuang} dari {total_baris + total_dibuang} ({pct:.1f}%)")
        for ep, n in sorted(dropped_map.items(), key=lambda x: -x[1])[:5]:
            if n > 0:
                dlog(f"[qa]   {ep}: {n} baris dibuang, lihat {ep}_review_asr.json")
        if pct > 3.0:
            dlog("[qa] WARNING: baris ASR dibuang > 3%. Periksa file review_asr.json")


_st = globals().get("STAGE_TIMES") or {}
_wall = time.time() - globals().get("_PIPELINE_T0", time.time())
if _st:
    print_summary(_st, _wall)
if ep_density:
    density_report(ep_density)
