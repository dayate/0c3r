import glob, json, os, re, statistics, time

if "dlog" not in globals():
    def dlog(msg):
        return None

# @include require.py
# @include srt_utils.py
require("normalize_segments", "Validator SRT")
require("assert_valid_segments", "Validator SRT")


def density_report(episodes, log_fn=None):
    """episodes: list of (nama, jumlah_baris, durasi_detik).

    Mencetak median kepadatan (baris/menit) dan PERINGATAN untuk episode
    yang kepadatannya di bawah 70% median.
    """
    _log = log_fn or dlog
    rows = [(n, b / (d / 60.0)) for n, b, d in episodes if d > 0]
    if not rows:
        return []
    med = statistics.median(v for _, v in rows)
    _log(f"[qa] median kepadatan {med:.1f} baris/menit")
    warnings = []
    for n, v in rows:
        if med > 0 and v < 0.7 * med:
            msg = (f"[qa] PERINGATAN {n}: {v:.1f} baris/menit "
                   f"({100 * v / med:.0f}% median). Cek ROI/MIN_CONF, "
                   f"mungkin subtitle terlewat.")
            _log(msg)
            warnings.append(n)
    return warnings


def fmt_hms(t):
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


json_files = sorted(glob.glob(os.path.join(PER_EP_DIR, "*_ocr.json")), key=natural_key)[:MAX_EPISODES]
merged_segs, chapters, ep_density, offset = [], [], [], 0.0

for jf in json_files:
    with open(jf, encoding="utf-8") as f:
        data = json.load(f)
    ep_name = data.get("episode", os.path.basename(jf))
    dur = float(data.get("duration", 0.0))
    segs, _ = normalize_segments(data.get("segments", []))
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
    offset += dur

merged_id_srt = os.path.join(MERGED_DIR, "merged_all_id.srt")
merged_zh_srt = os.path.join(MERGED_DIR, "merged_all_zh.srt")
chapter_txt = os.path.join(MERGED_DIR, "merged_chapter_timestamps.txt")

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

with open(chapter_txt, "w", encoding="utf-8") as fc:
    fc.write("\n".join(chapters))

print(f"Total durasi: {fmt_hms(offset)} | Total baris: {len(merged_segs)}")
print("SRT ID gabungan:", merged_id_srt)
print("SRT ZH gabungan:", merged_zh_srt)


def print_summary(stage_times, wall_total):
    """Cetak ringkasan waktu per tahap dan QA di akhir sesi."""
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
