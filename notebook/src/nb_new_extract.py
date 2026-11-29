"""Cell 4 — Extract (copy ke disk lokal + frame JPG).

Tujuan: frame untuk OCR dibaca dari disk lokal, bukan dari mount
Drive/Kaggle (FUSE). Episode dibaca dari Drive itu lambat (extract ep 1:
35,1 dtk dari Drive vs 0,8 dtk dari disk lokal) — jadi episode di-copy
dulu ke LOCAL_DIR, baru frame diekstrak dari salinan lokal. Frame ditulis
ke LOCAL_DIR/frames (disk lokal, BUKAN WORK_DIR yang ada di Drive) supaya
tulis frame juga cepat.

Cell ini jalan sebelum cell OCR. Output per episode:
- LOCAL_DIR/episodes/<nama>.mp4 — salinan episode (di-skip kalau sudah ada
  dengan ukuran sama).
- LOCAL_DIR/frames/<stem>/chunk_000000/f_000001.jpg ... — frame per chunk.
- LOCAL_DIR/frames/<stem>/chunk_000000/manifest.json — resume: chunk yang
  manifest-nya sudah ada (fps sama + fmt jpg) dilewati saat re-run.
Frame tetap di disk lokal setelah cell selesai (tidak dihapus) supaya cell
OCR bisa diulang tanpa extract ulang.
"""
import glob, json, os, re, shutil, subprocess, time

from tqdm.auto import tqdm

# dlog didefinisikan cell debug log (3c, jalan sebelum cell ini); fallback
# no-op kalau cell itu belum jalan, supaya cell ini tetap bisa jalan sendiri.
if "dlog" not in globals():
    def dlog(msg):
        return None

LOCAL_DIR = globals().get("LOCAL_DIR", "/content/suba_local")
LOCAL_EPISODES_DIR = os.path.join(LOCAL_DIR, "episodes")
LOCAL_FRAMES_DIR = os.path.join(LOCAL_DIR, "frames")


def natural_key(path):
    name = os.path.basename(path).lower()
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def write_json_atomic(path, payload):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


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


def frame_dir_for(stem, start):
    """Dir frame satu chunk. Dipakai juga cell OCR."""
    return os.path.join(LOCAL_FRAMES_DIR, stem, f"chunk_{int(start):06d}")


def copy_episode_to_local(vid_path):
    """Copy episode ke disk lokal (sekali; skip kalau sudah ada dengan
    ukuran sama). Return path lokal."""
    os.makedirs(LOCAL_EPISODES_DIR, exist_ok=True)
    dst = os.path.join(LOCAL_EPISODES_DIR, os.path.basename(vid_path))
    try:
        if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(vid_path):
            return dst
    except OSError:
        pass
    shutil.copyfile(vid_path, dst)
    return dst


def extract_chunk(local_vid, start, dur, frame_dir):
    """Extract frame satu chunk (ffmpeg fps) + tulis manifest.
    Return (jumlah_frame, detik)."""
    os.makedirs(frame_dir, exist_ok=True)
    t0 = time.time()
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", local_vid,
         "-vf", f"fps={FPS}", "-start_number", "0", "-q:v", "2",
         os.path.join(frame_dir, "f_%06d.jpg")],
        check=True, capture_output=True)
    frames = sorted(glob.glob(os.path.join(frame_dir, "f_*.jpg")))
    write_json_atomic(os.path.join(frame_dir, "manifest.json"),
                      {"start": start, "dur": dur, "fps": FPS, "fmt": "jpg", "frames": len(frames)})
    return len(frames), time.time() - t0


def extract_frames(vid_path, dur, bar=None):
    """Copy episode ke disk lokal + extract frame per chunk.
    Chunk yang manifest-nya sudah ada (fps sama + fmt jpg) dilewati saat re-run.
    Return (local_vid, totals). Detail per chunk hanya ke file log (dlog);
    bar diperbarui live lewat postfix (episode, chunk, frame, detik)."""
    local_vid = copy_episode_to_local(vid_path)
    stem = os.path.splitext(os.path.basename(vid_path))[0]
    totals = {"frames": 0, "extract": 0.0}
    starts, s = [], 0.0
    while s < max(dur, 0.1):
        starts.append(s)
        s += CHUNK_SECONDS
    for start in starts:
        cend = min(start + CHUNK_SECONDS, dur if dur > 0 else start + CHUNK_SECONDS)
        fdir = frame_dir_for(stem, start)
        manifest = os.path.join(fdir, "manifest.json")
        data = None
        if os.path.exists(manifest):
            try:
                with open(manifest, encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("fps") != FPS or data.get("fmt") != "jpg":
                    data = None
            except Exception:
                data = None
        if data is not None:
            dlog(f"  [extract] chunk {start:.0f} sudah ada, dilewati")
            if bar is not None:
                bar.set_postfix_str(f"{stem} chunk {start:.0f}s skip")
            totals["frames"] += int(data.get("frames") or 0)
            continue
        n, te = extract_chunk(local_vid, start, cend - start, fdir)
        totals["frames"] += n
        totals["extract"] += te
        dlog(f"  [extract] chunk {start:.0f}-{cend:.0f}s frames={n} {te:.1f}s")
        if bar is not None:
            bar.set_postfix_str(f"{stem} chunk {start:.0f}s {n}fr {te:.1f}s")
    return local_vid, totals


def _ocr_fingerprint():
    """Duplikat fingerprint() cell OCR (2026-11-30, skip extract metode A).
    Cell ini jalan SEBELUM cell OCR, jadi fungsi aslinya belum ada di
    namespace saat extract berjalan — duplikasi disengaja, mengikuti pola
    util yang diduplikasi antar cell supaya tiap cell bisa jalan sendiri.
    WAJIB sama persis dengan fingerprint() di nb_new_ocr.py; kalau cell
    OCR berubah, ubah juga di sini (tes CELL EXTRACT SKIP memeriksa)."""
    return {"profile": globals().get("PROFILE", "colab"),
            "ocr": globals().get("OCR_ENGINE", "rapidocr3-gpu"),
            "fps": FPS, "roi": list(ROI), "min_conf": MIN_CONF, "upscale": UPSCALE,
            "max_width": MAX_WIDTH, "gate": TEXT_GATE, "gate_min": TEXT_GATE_MIN_BRIGHT}


def _whisper_fingerprint():
    """Duplikat _whisper_fingerprint() cell Whisper (alasan sama seperti
    _ocr_fingerprint di atas). WAJIB sama persis dengan nb_new_whisper.py.
    Tiga konstanta (WHISPER_TEMPERATURES/NO_SPEECH_MAX/DROP_REPEAT_ASR)
    didefinisikan di cell Whisper, bukan cell config — di sini dibaca dari
    globals() kalau sudah ada (mis. alur Gradio, cell Whisper sudah jalan),
    kalau belum pakai nilai kanonis yang sama dengan definisi cell Whisper."""
    return {
        "profile": globals().get("PROFILE", "colab"),
        "model": WHISPER_MODEL,
        "lang": WHISPER_LANG,
        "vad_mode": "per-chunk",
        "condition_on_previous_text": False,
        "temperature": globals().get("WHISPER_TEMPERATURES", [0.0, 0.2, 0.4]),
        "beam_size": WHISPER_BEAM,
        "word_timestamps": True,
        "no_speech_max": globals().get("NO_SPEECH_MAX", 0.5),
        "drop_repeat_asr": globals().get("DROP_REPEAT_ASR", 3),
        "drop_failed_asr": 1,
        "chunk_seconds": CHUNK_SECONDS,
        "rescan_step": RESCAN_STEP,
        "rescan_pad": RESCAN_PAD,
        "rescan_upscale": RESCAN_UPSCALE,
        "rescan_min_dur": RESCAN_MIN_DUR,
        "credit_filter": 1,
    }


def _extract_skip(stem):
    """True kalau OCR json + fusi Whisper sudah ada dengan fingerprint cocok
    (skip extract metode A, 2026-11-30): dalam kondisi itu tidak ada stage
    yang butuh frame, jadi extract boleh dilewati. Kalau hanya satu yang
    ada, fingerprint tidak cocok, atau json rusak -> False (extract seperti
    biasa). Tidak bergantung pada keberadaan frame (frame di disk lokal
    Colab bersifat ephemeral)."""
    ep_json = os.path.join(PER_EP_DIR, f"{stem}_ocr.json")
    if not os.path.exists(ep_json):
        return False
    try:
        with open(ep_json, encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return False
    if payload.get("fingerprint") != _ocr_fingerprint():
        return False
    return bool(payload.get("whisper_applied")) and \
        payload.get("whisper_fingerprint") == _whisper_fingerprint()


def extract_episode(vid_path, i=None, total=None, bar=None):
    """Extract satu episode (dipakai cell ini + cell GUI Gradio).
    Return (local_vid, dur, vw, vh). Kalau hasil OCR + fusi Whisper sudah
    ada (fingerprint cocok), extract dilewati dan local_vid = path asli
    (downstream tidak memakainya karena OCR/Whisper ikut skip)."""
    stem = os.path.splitext(os.path.basename(vid_path))[0]
    tag = f"{i}/{total} " if i is not None else ""
    dur, vw, vh = probe(vid_path)
    if _extract_skip(stem):
        dlog(f"[extract] {tag}{stem}: skip (ocr+whisper ada, config sama)")
        if bar is not None:
            bar.set_postfix_str(f"{stem} skip")
        return vid_path, dur, vw, vh
    dlog(f"[extract] {tag}{stem} | {dur:.1f}s {vw}x{vh}")
    if bar is not None:
        bar.set_postfix_str(f"{stem} {dur:.0f}s")
    local_vid, totals = extract_frames(vid_path, dur, bar=bar)
    dlog(f"[extract] {tag}{stem}: {totals['frames']} frame | "
         f"extract={totals['extract']:.1f}s")
    if bar is not None:
        bar.set_postfix_str(f"{stem} {totals['frames']}fr {totals['extract']:.1f}s")
    return local_vid, dur, vw, vh


# ========================= tahap 1: Extract =========================
exts = (".mp4", ".mkv", ".webm", ".mov", ".avi")
videos = sorted([p for p in glob.glob(os.path.join(EPISODES_DIR, "*")) if p.lower().endswith(exts)],
                key=natural_key)[:MAX_EPISODES]
dlog(f"[extract] {len(videos)} episode (maks {MAX_EPISODES})")

_t_ext0 = time.time()
_ext_bar = tqdm(videos, desc="[extract]", total=len(videos))
for i, vid_path in enumerate(_ext_bar, 1):
    _ext_bar.set_postfix_str(os.path.basename(vid_path))
    extract_episode(vid_path, i, len(videos), bar=_ext_bar)

print(f"[extract] selesai: {len(videos)} episode, {time.time() - _t_ext0:.1f} dtk", flush=True)
