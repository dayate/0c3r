"""Cell 5 — OCR (Mandarin) dari frame hasil cell Extract.

Frame dibaca dari LOCAL_DIR/frames/<stem>/chunk_XXXXXX/ (disk lokal, hasil
cell Extract) — cell ini TIDAK lagi mengekstrak frame sendiri. Resume via
checkpoint JSON per chunk (work/chunks/<stem>/chunk_XXXXXX.json); chunk yang
selesai dilewati, chunk yang fingerprint-nya beda diulang.

Resume level episode: kalau <stem>_ocr.json sudah ada di work/per_ep dan
fingerprint-nya cocok, episode dilewati; kalau config berubah atau JSON
rusak, OCR diulang.
"""
import glob, json, os, re, shutil, subprocess, time

from tqdm.auto import tqdm

# dlog didefinisikan cell debug log (3c, jalan sebelum cell ini); fallback
# no-op kalau cell itu belum jalan, supaya cell ini tetap bisa jalan sendiri.
if "dlog" not in globals():
    def dlog(msg):
        return None

import numpy as np
from PIL import Image

# ========================= util =========================
def natural_key(path):
    name = os.path.basename(path).lower()
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def fmt_srt_time(t):
    t = max(0.0, float(t))
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")


def write_srt(segs, path, key="text_id"):
    with open(path, "w", encoding="utf-8") as f:
        for idx, seg in enumerate(segs, 1):
            txt = (seg.get(key) or "").strip()
            if not txt:
                continue
            f.write(f"{idx}\n{fmt_srt_time(seg['start'])} --> {fmt_srt_time(seg['end'])}\n{txt}\n\n")


def write_json_atomic(path, payload):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


_engine = None


def _preload_cuda_libs():
    """Preload lib CUDA/cuDNN dari paket pip nvidia supaya ONNX Runtime
    menemukannya saat load CUDA EP. (Set LD_LIBRARY_PATH lewat os.environ
    TIDAK mempan: glibc mengunci search path saat proses jalan — dibuktikan
    di VM. Preload pakai ctypes RTLD_GLOBAL sudah dibuktikan mempan.)"""
    import ctypes
    import glob
    import sysconfig
    for p in sorted(glob.glob(sysconfig.get_paths()["purelib"] + "/nvidia/*/lib/lib*.so*")):
        try:
            ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


def _assert_cuda():
    """Buktikan session ONNX benar-benar jalan di CUDA, bukan cuma terdaftar.
    RapidOCR diam-diam fallback ke CPU kalau CUDA EP gagal init (pernah
    kejadian: ORT 1.26 build CUDA 12 vs Colab CUDA 13) — assert ini yang
    menangkapnya sebelum OCR jalan 1 episode penuh di CPU tanpa sadar."""
    import glob
    import os
    import rapidocr
    from onnxruntime import InferenceSession, SessionOptions
    det = glob.glob(os.path.join(os.path.dirname(rapidocr.__file__),
                                 "models", "PP-OCRv6_det_small.onnx"))
    assert det, "model det RapidOCR tidak ketemu"
    s = InferenceSession(det[0], SessionOptions(),
                         providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    assert "CUDAExecutionProvider" in s.get_providers(), \
        "CUDA EP terdaftar tapi session jatuh ke CPU — cek install cell (ORT vs CUDA)"


def _silence_rapidocr():
    """Bungkam logger RapidOCR ke ERROR (2026-11-30, log bersih).
    Logger rapidocr bernama "RapidOCR" (utils/log.py, 1.2.3 dan 3.x sama),
    dibuat saat rapidocr di-import dengan level INFO + handler colorlog
    (sumber kode ANSI di log). WAJIB dipanggil SETELAH konstruksi engine:
    RapidOCR.__init__ (main.py:46) memanggil logger.setLevel() dari
    config.yaml (log_level "info") sehingga silence sebelum konstruksi
    ditimpa. Level logger saja cukup (handler ikut tertahan), tapi handler
    juga di-set untuk pertahanan. ERROR asli tetap tampil."""
    import logging
    _lg = logging.getLogger("RapidOCR")
    _lg.setLevel(logging.ERROR)
    for _h in _lg.handlers:
        try:
            _h.setLevel(logging.ERROR)
        except Exception:
            pass


def get_engine():
    """RapidOCR 3.x (model default PP-OCRv6). use_cuda ikut profil:
    colab/kaggle GPU, pc/vm CPU. Di GPU, engine WAJIB lolos _assert_cuda."""
    global _engine
    if _engine is None:
        use_cuda = globals().get("OCR_ENGINE", "rapidocr3-gpu") == "rapidocr3-gpu"
        if use_cuda:
            _preload_cuda_libs()
            _assert_cuda()
        from rapidocr import RapidOCR
        _engine = RapidOCR(params={"EngineConfig.onnxruntime.use_cuda": use_cuda})
        _silence_rapidocr()  # setelah konstruksi (konstruktor me-reset level)
    return _engine


def fingerprint():
    # roi harus list (bukan tuple) supaya sama setelah JSON round-trip;
    # kalau tuple, resume chunk/episode tidak pernah cocok dan OCR selalu ulang.
    # profile ikut: ganti profil = setting beda = cache lama tidak dipakai.
    # ocr ikut: RapidOCR 3.x GPU hasilnya beda dari 1.2.3 CPU — checkpoint
    # lama tidak boleh dipakai ulang setelah ganti engine.
    return {"profile": globals().get("PROFILE", "colab"),
            "ocr": globals().get("OCR_ENGINE", "rapidocr3-gpu"),
            "fps": FPS, "roi": list(ROI), "min_conf": MIN_CONF, "upscale": UPSCALE,
            "max_width": MAX_WIDTH, "gate": TEXT_GATE, "gate_min": TEXT_GATE_MIN_BRIGHT}


# ========================= video / ffmpeg =========================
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


# ========================= OCR =========================
def load_crop(path):
    """Frame -> (array ROI siap OCR, w, h, crop_w, crop_h, ada_teks)."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if MAX_WIDTH and w > MAX_WIDTH:
        img = img.resize((MAX_WIDTH, int(h * MAX_WIDTH / w)), Image.LANCZOS)
        w, h = img.size
    crop = img.crop((int(w * ROI[0]), int(h * ROI[1]), int(w * ROI[2]), int(h * ROI[3])))
    cw, ch = crop.size

    gate = True
    if TEXT_GATE:
        a = np.asarray(crop, dtype=np.uint8)
        mx = a.max(axis=2)
        mn = a.min(axis=2)
        bright = ((mx > 235) & ((mx - mn) < 40)).mean() * 100
        gate = bright >= TEXT_GATE_MIN_BRIGHT

    arr = np.asarray(crop)
    if UPSCALE > 1:
        arr = np.asarray(Image.fromarray(arr).resize((cw * UPSCALE, ch * UPSCALE), Image.LANCZOS))
    return arr, w, h, cw, ch, gate


def _bbox(quads, up, cw, ch):
    xs = [float(p[0]) / up for q in quads for p in q]
    ys = [float(p[1]) / up for q in quads for p in q]
    x0 = ROI[0] + (min(xs) / cw) * (ROI[2] - ROI[0])
    x1 = ROI[0] + (max(xs) / cw) * (ROI[2] - ROI[0])
    y0 = ROI[1] + (min(ys) / ch) * (ROI[3] - ROI[1])
    y1 = ROI[1] + (max(ys) / ch) * (ROI[3] - ROI[1])
    clamp = lambda v: round(min(1.0, max(0.0, v)), 4)
    return [clamp(x0), clamp(y0), clamp(x1), clamp(y1)]


def ocr_batch(engine, frames):
    """frames: [(arr, cw, ch)] -> [(text, bbox|None)].
    API RapidOCR 3.x: out = engine(arr) -> RapidOCROutput (.txts/.scores/
    .boxes ndarray (n,4,2)). Frame tanpa teks mengembalikan txts/scores
    None (bukan list kosong) — dijaga dengan `or ()`.
    (Dulu 1.2.3: text_detector + text_recognizer terpisah. 3.x lebih akurat:
    PP-OCRv6, frame 43 episode 1 conf 0.995 vs 0.72 di 1.2.3; di GPU T4
    0,62 dtk/frame vs 5,25 dtk/frame CPU — tes 2026-11-27.)"""
def ocr_batch(engine, frames):
    """frames: [(arr, cw, ch)] -> [(text, bbox|None)].
    API RapidOCR 3.x: out = engine(arr) -> RapidOCROutput (.txts/.scores/
    .boxes ndarray (n,4,2)). Frame tanpa teks mengembalikan txts/scores
    None (bukan list kosong) — dijaga dengan `or ()`.
    (Dulu 1.2.3: text_detector + text_recognizer terpisah. 3.x lebih akurat:
    PP-OCRv6, frame 43 episode 1 conf 0.995 vs 0.72 di 1.2.3; di GPU T4
    0,62 dtk/frame vs 5,25 dtk/frame CPU — tes 2026-11-27.)"""
    results = []
    for arr, cw, ch in frames:
        out = engine(arr)
        txts = out.txts or ()
        scores = out.scores or ()
        boxes = out.boxes if out.boxes is not None else []
        texts, quads = [], []
        for t, s, b in zip(txts, scores, boxes):
            if t and float(s) >= MIN_CONF:
                # Kartu nama/peran difilter PER DETEKSI, bukan cuma per segmen:
                # 3.x mendeteksi nama + jabatan sebagai 2 box yang kalau
                # digabung jadi bbox hampir persegi (w/h ~0,85) dan lolos
                # tes tegak di drop_name_cards. Per deteksi, box-nya tetap
                # tegak (nama w/h ~0,57, jabatan w/h ~0,16) dan kena filter.
                if _is_name_card_det(str(t).strip(), b, cw, ch):
                    continue
                texts.append(str(t).strip())
                quads.append(b)
        if texts:
            results.append((" ".join(texts), _bbox(quads, UPSCALE, cw, ch)))
        else:
            results.append(("", None))
    return results


def _merge_boxes(boxes):
    if not boxes:
        return None
    x0 = max(0.0, min(b[0] for b in boxes))
    y0 = max(0.0, min(b[1] for b in boxes))
    x1 = min(1.0, max(b[2] for b in boxes))
    y1 = min(1.0, max(b[3] for b in boxes))
    if x1 <= x0 or y1 <= y0:
        return None
    return [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]


_ROLE_WORDS = ("总裁", "董事长", "总经理", "副总裁", "集团", "董事", "总裁夫人")


def _is_name_card_det(text, quad, cw, ch):
    """Kartu nama/peran, dicek per deteksi (dipakai ocr_batch).
    Bentuk dihitung dari quad MENTAH (piksel array), bukan bbox
    ternormalisasi: normalisasi ROI (lebar 0,9 vs tinggi 0,38) mengubah
    aspek box tegak jadi hampir persegi (w/h 0,57 di piksel -> ~1,0
    ternormalisasi), sehingga tes tegak is_name_card lolos begitu saja.
    Tinggi minimal tetap dicek dalam koordinat ternormalisasi (>= 10%)."""
    if not text or quad is None:
        return False
    xs = [float(p[0]) for p in quad]
    ys = [float(p[1]) for p in quad]
    qw, qh = max(xs) - min(xs), max(ys) - min(ys)
    if qh <= 0 or qw >= 0.6 * qh:
        return False
    h_norm = (qh / UPSCALE / ch) * (ROI[3] - ROI[1])
    if h_norm < 0.10:
        return False
    if any(k in text for k in _ROLE_WORDS):
        return True
    if len(text.strip()) <= 4:
        return True
    return False


def is_name_card(text, bbox):
    """True kalau segmen ini kartu nama/peran, bukan dialog.

    Kartu perkenalan di duanju vertikal: nama besar + jabatan kecil di
    sampingnya (mis. 韩沐宸 / 丰宸集团总裁), ditulis tegak di kiri layar.
    Ciri: bbox tegak (lebar jauh lebih kecil dari tinggi) DAN teksnya
    berisi kata jabatan, atau teksnya sangat pendek (nama saja).
    Dialog sungguhan hampir selalu horizontal, jadi aturan ini aman.
    """
    if not text or not bbox:
        return False
    x0, y0, x1, y1 = bbox
    w, h = x1 - x0, y1 - y0
    if h <= 0 or w >= 0.6 * h or h < 0.10:
        return False
    if any(k in text for k in _ROLE_WORDS):
        return True
    if len(text.strip()) <= 4:
        return True
    return False


def drop_name_cards(segs):
    """Buang segmen kartu nama/peran dari daftar. Return (segs_baru, jumlah)."""
    kept, dropped = [], 0
    for s in segs:
        if is_name_card(s.get("text_zh") or "", s.get("bbox")):
            dropped += 1
            continue
        kept.append(s)
    return kept, dropped


def ocr_chunk(frame_dir, start, dur, out_json, bar=None, stem=""):
    """OCR satu chunk dari frame JPG hasil cell Extract (disk lokal).
    Simpan checkpoint, return (segments, detik_ocr). Detail per chunk
    hanya ke file log (dlog); bar diperbarui live lewat postfix
    (episode, chunk, segmen, detik)."""
    frames = sorted(glob.glob(os.path.join(frame_dir, "f_*.jpg")))
    if not frames:
        raise RuntimeError(
            f"frame chunk {start:.0f}s tidak ada di {frame_dir} — "
            "jalankan cell Extract dulu")

    engine = get_engine()
    t0 = time.time()
    parsed = []
    for i in range(0, len(frames), BATCH_SIZE):
        batch = frames[i:i + BATCH_SIZE]
        prepared, keep = [], []
        for f in batch:
            arr, w, h, cw, ch, gate = load_crop(f)
            prepared.append((arr, cw, ch))
            keep.append((f, w, h, gate))
        outs = ocr_batch(engine, prepared) if any(k[3] for k in keep) else [("", None)] * len(batch)
        for (f, w, h, gate), (txt, box) in zip(keep, outs):
            parsed.append((txt if gate else "", box, w, h))
    t_ocr = time.time() - t0

    segs, cur_text, cur_start, cur_boxes = [], None, None, []
    for idx, (txt, box, w, h) in enumerate(parsed):
        t = start + idx / FPS
        if not txt:
            if cur_text is not None:
                segs.append({"start": round(cur_start, 3), "end": round(t, 3),
                             "text_zh": cur_text, "bbox": _merge_boxes(cur_boxes)})
                cur_text, cur_start, cur_boxes = None, None, []
            continue
        if txt == cur_text:
            if box:
                cur_boxes.append(box)
            continue
        if cur_text is not None:
            segs.append({"start": round(cur_start, 3), "end": round(t, 3),
                         "text_zh": cur_text, "bbox": _merge_boxes(cur_boxes)})
        cur_text, cur_start, cur_boxes = txt, t, ([box] if box else [])
    if cur_text is not None:
        segs.append({"start": round(cur_start, 3),
                     "end": round(max(start + dur, cur_start + 1.0 / FPS), 3),
                     "text_zh": cur_text, "bbox": _merge_boxes(cur_boxes)})

    segs = [s for s in segs if (s["end"] - s["start"]) >= MIN_DUR]
    # Kartu nama/peran bukan dialog: buang supaya tidak diterjemah dan
    # dibakar jadi subtitle (mis. "Presiden Direktur Grup Fengchen 1").
    segs, n_cards = drop_name_cards(segs)
    if n_cards:
        dlog(f"  [ocr] chunk {start:.0f}-{start + dur:.0f}s kartu nama dibuang: {n_cards}")
    write_json_atomic(out_json, {"start": start, "end": start + dur, "frames": len(frames),
                                 "fingerprint": fingerprint(), "segments": segs})
    dlog(f"  [ocr] chunk {start:.0f}-{start + dur:.0f}s frames={len(frames)} segmen={len(segs)} "
         f"ocr={t_ocr:.1f}s")
    if bar is not None:
        bar.set_postfix_str(f"{stem} chunk {start:.0f}s {len(segs)} segmen {t_ocr:.1f}s")
    return segs, t_ocr


def ocr_segments(vid_path, dur, bar=None):
    """OCR per chunk dari frame hasil cell Extract; chunk selesai dilewati saat resume."""
    if "frame_dir_for" not in globals():
        raise RuntimeError(
            "cell Extract belum dijalankan di sesi ini — jalankan cell Extract dulu")
    stem = os.path.splitext(os.path.basename(vid_path))[0]
    cdir = os.path.join(WORK_DIR, "chunks", stem)
    os.makedirs(cdir, exist_ok=True)
    fp = fingerprint()
    segs, totals = [], {"ocr": 0.0}

    starts, s = [], 0.0
    while s < max(dur, 0.1):
        starts.append(s)
        s += CHUNK_SECONDS

    for start in starts:
        cend = min(start + CHUNK_SECONDS, dur if dur > 0 else start + CHUNK_SECONDS)
        cpath = os.path.join(cdir, f"chunk_{int(start):06d}.json")
        data = None
        if os.path.exists(cpath):
            try:
                with open(cpath, encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("fingerprint") != fp:
                    dlog(f"  [ocr] chunk {start:.0f} tidak cocok config, ulang")
                    data = None
            except Exception:
                data = None
        if data is None:
            got, to = ocr_chunk(frame_dir_for(stem, start), start, cend - start, cpath,
                                bar=bar, stem=stem)
            segs.extend(got)
            totals["ocr"] += to
        else:
            dlog(f"  [ocr] chunk {start:.0f} sudah ada, dilewati")
            if bar is not None:
                bar.set_postfix_str(f"{stem} chunk {start:.0f}s skip")
            segs.extend(data.get("segments", []))

    segs.sort(key=lambda x: x["start"])
    return segs, totals


def ocr_episode(vid_path, i=None, total=None, bar=None):
    """OCR satu episode (dipakai cell ini + cell GUI Gradio).
    Return (segs, dur, vw, vh)."""
    stem = os.path.splitext(os.path.basename(vid_path))[0]
    ep_json = os.path.join(PER_EP_DIR, f"{stem}_ocr.json")
    out_zh_srt = os.path.join(PER_EP_DIR, f"{stem}_zh.srt")
    tag = f"{i}/{total} " if i is not None else ""
    if os.path.exists(ep_json):
        try:
            with open(ep_json, encoding="utf-8") as f:
                _old = json.load(f)
            # Resume per episode: cek fingerprint konfigurasi. Kalau berubah,
            # hasil lama tidak dipakai — episode diulang dari awal.
            if _old.get("fingerprint") == fingerprint():
                dlog(f"[ocr] {tag}{stem}: skip (json ada, config sama)")
                if bar is not None:
                    bar.set_postfix_str(f"{stem} skip")
                return _old.get("segments", []), _old.get("duration", 0.0), \
                    _old.get("width", 0), _old.get("height", 0)
            dlog(f"[ocr] {tag}{stem}: config berubah, ulang OCR")
        except Exception:
            dlog(f"[ocr] {tag}{stem}: json rusak, ulang OCR")
    dur, vw, vh = probe(vid_path)
    dlog(f"[ocr] {tag}{stem} | {dur:.1f}s {vw}x{vh}")
    if bar is not None:
        bar.set_postfix_str(f"{stem} {dur:.0f}s")
    segs, totals = ocr_segments(vid_path, dur, bar=bar)
    write_json_atomic(ep_json, {
        "episode": stem, "video_file": os.path.basename(vid_path),
        "duration": round(dur, 3), "width": vw, "height": vh,
        "fingerprint": fingerprint(), "segments": segs})
    write_srt(segs, out_zh_srt, "text_zh")
    dlog(f"[ocr] {tag}{stem}: {len(segs)} segmen | ocr={totals['ocr']:.1f}s")
    if bar is not None:
        bar.set_postfix_str(f"{stem} {len(segs)} segmen {totals['ocr']:.1f}s")
    return segs, dur, vw, vh


# ========================= tahap 1: OCR =========================
exts = (".mp4", ".mkv", ".webm", ".mov", ".avi")
videos = sorted([p for p in glob.glob(os.path.join(EPISODES_DIR, "*")) if p.lower().endswith(exts)],
                key=natural_key)[:MAX_EPISODES]
dlog(f"[ocr] {len(videos)} episode (maks {MAX_EPISODES})")

_t_ocr0 = time.time()
_n_ocr_seg = 0
_ocr_bar = tqdm(videos, desc="[ocr]", total=len(videos))
for i, vid_path in enumerate(_ocr_bar, 1):
    _ocr_bar.set_postfix_str(os.path.basename(vid_path))
    _segs, _d, _w, _h = ocr_episode(vid_path, i, len(videos), bar=_ocr_bar)
    _n_ocr_seg += len(_segs)

print(f"[ocr] selesai: {len(videos)} episode, {_n_ocr_seg} segmen, {time.time() - _t_ocr0:.1f} dtk", flush=True)
