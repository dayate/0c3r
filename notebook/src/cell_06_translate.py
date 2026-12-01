import glob, json, os, re, time, urllib.error, urllib.request

from tqdm.auto import tqdm

# dlog didefinisikan cell debug log (3c, jalan sebelum cell ini); fallback
# no-op kalau cell itu belum jalan, supaya cell ini tetap bisa jalan sendiri.
if "dlog" not in globals():
    def dlog(msg):
        return None

# @include require.py
# @include srt_utils.py
# @include namecard.py
# @include drama_context.py
require("has_mandarin", "Validator SRT")
require("normalize_segments", "Validator SRT")
require("assert_valid_segments", "Validator SRT")


# ========================= translate =========================
# Rantai free-first (keputusan 2026-11-29): lihat docs/adr/003-translate-rantai-free-first.md
# Ukuran nyata: lihat docs/PERFORMANCE.md
def _build_translate_system():
    """Bangun system prompt secara dinamis dari konteks drama & glosarium aktif."""
    return build_translate_system_prompt(
        globals().get("DRAMA_CONTEXT") or {},
        names_override=globals().get("GLOSSARY_NAMES") or {},
    )


_TIPROUTER_SYSTEM = _build_translate_system()
# Prompt sistem yang sama dipakai ketiga provider — jangan bikin prompt baru per provider.
_TIPROUTER_KEY_WARNED = False  # True sesudah peringatan key hilang dicetak sekali
_CF_KEY_WARNED = False
_GEMINI_KEY_WARNED = False
_DOWN_UNTIL = {}
_COUNT_429 = {}


def mark_429(provider):
    """Tandai provider kena 429 dengan cooldown 60 dtk (3x berturut -> sisa sesi)."""
    n = _COUNT_429.get(provider, 0) + 1
    _COUNT_429[provider] = n
    cooldown = 60 if n < 3 else 10**9
    _DOWN_UNTIL[provider] = time.time() + cooldown
    dlog(f"  [tr] {provider} kena 429 ke-{n}, jeda {60 if n < 3 else 'sisa sesi'}")


def is_down(provider):
    """True kalau provider masih dalam masa jeda 429."""
    return time.time() < _DOWN_UNTIL.get(provider, 0)



if "_get_secret" not in globals():
    def _get_secret(name):
        """Baca secret dari Colab Secrets (userdata), fallback env var.
        Return None kalau tidak ada di keduanya."""
        try:
            from google.colab import userdata
            v = userdata.get(name)
            if v:
                return v
        except Exception:
            pass
        return os.environ.get(name) or None
def apply_name_overrides(text):
    """Ganti nama/istilah di teks ZH sebelum dikirim ke translator.
    Teks ZH yang disimpan (cache key + SRT ZH) TIDAK diubah — hanya salinan
    yang dikirim ke API. Return teks baru (atau teks asli kalau tidak ada
    yang cocok)."""
    for k, v in NAME_OVERRIDES.items():
        if k in text:
            text = text.replace(k, v)
    return text


def _translate_via_api(url, key, model, lines, timeout, max_tokens=None, down_key=None):
    """POST ke endpoint chat-completions OpenAI-compatible.
    Return list 1:1 (urutan sama) atau None kalau gagal. Gagal di sini
    TIDAK menggagalkan episode — pemanggil mencoba provider berikut,
    lalu menulis barisnya ke review.
    Retry sekali setelah TRANSLATE_RETRY_DELAY detik untuk 503/500/
    timeout; 429 memanggil mark_429(down_key): jeda 60 dtk, tiga kali
    berturut = sisa sesi."""
    if down_key and is_down(down_key):
        return None
    if not key:
        return None
    lines = [apply_name_overrides(x) for x in lines]
    user = "Terjemahkan baris-baris ini:\n" + "\n".join(
        f"{n}. {s}" for n, s in enumerate(lines, 1))
    payload = {"model": model,
               "messages": [{"role": "system", "content": _build_translate_system()},
                            {"role": "user", "content": user}],
               "temperature": 0}
    if max_tokens:
        payload["max_tokens"] = max_tokens
    req = urllib.request.Request(
        url, method="POST",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"})
    content = None
    for attempt in (1, 2):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                resp = json.loads(r.read() or b"{}")
            content = resp["choices"][0]["message"]["content"]
            break
        except urllib.error.HTTPError as e:
            if e.code == 429:
                if down_key:
                    mark_429(down_key)
                return None
            if e.code in (500, 502, 503, 504) and attempt == 1:
                dlog(f"  [tr] {model}: HTTP {e.code}, retry {TRANSLATE_RETRY_DELAY} dtk")
                time.sleep(TRANSLATE_RETRY_DELAY)
                continue
            dlog(f"  [tr] {model} gagal: HTTP {e.code}")
            return None
        except Exception as e:
            if attempt == 1:
                dlog(f"  [tr] {model}: {type(e).__name__}, retry {TRANSLATE_RETRY_DELAY} dtk")
                time.sleep(TRANSLATE_RETRY_DELAY)
                continue
            dlog(f"  [tr] {model} gagal: {type(e).__name__}: {str(e)[:100]}")
            return None
    if content is None:
        return None
    # Parse daftar bernomor jadi list 1:1 (posisional). Nomor di depan
    # dibuang; baris tanpa nomor tetap dihitung (model kadang
    # menghilangkan nomor). Baris pengantar ("Here is the translation...")
    # membuat jumlah tidak cocok -> return None -> provider berikut.
    # Itu yang benar: jangan menebak. Spasi aneh (mis. U+202F) dinormalisasi
    # ke spasi biasa sebelum dipakai.
    out = []
    for ln in content.strip().splitlines():
        ln = ln.strip().replace("\u202f", " ").replace("\u00a0", " ")
        if not ln:
            continue
        m = re.match(r"^\d+[.)]\s*(.*)$", ln)
        out.append((m.group(1) if m else ln).strip())
    if len(out) != len(lines):
        dlog(f"  [tr] {model}: jumlah baris tidak cocok "
             f"({len(out)} vs {len(lines)})")
        return None
    return out


def llama_translate(lines):
    """Cloudflare Workers AI, llama-3.3-70b-instruct-fp8-fast (gratis).
    Rung 1 rantai free-first. Key dari Colab Secrets CF_API_TOKEN —
    kalau tidak ada, provider dilewati dengan pesan jelas (operator yang
    menambahkan key-nya di Colab Secrets)."""
    global _CF_KEY_WARNED
    key = _get_secret("CF_API_TOKEN")
    if not key or not CF_API_URL:
        if not _CF_KEY_WARNED:
            dlog("  [tr] Llama dilewati: CF_ACCOUNT_ID atau CF_API_TOKEN tidak ada")
            _CF_KEY_WARNED = True
        return None
    return _translate_via_api(CF_API_URL, key, LLAMA_MODEL, lines,
                              TRANSLATE_TIMEOUT, max_tokens=LLAMA_MAX_TOKENS,
                              down_key="llama")


def gemini_translate(lines, model):
    """Google Gemini, model flash-lite (gratis). Rung 2 rantai free-first.
    Key dari Colab Secrets GEMINI_API_KEY — kalau tidak ada, provider
    dilewati dengan pesan jelas (operator yang menambahkan key-nya)."""
    global _GEMINI_KEY_WARNED
    key = _get_secret("GEMINI_API_KEY")
    if not key:
        if not _GEMINI_KEY_WARNED:
            dlog("  [tr] Gemini: GEMINI_API_KEY tidak ada di Colab Secrets "
                 "(tambah di Colab Secrets, lalu jalankan lagi)")
            _GEMINI_KEY_WARNED = True
        return None
    return _translate_via_api(GEMINI_API_URL, key, model, lines,
                              TRANSLATE_TIMEOUT, down_key=model)


def tiprouter_translate(lines, model):
    """TipRouter API (berbayar). Rung terakhir rantai free-first.
    Key dari Colab Secrets TIPROUTER_API_KEY."""
    global _TIPROUTER_KEY_WARNED
    key = _get_secret("TIPROUTER_API_KEY")
    if not key:
        if not _TIPROUTER_KEY_WARNED:
            dlog("  [tr] TipRouter: TIPROUTER_API_KEY tidak ada di Colab Secrets")
            _TIPROUTER_KEY_WARNED = True
        return None
    return _translate_via_api(TIPROUTER_URL, key, model, lines,
                              TRANSLATE_TIMEOUT, down_key="step")





def _clean_id(text):
    """Bersihkan hasil terjemah: buang tanda kutip yang membungkus seluruh
    baris (MyMemory sering mempertahankannya, mis. "Selamat ulang tahun"),
    normalisasi spasi aneh (mis. U+202F dari GPT-OSS) ke spasi biasa,
    dan spasi ganda. Makna tidak diubah."""
    text = (text or "").strip().replace("\u202f", " ").replace("\u00a0", " ")
    if len(text) >= 2 and text[0] in "\"“”'" and text[-1] in "\"“”'":
        text = text[1:-1].strip()
    return " ".join(text.split())


def _cache_key(zh):
    """Kunci cache berisi hash glosarium + teks Mandarin (F9)."""
    gh = globals().get("GLOSSARY_HASH", "default")
    return f"{gh}:{zh}"


def _cache_get(zh):
    ck = _cache_key(zh)
    if ck in _cache:
        return _cache[ck]
    return _cache.get(zh)


def translate_segments(segs, bar=None, stem=""):
    """llama dulu (chunk 300), gagal -> Gemini -> step -> daftar review.
    Return (segs, failed_list). Tidak membiarkan Mandarin di text_id.
    """
    todo = []
    n_passthrough = 0
    n_noise = 0
    min_pt = int(globals().get("PASSTHROUGH_MIN_LEN", 5))
    for s in segs:
        zh = (s.get("text_zh") or "").strip()
        cached = _cache_get(zh) if zh else None
        if not zh:
            s["text_id"] = ""
        elif cached is not None:
            s["text_id"] = cached
        elif not has_mandarin(zh):
            inti = re.sub(r"[^0-9A-Za-z]", "", zh)
            if len(inti) < min_pt:
                s["text_id"] = ""
                s["drop"] = True
                n_noise += 1
                continue
            ck = _cache_key(zh)
            _cache[ck] = zh
            _cache_prov[ck] = "passthrough"
            s["text_id"] = _clean_id(zh)
            n_passthrough += 1
        else:
            todo.append(zh)
    if n_passthrough:
        dlog(f"  [tr] {n_passthrough} baris non-Mandarin diteruskan apa adanya")
    if n_noise:
        dlog(f"  [tr] {n_noise} baris noise non-Mandarin pendek dibuang")

    uniq = list(dict.fromkeys(todo))
    stats = {"llama": 0, "gemini-3.5-flash-lite": 0, "gemini-3.1-flash-lite": 0,
             "gemini-flash-lite-latest": 0, "step": 0}

    def _batch_ok(chunk, out):
        return isinstance(out, list) and len(out) == len(chunk)

    def _simpan(chunk, out, prov):
        """Simpan baris yang valid dari satu batch. Return jumlah disimpan."""
        n = 0
        for zh, id_ in zip(chunk, out):
            if id_ and id_ != zh and not has_mandarin(id_):
                ck = _cache_key(zh)
                _cache[ck] = id_
                stats[prov] += 1
                _cache_prov[ck] = prov
                n += 1
        return n

    def _belum():
        return [zh for zh in uniq
                if _cache_get(zh) is None or has_mandarin(_cache_get(zh) or zh)]

    def _run_rung(fn, label, down_key=None):
        """Satu rung rantai untuk baris yang belum masuk cache.
        Chunk TRANSLATE_CHUNK baris; jika jumlah baris LLM meleset, pecah adaptif
        sampai TRANSLATE_BISECT_MIN sebelum naik ke provider berikutnya."""
        still = _belum()
        if not still:
            return
        dlog(f"  [tr] {len(still)} baris -> {label}")
        if bar is not None:
            bar.set_postfix_str(f"{stem} {label} {len(still)} baris")
        bisect_min = max(1, int(globals().get("TRANSLATE_BISECT_MIN", 25)))

        def _call_with_bisect(chunk):
            if down_key and is_down(down_key):
                return 0
            out = fn(chunk)
            if _batch_ok(chunk, out):
                n_saved = _simpan(chunk, out, label)
                save_cache()
                return n_saved
            if down_key and is_down(down_key):
                return 0
            if len(chunk) > bisect_min:
                mid = len(chunk) // 2
                dlog(f"  [tr] {label} pecah chunk {len(chunk)} -> {mid}+{len(chunk) - mid}")
                return _call_with_bisect(chunk[:mid]) + _call_with_bisect(chunk[mid:])
            return 0

        n_total = 0
        for i in range(0, len(still), TRANSLATE_CHUNK):
            chunk = still[i:i + TRANSLATE_CHUNK]
            n_saved = _call_with_bisect(chunk)
            n_total += n_saved
            dlog(f"  [tr] {label} tersimpan {n_saved}/{len(chunk)} (sisa {len(_belum())})")
            if bar is not None:
                bar.set_postfix_str(f"{stem} {label} {n_saved}/{len(chunk)}")
        dlog(f"  [tr] {label} total tersimpan {n_total}/{len(still)} (sisa {len(_belum())})")
        if bar is not None:
            bar.set_postfix_str(f"{stem} {label} {n_total}/{len(still)}")

    # Cek key sekali di awal rantai terjemahan (C5): lewati semua varian
    # provider tanpa key, dan gagal cepat jika tidak ada satu pun yang aktif.
    if _belum():
        global _CF_KEY_WARNED, _GEMINI_KEY_WARNED, _TIPROUTER_KEY_WARNED
        aktif = []
        warn_cf = warn_gem = warn_tip = False
        if _get_secret("CF_API_TOKEN") and CF_API_URL:
            aktif.append("llama")
        elif not _CF_KEY_WARNED:
            dlog("  [tr] Llama dilewati: CF_ACCOUNT_ID atau CF_API_TOKEN tidak ada")
            warn_cf = True
        if _get_secret("GEMINI_API_KEY"):
            aktif.extend(GEMINI_MODELS)
        elif not _GEMINI_KEY_WARNED:
            dlog("  [tr] Gemini (3 varian) dilewati: GEMINI_API_KEY tidak ada")
            warn_gem = True
        if _get_secret("TIPROUTER_API_KEY"):
            aktif.append("step")
        elif not _TIPROUTER_KEY_WARNED:
            dlog("  [tr] Step dilewati: TIPROUTER_API_KEY tidak ada")
            warn_tip = True
        if not aktif:
            raise RuntimeError("Tidak ada provider terjemahan yang punya key")
        if warn_cf:
            _CF_KEY_WARNED = True
        if warn_gem:
            _GEMINI_KEY_WARNED = True
        if warn_tip:
            _TIPROUTER_KEY_WARNED = True
        if "llama" in aktif:
            _run_rung(llama_translate, "llama", down_key="llama")
        for _m in GEMINI_MODELS:
            if _m in aktif:
                _run_rung(lambda chunk, _m=_m: gemini_translate(chunk, _m), _m, down_key=_m)
        if "step" in aktif:
            _run_rung(lambda chunk: tiprouter_translate(chunk, STEP_MODEL), "step", down_key="step")

    for s in segs:
        if s.get("drop"):
            continue
        zh = (s.get("text_zh") or "").strip()
        if zh:
            cand = _cache_get(zh)
            # Jangan pernah menulis Mandarin ke text_id
            s["text_id"] = _clean_id(cand) if (cand and not has_mandarin(cand)) else ""

    done = sum(1 for s in segs if not s.get("drop") and s.get("text_id"))
    failed_final = []
    for s in segs:
        if s.get("drop"):
            continue
        zh = (s.get("text_zh") or "").strip()
        if zh and not s.get("text_id"):
            failed_final.append({"start": s.get("start"), "end": s.get("end"),
                                 "text_zh": zh, "reason": "all_providers_failed"})
    dlog(f"  [tr] llama={stats['llama']} gemini35={stats['gemini-3.5-flash-lite']} "
         f"gemini31={stats['gemini-3.1-flash-lite']} "
         f"gemini-latest={stats['gemini-flash-lite-latest']} step={stats['step']} "
         f"gagal={len(failed_final)} | {done}/{len(segs)} segmen")
    return segs, failed_final


# ========================= tahap 2: Translate =========================
def translate_episode(vid_path, i=None, total=None, bar=None):
    """Translate satu episode (dipakai cell ini + cell GUI Gradio).
    Return True kalau diproses, False kalau dilewati (belum OCR).
    Raise RuntimeError kalau ada baris yang gagal setelah semua provider
    (daftar review ditulis ke <stem>_review.json)."""
    stem = os.path.splitext(os.path.basename(vid_path))[0]
    ep_json = os.path.join(PER_EP_DIR, f"{stem}_ocr.json")
    out_id_srt = os.path.join(PER_EP_DIR, f"{stem}_id.srt")
    tag = f"{i}/{total} " if i is not None else ""
    if not os.path.exists(ep_json):
        dlog(f"[tr] {tag}{stem}: skip (belum OCR)")
        if bar is not None:
            bar.set_postfix_str(f"{stem} skip")
        return False
    with open(ep_json, encoding="utf-8") as f:
        payload = json.load(f)
    segs = payload.get("segments", [])
    # Kartu nama/peran bukan dialog: buang sebelum dihitung/diterjemah.
    # Penting untuk ep_json lama yang masih berisi kartu dari OCR sebelum
    # filter ada — tanpa ini kartu ikut diterjemah dan dibakar jadi subtitle.
    segs, _n_cards = drop_name_cards(segs)
    if _n_cards:
        payload["segments"] = segs
        dlog(f"[tr] {tag}{stem}: kartu nama dibuang: {_n_cards}")
    _gh = globals().get("GLOSSARY_HASH", "")
    missing = sum(1 for s in segs if (s.get("text_zh") or "").strip()
                  and not (s.get("text_id") or "").strip())
    if not missing and os.path.exists(out_id_srt) and payload.get("glossary_hash", _gh) == _gh:
        # Sudah diterjemah, tapi: kartu nama mungkin belum dibuang dan kutip
        # belum dibersihkan. Jalankan translate_segments: semua baris dari
        # cache, jadi tidak ada terjemahan ulang — hanya cleanup yang jalan.
        segs, failed_final = translate_segments(segs, bar=bar, stem=stem)
        payload["segments"] = segs
        if failed_final:
            review_path = os.path.join(PER_EP_DIR, f"{stem}_review.json")
            write_json_atomic(review_path, {"episode": stem, "failed": failed_final})
            dlog(f"[tr] {tag}{stem}: GAGAL {len(failed_final)} baris, "
                 f"daftar review: {review_path}")
            raise RuntimeError(
                f"translate gagal {len(failed_final)} baris di {stem} "
                f"(lihat {review_path})")
        # Rapikan dan tulis ulang kalau ada yang berubah — tanpa ini
        # cell akan skip dan SRT yang lama (overlap) tetap dipakai.
        segs, _nstats = normalize_segments(segs)
        if (_n_cards or _nstats["trimmed"] or _nstats["dropped"]
                or _nstats["wrapped"] or _nstats["split"]):
            payload["segments"] = segs
            write_json_atomic(ep_json, payload)
            write_srt(segs, out_id_srt, "text_id")
            dlog(f"[tr] {tag}{stem}: dinormalisasi ulang "
                 f"teks_dipotong={_nstats['trimmed']} dibuang={_nstats['dropped']} "
                 f"dibungkus={_nstats['wrapped']} dipecah={_nstats['split']}")
        else:
            dlog(f"[tr] {tag}{stem}: skip ({len(segs)} segmen sudah diterjemah)")
        if bar is not None:
            bar.set_postfix_str(f"{stem} skip")
        return True
    dlog(f"[tr] {tag}{stem}: {len(segs)} segmen, {missing} baru")
    if bar is not None:
        bar.set_postfix_str(f"{stem} {missing} baru")
    segs, failed_final = translate_segments(segs, bar=bar, stem=stem)
    payload["segments"] = segs
    if failed_final:
        review_path = os.path.join(PER_EP_DIR, f"{stem}_review.json")
        write_json_atomic(review_path, {"episode": stem, "failed": failed_final})
        dlog(f"[tr] {tag}{stem}: GAGAL {len(failed_final)} baris, "
             f"daftar review: {review_path}")
        raise RuntimeError(
            f"translate gagal {len(failed_final)} baris di {stem} "
            f"(lihat {review_path}); perbaiki API key / koneksi lalu jalankan "
            f"cell ini lagi — hanya baris di daftar review yang dicoba ulang")
    # C11 + S4-02: catat non-Mandarin (termasuk noise_pendek) sebelum
    # normalize_segments membuang segmen yang ditandai drop.
    _nonzh = []
    for s in segs:
        _zh = (s.get("text_zh") or "").strip()
        if _zh and not has_mandarin(_zh):
            row = {"start": s.get("start"), "end": s.get("end"), "text_zh": _zh}
            if s.get("drop"):
                row["reason"] = "noise_pendek"
            _nonzh.append(row)
    # Normalisasi: rapikan overlap dari fusi Whisper + bungkus baris panjang
    # sebelum SRT ditulis dan divalidasi, supaya validator tidak menolak
    # masalah yang bisa diperbaiki otomatis.
    segs, _nstats = normalize_segments(segs)
    payload["segments"] = segs
    payload["glossary_hash"] = _gh
    dlog(f"[tr] {tag}{stem}: normalisasi "
         f"teks_dipotong={_nstats['trimmed']} dibuang={_nstats['dropped']} "
         f"dibungkus={_nstats['wrapped']} dipecah={_nstats['split']}")
    write_json_atomic(ep_json, payload)
    write_srt(segs, out_id_srt, "text_id")
    if _nonzh:
        write_json_atomic(os.path.join(PER_EP_DIR, f"{stem}_review_nonzh.json"),
                          {"episode": stem, "non_mandarin": _nonzh})
    # Validator: tolak SRT yang tidak valid / masih berisi Mandarin
    assert_valid_segments(segs, where=f"translate {stem}")
    if bar is not None:
        bar.set_postfix_str(f"{stem} {len(segs)} segmen")
    return True


t_tr0 = time.time()
exts = (".mp4", ".mkv", ".webm", ".mov", ".avi")
videos = sorted([p for p in glob.glob(os.path.join(EPISODES_DIR, "*")) if p.lower().endswith(exts)],
                key=natural_key)[:MAX_EPISODES]
if videos and globals().get("AUTO_DRAMA_CONTEXT", True) and callable(globals().get("refresh_drama_context")):
    refresh_drama_context(auto_extract=True)
dlog(f"[tr] {len(videos)} episode (maks {MAX_EPISODES}) | cache {len(_cache)} entri")

_n_tr_proc = 0
_n_tr_skip = 0
_tr_bar = tqdm(videos, desc="[tr]", total=len(videos))
for i, vid_path in enumerate(_tr_bar, 1):
    _tr_bar.set_postfix_str(os.path.basename(vid_path))
    if translate_episode(vid_path, i, len(videos), bar=_tr_bar):
        _n_tr_proc += 1
    else:
        _n_tr_skip += 1

_dt_tr = time.time() - t_tr0
if "STAGE_TIMES" in globals():
    STAGE_TIMES["translate"] = _dt_tr
print(f"[tr] selesai: {_n_tr_proc} diproses, {_n_tr_skip} dilewati, {_dt_tr:.1f} dtk", flush=True)
