import glob, json, os, re, time, urllib.error, urllib.request

from tqdm.auto import tqdm

# dlog didefinisikan cell debug log (3c, jalan sebelum cell ini); fallback
# no-op kalau cell itu belum jalan, supaya cell ini tetap bisa jalan sendiri.
if "dlog" not in globals():
    def dlog(msg):
        return None

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def has_mandarin(text):
    """True kalau teks masih berisi karakter Mandarin (belum diterjemah)."""
    return bool(text and _CJK_RE.search(text))


# Validator + normalisasi SRT (cadangan): kalau cell 3b belum dijalankan
# di sesi ini — mis. runtime restart lalu cell Translate dijalankan
# langsung — definisi di bawah dipakai supaya cell tidak crash NameError.
# Isinya sama dengan notebook/src/nb_new_validate.py.
# Filter kartu nama juga didefinisikan di sini supaya ep_json lama (yang
# masih berisi kartu nama dari OCR sebelum filter) tetap dibersihkan.
def is_name_card(text, bbox):
    """True kalau segmen ini kartu nama/peran, bukan dialog (lihat OCR)."""
    if not text or not bbox:
        return False
    x0, y0, x1, y1 = bbox
    w, h = x1 - x0, y1 - y0
    if h <= 0 or w >= 0.6 * h or h < 0.10:
        return False
    role_words = ("总裁", "董事长", "总经理", "副总裁", "集团", "董事", "总裁夫人")
    if any(k in text for k in role_words):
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


if "assert_valid_segments" not in globals() or "normalize_segments" not in globals():
    MAX_CHARS_PER_LINE = 42
    MIN_DUR = 0.2
    MAX_DUR = 7.0

    def _wrap_text(text, max_len=MAX_CHARS_PER_LINE):
        """Bungkus teks di batas kata jadi baris-baris <= max_len karakter.
        Teks Mandarin tanpa spasi dibungkus per karakter."""
        text = (text or "").strip()
        if not text:
            return []
        lines, cur = [], ""
        for word in text.replace("\n", " ").split(" "):
            if not word:
                continue
            # Kata yang sendiri lebih panjang dari batas: potong per karakter
            while len(word) > max_len:
                if cur:
                    lines.append(cur)
                    cur = ""
                lines.append(word[:max_len])
                word = word[max_len:]
            cand = (cur + " " + word).strip() if cur else word
            if len(cand) <= max_len:
                cur = cand
            else:
                lines.append(cur)
                cur = word
        if cur:
            lines.append(cur)
        return lines


    def _is_credit_line(text):
        """Kartu kredit (mis. '字幕by索兰娅') bukan dialog — buang.
        Pola sempit: kata '字幕' diikuti 'by' (nama pembuat subtitle)."""
        return "字幕by" in (text or "").lower().replace(" ", "")


    def _wrap_field(text, max_len=MAX_CHARS_PER_LINE):
        """Bungkus teks kalau ada baris > max_len. Teks yang sudah rapi dibiarkan
        apa adanya supaya normalize_segments idempoten."""
        txt = (text or "").strip()
        if not txt:
            return txt, False
        lines = txt.split("\n")
        if len(lines) <= 2 and all(len(l) <= max_len for l in lines):
            return txt, False
        return "\n".join(_wrap_text(txt, max_len)), True


    def _split_segment(s):
        """Pecah segmen yang text_id-nya lebih dari 2 baris jadi potongan
        maksimal 2 baris. Dipandu text_id karena itu yang dirender; durasi
        dibagi sebanding jumlah karakter, tiap potongan minimal MIN_DUR.
        text_zh hanya ditempel di potongan pertama (validator tidak mewajibkan
        text_zh terisi, jadi potongan lain text_zh = "")."""
        lines = [l for l in (s.get("text_id") or "").split("\n") if l.strip()]
        if len(lines) <= 2:
            return [s]
        groups = [lines[i:i + 2] for i in range(0, len(lines), 2)]
        start, end = float(s["start"]), float(s["end"])
        left_dur = end - start
        left_w = sum(len("".join(g)) or 1 for g in groups)
        parts, t = [], start
        for i, g in enumerate(groups):
            w = len("".join(g)) or 1
            if i == len(groups) - 1:
                d = left_dur
            else:
                d = left_dur * w / left_w
                d = max(d, MIN_DUR)
                d = min(d, left_dur - MIN_DUR * (len(groups) - i - 1))
            d = max(d, 0.0)
            parts.append({**s, "start": round(t, 3), "end": round(t + d, 3),
                          "text_id": "\n".join(g),
                          "text_zh": (s.get("text_zh") or "") if i == 0 else ""})
            t += d
            left_dur -= d
            left_w -= w
        return parts


    def normalize_segments(segs):
        """Rapikan segmen supaya lolos validator. Return (segs_baru, stats).

        Aturan:
        1. Pemecahan dipandu hanya oleh text_id (yang dirender).
        2. Pecah berulang sampai tiap potongan maksimal 2 baris.
        3. Durasi dibagi sebanding jumlah karakter, tiap potongan minimal MIN_DUR.
        4. text_zh hanya di potongan pertama; potongan lain text_zh = "".
        5. Idempoten: memanggil dua kali memberi hasil yang sama.

        - Urutkan berdasarkan start.
        - Potong end segmen yang overlap dengan segmen berikutnya
          (end = start berikutnya - 0,04). Segmen yang setelah dipotong
          durasinya < 0,2 detik dibuang (biasanya duplikat / fragmen).
        - Bungkus teks (text_zh dan text_id) ke maks 42 karakter/baris.
        - Kartu kredit (mis. '字幕by索兰娅') dibuang, bukan dialog.
        """
        stats = {"trimmed": 0, "dropped": 0, "wrapped": 0, "split": 0}
        ordered = sorted(segs, key=lambda s: (float(s.get("start", 0.0)),
                                              float(s.get("end", 0.0))))
        out = []
        for s in ordered:
            s = dict(s)
            start = float(s.get("start", 0.0))
            end = float(s.get("end", 0.0))
            if _is_credit_line(s.get("text_zh") or ""):
                stats["dropped"] += 1
                continue
            if not end > start:
                stats["dropped"] += 1
                continue
            # Bungkus teks dulu supaya panjang baris tidak mempengaruhi durasi
            for key in ("text_zh", "text_id"):
                txt, wrapped = _wrap_field(s.get(key))
                s[key] = txt
                if wrapped:
                    stats["wrapped"] += 1
            parts = _split_segment(s)
            stats["split"] += len(parts) - 1
            out.extend(parts)
        # Potong overlap: end segmen tidak boleh melewati start segmen berikut
        fixed = []
        for i, s in enumerate(out):
            start = float(s["start"])
            end = float(s["end"])
            if i + 1 < len(out):
                nxt = float(out[i + 1]["start"])
                if end > nxt - 0.04:
                    s = dict(s)
                    s["end"] = round(nxt - 0.04, 3)
                    end = float(s["end"])
                    stats["trimmed"] += 1
            if end - start < MIN_DUR:
                stats["dropped"] += 1
                continue
            if end - start > MAX_DUR:
                s = dict(s)
                s["end"] = round(start + MAX_DUR, 3)
                stats["trimmed"] += 1
            fixed.append(s)
        return fixed, stats


    def validate_segments(segs, check_id=True):
        """Return list error (string). Kosong = lolos."""
        errors = []
        prev_end = None
        for idx, s in enumerate(segs):
            start = float(s.get("start", 0.0))
            end = float(s.get("end", 0.0))
            if not end > start:
                errors.append(f"segmen {idx}: end ({end}) tidak lebih besar dari start ({start})")
                continue
            if prev_end is not None and start < prev_end - 0.001:
                errors.append(f"segmen {idx}: overlap / tidak monoton (start {start} < prev end {prev_end})")
            prev_end = max(prev_end or 0.0, end)
            dur = end - start
            if dur < MIN_DUR - 1e-6 or dur > MAX_DUR:
                errors.append(f"segmen {idx}: durasi {dur:.2f}s di luar batas wajar")
            for key in ("text_zh", "text_id"):
                txt = (s.get(key) or "").strip()
                if not txt:
                    continue
                lines = txt.split("\n")
                if len(lines) > 2:
                    errors.append(f"segmen {idx} ({key}): {len(lines)} baris, maks 2")
                for line in lines:
                    if len(line) > MAX_CHARS_PER_LINE:
                        errors.append(f"segmen {idx} ({key}): baris {len(line)} karakter, maks {MAX_CHARS_PER_LINE}")
            if check_id:
                txt_id = (s.get("text_id") or "").strip()
                zh = (s.get("text_zh") or "").strip()
                if zh and not txt_id:
                    errors.append(f"segmen {idx}: belum diterjemah (text_id kosong)")
                elif txt_id and has_mandarin(txt_id):
                    errors.append(f"segmen {idx}: SRT ID masih berisi Mandarin")
        return errors


    def assert_valid_segments(segs, where=""):
        errors = validate_segments(segs)
        if errors:
            raise ValueError(f"validator SRT gagal {where}: " + "; ".join(errors[:10]))
        return True


# ========================= translate =========================
# Rantai free-first (verdict 2026-11-29, teruji 29 Nov 2026):
#   llama-3.3-70b (Cloudflare, gratis) -> Gemini 3.5-flash-lite ->
#   3.1-flash-lite -> flash-lite-latest (Google, gratis) ->
#   step-3.7-flash (TipRouter, berbayar) -> daftar review.
# Satu request per episode, cap 300 baris per request (TRANSLATE_CHUNK);
# episode lebih panjang dipotong per 300, tiap chunk lewat rantai yang
# sama, hasil disambung urut. Retry sekali setelah 8 dtk untuk
# 503/500/timeout; 429 menandai provider down untuk sisa sesi (circuit
# breaker). NAME_OVERRIDES diterapkan ke teks ZH SEBELUM dikirim ke
# provider mana pun (di transport), bukan ke teks ZH yang disimpan.
# Mapping posisional + validasi jumlah baris (jangan percaya nomor yang
# dikembalikan model — llama selalu mulai dari 1 tiap request).
# Benchmark: batch 44 tercepat + termurah di semua model; batch 8 malah
# kehilangan 1 baris (llama 43/44). 150 baris lolos 150/150 di ketiga
# model; 200/250/300 baris lolos 300/300 (llama 42 dtk, gemini-lite
# 5,8 dtk, step 41,5 dtk — titik jebol tidak ketemu sampai 300).
# Key dari Colab Secrets — tidak pernah ditulis di notebook:
# CF_API_TOKEN, GEMINI_API_KEY, TIPROUTER_API_KEY.
_TIPROUTER_SYSTEM = (
    "Kamu penerjemah subtitle drama Mandarin ke bahasa Indonesia. "
    "Terjemahkan tiap baris ke bahasa Indonesia natural untuk subtitle, "
    "jaga nama orang (韩沐宸=Han Muchen, 温薏=Wen Yi) dan 闺蜜=sahabat. "
    "Jawab HANYA dengan daftar bernomor, satu terjemahan per baris, "
    "tanpa penjelasan."
)
# Prompt sistem yang sama dipakai ketiga provider (terverifikasi di
# benchmark 44/150/300 baris) — jangan bikin prompt baru per provider.
_TIPROUTER_KEY_WARNED = False  # True sesudah peringatan key hilang dicetak sekali
_CF_KEY_WARNED = False
_GEMINI_KEY_WARNED = False
_DOWN_PROVIDERS = set()  # model yang kena 429, jangan diulang sisa sesi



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
    timeout; 429 menandai down_key down untuk sisa sesi (circuit breaker,
    jangan diulang di chunk berikut)."""
    if down_key and down_key in _DOWN_PROVIDERS:
        return None
    if not key:
        return None
    lines = [apply_name_overrides(x) for x in lines]
    user = "Terjemahkan baris-baris ini:\n" + "\n".join(
        f"{n}. {s}" for n, s in enumerate(lines, 1))
    payload = {"model": model,
               "messages": [{"role": "system", "content": _TIPROUTER_SYSTEM},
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
                    _DOWN_PROVIDERS.add(down_key)
                dlog(f"  [tr] {model}: 429 (rate limit) -> down sisa sesi")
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


def translate_segments(segs, bar=None, stem=""):
    """llama dulu (chunk 300), gagal -> Gemini 3.5-flash-lite ->
    3.1-flash-lite -> flash-lite-latest, gagal -> step (chunk 300),
    gagal -> daftar review. Return (segs, failed_list).

    Jaminan: tidak ada baris yang dibiarkan Mandarin di text_id.
    Baris yang masih gagal setelah semua provider dikembalikan di failed_list
    dan TIDAK ditulis ke SRT ID — pemanggil wajib menulis daftar review dan
    berhenti dengan status gagal yang jelas.
    Detail per rung hanya ke file log (dlog); bar diperbarui live lewat
    postfix (rung, tersimpan/total).
    """
    todo = []
    n_passthrough = 0
    for s in segs:
        zh = (s.get("text_zh") or "").strip()
        if not zh:
            s["text_id"] = ""
        elif zh in _cache:
            s["text_id"] = _cache[zh]
        elif not has_mandarin(zh):
            # Bukan dialog Mandarin (mis. sampah OCR latin / watermark):
            # tidak ada yang bisa diterjemah — teruskan apa adanya supaya
            # satu baris seperti ini tidak memblokir seluruh episode.
            _cache[zh] = zh
            _cache_prov[zh] = "passthrough"
            s["text_id"] = _clean_id(zh)
            n_passthrough += 1
        else:
            todo.append(zh)
    if n_passthrough:
        dlog(f"  [tr] {n_passthrough} baris non-Mandarin diteruskan apa adanya")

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
                _cache[zh] = id_
                stats[prov] += 1
                _cache_prov[zh] = prov
                n += 1
        return n

    def _belum():
        return [zh for zh in uniq
                if zh not in _cache or has_mandarin(_cache.get(zh, zh))]

    def _run_rung(fn, label):
        """Satu rung rantai untuk baris yang belum masuk cache.
        Chunk TRANSLATE_CHUNK baris (satu request per episode kalau <= 300)."""
        still = _belum()
        if not still:
            return
        dlog(f"  [tr] {len(still)} baris -> {label}")
        if bar is not None:
            bar.set_postfix_str(f"{stem} {label} {len(still)} baris")
        n_total = 0
        for i in range(0, len(still), TRANSLATE_CHUNK):
            chunk = still[i:i + TRANSLATE_CHUNK]
            out = fn(chunk)
            n_saved = _simpan(chunk, out, label) if _batch_ok(chunk, out) else 0
            n_total += n_saved
            dlog(f"  [tr] {label} tersimpan {n_saved}/{len(chunk)} (sisa {len(_belum())})")
            if bar is not None:
                bar.set_postfix_str(f"{stem} {label} {n_saved}/{len(chunk)}")
            save_cache()
        dlog(f"  [tr] {label} total tersimpan {n_total}/{len(still)} (sisa {len(_belum())})")
        if bar is not None:
            bar.set_postfix_str(f"{stem} {label} {n_total}/{len(still)}")

    # Rung 1: llama (Cloudflare, gratis).
    _run_rung(llama_translate, "llama")
    # Rung 2: Gemini, model per model (kuota per model terpisah).
    for _m in GEMINI_MODELS:
        _run_rung(lambda chunk, _m=_m: gemini_translate(chunk, _m), _m)
    # Rung 3: step (TipRouter, berbayar) — benteng terakhir.
    _run_rung(lambda chunk: tiprouter_translate(chunk, STEP_MODEL), "step")

    for s in segs:
        zh = (s.get("text_zh") or "").strip()
        if zh:
            cand = _cache.get(zh)
            # Jangan pernah menulis Mandarin ke text_id
            s["text_id"] = _clean_id(cand) if (cand and not has_mandarin(cand)) else ""

    done = sum(1 for s in segs if s.get("text_id"))
    failed_final = []
    for s in segs:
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
    missing = sum(1 for s in segs if (s.get("text_zh") or "").strip()
                  and not (s.get("text_id") or "").strip())
    if not missing and os.path.exists(out_id_srt):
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
                 f"dipotong={_nstats['trimmed']} dibuang={_nstats['dropped']} "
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
    # Normalisasi: rapikan overlap dari fusi Whisper + bungkus baris panjang
    # sebelum SRT ditulis dan divalidasi, supaya validator tidak menolak
    # masalah yang bisa diperbaiki otomatis.
    segs, _nstats = normalize_segments(segs)
    payload["segments"] = segs
    dlog(f"[tr] {tag}{stem}: normalisasi "
         f"dipotong={_nstats['trimmed']} dibuang={_nstats['dropped']} "
         f"dibungkus={_nstats['wrapped']} dipecah={_nstats['split']}")
    write_json_atomic(ep_json, payload)
    write_srt(segs, out_id_srt, "text_id")
    # Validator: tolak SRT yang tidak valid / masih berisi Mandarin
    assert_valid_segments(segs, where=f"translate {stem}")
    if bar is not None:
        bar.set_postfix_str(f"{stem} {len(segs)} segmen")
    return True


t_tr0 = time.time()
exts = (".mp4", ".mkv", ".webm", ".mov", ".avi")
videos = sorted([p for p in glob.glob(os.path.join(EPISODES_DIR, "*")) if p.lower().endswith(exts)],
                key=natural_key)[:MAX_EPISODES]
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

print(f"[tr] selesai: {_n_tr_proc} diproses, {_n_tr_skip} dilewati, {time.time() - t_tr0:.1f} dtk", flush=True)
