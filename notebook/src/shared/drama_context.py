import base64
import glob
import hashlib
import io
import json
import os
import re
import urllib.request

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
DEFAULT_ROLE_WORDS = ("总裁", "董事长", "总经理", "副总裁", "集团", "董事", "总裁夫人")
_DEFAULT_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
_DEFAULT_GEMINI_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-lite-latest",
)
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_GENERIC_ROLE_MARKERS = (
    "家庭医生", "医生", "保姆", "助理", "司机", "秘书", "护士",
    "保安", "警察", "律师", "路人", "记者", "服务员", "管家",
    "员工", "群众",
)


def _is_generic_role_name(zh):
    s = str(zh or "").strip()
    if not s:
        return False
    if s.startswith("某"):
        return True
    if len(s) >= 3 and any(m in s for m in _GENERIC_ROLE_MARKERS):
        return True
    return False


_EXTRACTION_PROMPT = (
    "Analisa screenshot halaman detail drama pendek Mandarin ini dan ekstrak konteks "
    "terjemahan menjadi JSON murni (tanpa markdown/komentar).\n"
    "ATURAN KETAT:\n"
    "1. Ekstrak HANYA informasi yang benar-benar terlihat di gambar. Jangan mengarang nama "
    "atau sinopsis jika gambar hanya poster kosong tanpa teks detail.\n"
    "2. Masukkan HANYA nama diri karakter/tokoh (kolom 角色) ke 'names' dan 'characters'. "
    "ABAIKAN nama aktor/pemeran, jumlah penayangan (热度), jumlah episode, atau figuran/profesi "
    "anonim yang diawali '某' maupun jabatan tanpa nama (seperti 某家庭医生, 医生, 保姆, 路人).\n"
    "3. Romanisasi nama tokoh WAJIB memakai Hanyu Pinyin standar tanpa tanda nada "
    "(mis. 婳=Hua, 淮=Huai). Verifikasi pelafalan karakter langka secara cermat; JANGAN menebak "
    "dari radikal yang terlihat mirip.\n"
    "4. Field 'title_id' WAJIB 100% bahasa Indonesia tanpa sisa satu karakter Mandarin/Hanzi pun.\n"
    "5. Jika seorang tokoh punya alias/dua nama (mis. 角色: A（B）), masukkan kedua nama "
    "Mandarin ke 'names' dan jelaskan relasi aliasnya di 'characters'.\n"
    "6. Format JSON wajib persis dengan key:\n"
    '{\n'
    '  "title_zh": "judul Mandarin atau string kosong",\n'
    '  "title_id": "terjemahan judul Indonesia yang natural",\n'
    '  "synopsis": "ringkasan cerita dalam bahasa Indonesia (gender, relasi, latar)",\n'
    '  "names": {"NamaMandarin": "Pinyin/NamaIndonesia"},\n'
    '  "overrides": {"SalahDengarAtauAlias": "NamaIndonesia"},\n'
    '  "characters": [{"name": "Nama", "zh": "Mandarin", "aliases": ["AliasMandarin"], '
    '"gender": "male/female/unknown", "note": "peran dan hubungan"}],\n'
    '  "terms": {"IstilahMandarin": "PadananIndonesia"},\n'
    '  "role_words": ["总裁", "董事长", "总经理", "副总裁", "集团", "董事", "总裁夫人"],\n'
    '  "translation_style": "panduan register panggilan (aku/kamu vs saya/Tuan/Nyonya)"\n'
    '}'
)


def _resolve_ci_dir(path):
    fn = globals().get("resolve_existing_path")
    if callable(fn):
        return fn(path)
    if not path:
        return path
    if os.name == "nt" and path.startswith("/") and not path.startswith("//"):
        return path
    tail = []
    cur = path
    while True:
        if os.path.isdir(cur):
            break
        parent, name = os.path.split(cur)
        if not name or parent == cur:
            if not os.path.isabs(path) and tail:
                cur = ""
                break
            return path
        tail.append(name)
        cur = parent
    res = cur
    matched_any = bool(cur and cur not in ("/", "\\"))
    for part in reversed(tail):
        try:
            entries = os.listdir(res or ".")
        except OSError:
            if not matched_any:
                return path
            res = os.path.join(res, part)
            continue
        if part in entries:
            matched_any = True
            res = os.path.join(res, part)
        else:
            hit = next((e for e in entries if e.lower() == part.lower()), None)
            if hit:
                matched_any = True
                res = os.path.join(res, hit)
            elif not matched_any:
                return path
            else:
                res = os.path.join(res, part)
    return res


def find_context_images(directory, recursive_depth=1):
    directory = _resolve_ci_dir(directory)
    if not directory or not os.path.isdir(directory):
        return []
    try:
        entries = os.listdir(directory)
    except OSError:
        return []
    paths, subdirs = [], []
    for base in entries:
        if base.startswith("."):
            continue
        p = os.path.join(directory, base)
        if base.lower().endswith(IMAGE_EXTS) and os.path.isfile(p):
            paths.append(p)
        elif os.path.isdir(p):
            subdirs.append(p)
    if not paths and recursive_depth > 0:
        for sub in sorted(subdirs, key=lambda s: os.path.basename(s).lower()):
            paths.extend(find_context_images(sub, recursive_depth - 1))
    paths.sort(key=lambda p: os.path.basename(p).lower())
    return paths


def hash_files(paths):
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda x: os.path.basename(x).lower()):
        h.update(os.path.basename(p).encode("utf-8"))
        h.update(b"\x00")
        with open(p, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        h.update(b"\x00")
    return h.hexdigest()[:16]


def encode_image_data_url(path, max_side=1600):
    from PIL import Image
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        m = max(w, h)
        if max_side and m > max_side:
            scale = float(max_side) / float(m)
            rgb = rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                             Image.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _parse_json_object(text):
    if not text:
        return None
    s = str(text).strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", s, re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    if not s.startswith("{"):
        start = s.find("{")
        end = s.rfind("}")
        if start != -1 and end > start:
            s = s[start:end + 1]
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _sanitize_title_id(title_id, names):
    s = str(title_id or "").strip()
    if not s or not _CJK_CHAR_RE.search(s):
        return s
    surname_map = {}
    for zh, lat in sorted(names.items(), key=lambda kv: -len(kv[0])):
        if zh and lat:
            if zh in s:
                s = re.sub(rf"(?<=[A-Za-z0-9]){re.escape(zh)}", f" {lat}", s)
                s = s.replace(zh, lat)
            if 2 <= len(zh) <= 4:
                parts = str(lat).split()
                if len(parts) >= 2:
                    surname_map.setdefault(zh[0], parts[0])
    for sur, lat in surname_map.items():
        if sur in s:
            s = re.sub(rf"(?<=[A-Za-z0-9]){re.escape(sur)}", f" {lat}", s)
            s = s.replace(sur, lat)
    return " ".join(s.split())


def _normalize_context_dict(raw):
    raw = raw if isinstance(raw, dict) else {}

    def _str_map(val):
        if not isinstance(val, dict):
            return {}
        return {str(k).strip(): str(v).strip()
                for k, v in val.items() if str(k).strip() and str(v).strip()}

    raw_names = _str_map(raw.get("names"))
    names = {k: v for k, v in raw_names.items() if not _is_generic_role_name(k)}

    chars = []
    for c in (raw.get("characters") or []):
        if not isinstance(c, dict):
            continue
        aliases = [str(a).strip() for a in (c.get("aliases") or []) if str(a).strip()]
        item = {
            "name": str(c.get("name") or "").strip(),
            "zh": str(c.get("zh") or "").strip(),
            "aliases": aliases,
            "gender": str(c.get("gender") or "unknown").strip().lower(),
            "note": str(c.get("note") or "").strip(),
        }
        if item["zh"] and _is_generic_role_name(item["zh"]):
            if item["zh"].startswith("某") or not item["name"] or _is_generic_role_name(item["name"]):
                continue
        if item["name"] or item["zh"]:
            chars.append(item)

    rw = [str(x).strip() for x in (raw.get("role_words") or []) if str(x).strip()]
    if not rw:
        rw = list(DEFAULT_ROLE_WORDS)

    return {
        "title_zh": str(raw.get("title_zh") or "").strip(),
        "title_id": _sanitize_title_id(raw.get("title_id"), names),
        "synopsis": str(raw.get("synopsis") or "").strip(),
        "names": names,
        "overrides": _str_map(raw.get("overrides")),
        "characters": chars,
        "terms": _str_map(raw.get("terms")),
        "role_words": rw,
        "translation_style": str(raw.get("translation_style") or "").strip(),
    }


def extract_context_from_images(image_paths, gemini_key="", gemini_url=_DEFAULT_GEMINI_URL,
                                gemini_models=_DEFAULT_GEMINI_MODELS, timeout=90,
                                ocr_fn=None, text_llm_fn=None):
    if not image_paths:
        return None

    if gemini_key:
        content = [{"type": "text", "text": _EXTRACTION_PROMPT}]
        for p in image_paths:
            content.append({"type": "image_url", "image_url": {"url": encode_image_data_url(p)}})
        for model in (gemini_models or _DEFAULT_GEMINI_MODELS):
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0,
            }
            req = urllib.request.Request(
                gemini_url or _DEFAULT_GEMINI_URL,
                method="POST",
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {gemini_key}",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    body = json.loads(resp.read() or b"{}")
                txt = body["choices"][0]["message"]["content"]
                parsed = _parse_json_object(txt)
                if parsed is not None:
                    return _normalize_context_dict(parsed)
            except Exception:
                continue

    if callable(ocr_fn) and callable(text_llm_fn):
        raw_texts = []
        for p in image_paths:
            try:
                t = ocr_fn(p)
                if t and str(t).strip():
                    raw_texts.append(f"[{os.path.basename(p)}]\n{str(t).strip()}")
            except Exception:
                continue
        if raw_texts:
            prompt = _EXTRACTION_PROMPT + "\n\nTeks hasil OCR screenshot:\n" + "\n\n".join(raw_texts)
            try:
                txt = text_llm_fn(prompt)
                parsed = _parse_json_object(txt)
                if parsed is not None:
                    return _normalize_context_dict(parsed)
            except Exception:
                pass
    return None


def _attach_meta_fields(norm, raw):
    out = dict(norm)
    raw = raw if isinstance(raw, dict) else {}
    roi = raw.get("roi")
    if isinstance(roi, (list, tuple)) and len(roi) == 4:
        try:
            vals = [float(x) for x in roi]
            if 0.0 <= vals[0] < vals[2] <= 1.0 and 0.0 <= vals[1] < vals[3] <= 1.0:
                out["roi"] = vals
        except (TypeError, ValueError):
            pass
    if "roi_locked" in raw:
        out["roi_locked"] = bool(raw.get("roi_locked"))
    if "auto_glossary_done" in raw:
        out["auto_glossary_done"] = bool(raw.get("auto_glossary_done"))
    return out


def context_hash(ctx):
    norm = _normalize_context_dict(ctx)
    raw = json.dumps(norm, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _load_yaml_dict(path):
    if not path or not os.path.exists(path):
        return {}
    import yaml
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data if isinstance(data, dict) else {}


def _save_yaml_atomic(path, data):
    import yaml
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
    os.replace(tmp, path)


def _has_semantic_context(raw):
    if not isinstance(raw, dict):
        return False
    return any(bool(raw.get(k)) for k in (
        "title_zh", "title_id", "synopsis", "names", "overrides",
        "characters", "terms", "translation_style",
    ))


def load_or_build_drama_context(episodes_dir, base_out_dir, glossary_file="",
                                gemini_key="", gemini_url=_DEFAULT_GEMINI_URL,
                                gemini_models=_DEFAULT_GEMINI_MODELS,
                                ocr_fn=None, text_llm_fn=None,
                                auto_extract=True, log_fn=None):
    _log = log_fn or globals().get("dlog") or (lambda _m: None)
    ctx_path = os.path.join(base_out_dir, "drama_context.yaml") if base_out_dir else ""
    imgs = find_context_images(episodes_dir) if auto_extract else []
    img_hash = hash_files(imgs) if imgs else ""

    existing = _load_yaml_dict(ctx_path) if ctx_path else {}
    if existing:
        if existing.get("locked") is True:
            _log(f"[context] pakai drama_context.yaml (locked=True): {ctx_path}")
            norm = _normalize_context_dict(existing)
            return _attach_meta_fields(norm, existing), context_hash(norm)
        if imgs and existing.get("images_hash") == img_hash:
            _log(f"[context] pakai cache drama_context.yaml ({len(imgs)} gambar sama)")
            norm = _normalize_context_dict(existing)
            return _attach_meta_fields(norm, existing), context_hash(norm)
        if not imgs and _has_semantic_context(existing):
            _log(f"[context] pakai drama_context.yaml tersimpan: {ctx_path}")
            norm = _normalize_context_dict(existing)
            return _attach_meta_fields(norm, existing), context_hash(norm)

    if imgs:
        _log(f"[context] mengekstrak konteks drama dari {len(imgs)} gambar...")
        extracted = extract_context_from_images(
            imgs,
            gemini_key=gemini_key,
            gemini_url=gemini_url,
            gemini_models=gemini_models,
            ocr_fn=ocr_fn,
            text_llm_fn=text_llm_fn,
        )
        if extracted is not None:
            payload = {
                "locked": False,
                "images_hash": img_hash,
                "source_images": [os.path.basename(p) for p in imgs],
                **extracted,
            }
            if isinstance(existing, dict):
                for meta_k in ("roi", "roi_locked", "auto_glossary_done"):
                    if meta_k in existing:
                        payload[meta_k] = existing[meta_k]
            if ctx_path:
                _save_yaml_atomic(ctx_path, payload)
                _log(f"[context] tersimpan ke {ctx_path} ({len(extracted['names'])} nama)")
            return _attach_meta_fields(extracted, payload), context_hash(extracted)
        _log("[context] ekstraksi gambar gagal/dilewati, fallback ke glosarium")

    if glossary_file and os.path.exists(glossary_file):
        raw_g = _load_yaml_dict(glossary_file)
        norm = _normalize_context_dict(raw_g)
        with open(glossary_file, "rb") as f:
            gh = hashlib.sha256(f.read()).hexdigest()[:16]
        return norm, gh

    norm = _normalize_context_dict({})
    return norm, "default"


def build_whisper_initial_prompt(ctx):
    ctx = ctx if isinstance(ctx, dict) else {}
    candidates = []
    for ch in (ctx.get("characters") or []):
        if isinstance(ch, dict):
            if ch.get("zh"):
                candidates.append(str(ch["zh"]).strip())
            for al in (ch.get("aliases") or []):
                candidates.append(str(al).strip())
    for zh in (ctx.get("names") or {}):
        candidates.append(str(zh).strip())

    seen = set()
    picked = []
    total = 0
    for c in candidates:
        if not c or c in seen or not _CJK_CHAR_RE.search(c):
            continue
        if not (2 <= len(c) <= 4) or _is_generic_role_name(c):
            continue
        sep_len = 1 if picked else 0
        if len(picked) >= 6 or (total + sep_len + len(c) + 1) > 60:
            break
        seen.add(c)
        picked.append(c)
        total += sep_len + len(c)
    return ("，".join(picked) + "。") if picked else ""


def is_whisper_prompt_leak(text, ctx=None):
    s = str(text or "").strip()
    if not s:
        return False
    if "以下是简体中文" in s or "简体中文对话" in s or "简体中文" in s:
        return True
    ctx = ctx if isinstance(ctx, dict) else {}
    cand_names = []
    for zh in (ctx.get("names") or {}):
        cand_names.append(str(zh).strip())
    for ch in (ctx.get("characters") or []):
        if isinstance(ch, dict):
            if ch.get("zh"):
                cand_names.append(str(ch["zh"]).strip())
            for al in (ch.get("aliases") or []):
                cand_names.append(str(al).strip())
    uniq = sorted({n for n in cand_names if n and _CJK_CHAR_RE.search(n) and len(n) >= 2},
                  key=lambda x: -len(x))
    matched = [n for n in uniq if n in s]
    if len(matched) >= 3:
        rem = s
        for n in matched:
            rem = rem.replace(n, "")
        rem = re.sub(r"[、，,\s。！？!?·：:]+", "", rem)
        if len(_CJK_CHAR_RE.findall(rem)) < 4:
            return True
    return False


def build_translate_system_prompt(ctx, names_override=None):
    ctx = ctx if isinstance(ctx, dict) else {}
    parts = [
        "Kamu penerjemah subtitle drama Mandarin ke bahasa Indonesia. "
        "Terjemahkan tiap baris ke bahasa Indonesia natural untuk subtitle."
    ]
    title_zh = str(ctx.get("title_zh") or "").strip()
    title_id = str(ctx.get("title_id") or "").strip()
    if title_zh or title_id:
        t = f"{title_zh} ({title_id})" if (title_zh and title_id) else (title_zh or title_id)
        parts.append(f"Judul drama: {t}.")

    synopsis = str(ctx.get("synopsis") or "").strip()
    if synopsis:
        parts.append(f"Sinopsis: {synopsis}")

    chars = ctx.get("characters") or []
    if chars:
        c_desc = []
        for c in chars[:15]:
            if not isinstance(c, dict):
                continue
            label = c.get("name") or c.get("zh") or ""
            if not label:
                continue
            meta = [x for x in (c.get("gender"), c.get("note")) if x and x != "unknown"]
            c_desc.append(f"{label} ({', '.join(meta)})" if meta else label)
        if c_desc:
            parts.append("Tokoh: " + "; ".join(c_desc) + ".")

    names = dict(ctx.get("names") or {})
    if isinstance(names_override, dict) and names_override:
        names.update(names_override)
    if names:
        daftar = "; ".join(f"{zh} = {idn}" for zh, idn in names.items())
        parts.append(f"Gunakan penulisan nama ini: {daftar}.")

    terms = ctx.get("terms") or {}
    if isinstance(terms, dict) and terms:
        daftar_t = "; ".join(f"{zh} = {idn}" for zh, idn in terms.items())
        parts.append(f"Istilah khusus: {daftar_t}.")

    style = str(ctx.get("translation_style") or "").strip()
    if style:
        parts.append(f"Gaya terjemahan: {style}")

    parts.append(
        "Terjemahkan idiom, slang, dan istilah budaya/kuliner Mandarin secara maknawi ke "
        "bahasa Indonesia percakapan natural, bukan harfiah "
        "(mis. 戴帽子/戴绿帽子 = diselingkuhi, 螺蛳粉 = mi siput/luosifen, "
        "不是我说你 = bukannya aku mau menegurmu)."
    )
    parts.append(
        "Terjemahkan SEMUA baris termasuk berita TV, narasi dalam kurung (...), judul tempat/waktu, "
        "dan kartu nama/jabatan singkat (mis. Nama — Jabatan). Hanya balas [DROP] jika baris input "
        "benar-benar karakter rusak acak tanpa arti sama sekali (mis. 22 能C正 129); JANGAN PERNAH "
        "balas [DROP] untuk berita, narasi ber-kurung, atau kalimat Mandarin yang utuh."
    )
    parts.append("Jawab HANYA dengan daftar bernomor, satu terjemahan per baris, tanpa penjelasan.")
    return " ".join(parts)


def build_auto_glossary_prompt(zh_lines, existing_ctx=None):
    ctx = existing_ctx if isinstance(existing_ctx, dict) else {}
    existing_names = sorted(str(k) for k in (ctx.get("names") or {}) if k)
    existing_terms = sorted(str(k) for k in (ctx.get("terms") or {}) if k)
    sample = "\n".join(str(x).strip() for x in (zh_lines or ())[:300] if str(x).strip())
    return (
        "Ekstrak HANYA nama diri tokoh baru dan istilah/panggilan khusus baru dari cuplikan "
        "dialog drama pendek Mandarin berikut. Balas JSON murni (tanpa markdown):\n"
        '{"names": {"林辰": "Lin Chen"}, "terms": {"林总": "Direktur Lin"}}\n'
        "ATURAN:\n"
        "1. Jangan masukkan nama atau istilah yang sudah ada di daftar eksisting.\n"
        "2. Jangan masukkan jabatan anonim tanpa nama diri (mis. 医生, 保姆, 司机, 某家庭医生).\n"
        "3. Romanisasi nama wajib Hanyu Pinyin standar tanpa tanda nada.\n"
        "4. Pisahkan marga dan nama depan dengan SPASI (mis. 'Lin Chen', BUKAN 'LinChen'), "
        "dan pisahkan kata bahasa Indonesia dengan SPASI (mis. 'Istri Lin', BUKAN 'IstriLin').\n"
        f"Nama eksisting: {', '.join(existing_names) or '-'}\n"
        f"Istilah eksisting: {', '.join(existing_terms) or '-'}\n\n"
        f"Cuplikan dialog:\n{sample}"
    )


def merge_auto_glossary(ctx_path, new_data, log_fn=None):
    _log = log_fn or globals().get("dlog") or (lambda _m: None)
    existing = _load_yaml_dict(ctx_path) if ctx_path else {}
    if existing.get("locked") is True:
        _log(f"[glossary] drama_context.yaml locked=True, auto-glossary dilewati")
        norm = _normalize_context_dict(existing)
        return _attach_meta_fields(norm, existing), False

    raw_new = new_data if isinstance(new_data, dict) else {}
    names = dict(existing.get("names") or {})
    terms = dict(existing.get("terms") or {})
    added_n = added_t = 0

    for k, v in (raw_new.get("names") or {}).items():
        ks, vs = str(k or "").strip(), str(v or "").strip()
        if not ks or not vs or ks in names or _is_generic_role_name(ks):
            continue
        names[ks] = vs
        added_n += 1

    for k, v in (raw_new.get("terms") or {}).items():
        ks, vs = str(k or "").strip(), str(v or "").strip()
        if not ks or not vs or ks in terms:
            continue
        terms[ks] = vs
        added_t += 1

    merged = dict(existing) if existing else {"locked": False}
    merged["names"] = names
    merged["terms"] = terms
    merged["auto_glossary_done"] = True
    if ctx_path:
        _save_yaml_atomic(ctx_path, merged)
    _log(f"[glossary] auto-glossary selesai: +{added_n} nama, +{added_t} istilah")
    norm = _normalize_context_dict(merged)
    return _attach_meta_fields(norm, merged), True
