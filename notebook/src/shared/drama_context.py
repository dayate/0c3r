import base64
import glob
import hashlib
import io
import json
import os
import re
import urllib.request

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
META_EXTS = (".json", ".txt")
DEFAULT_ROLE_WORDS = ("总裁", "董事长", "总经理", "副总裁", "集团", "董事", "总裁夫人")
_DEFAULT_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
_DEFAULT_GEMINI_MODELS = (
    "gemini-3.1-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-3.8-flash",
)
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_GENERIC_ROLE_MARKERS = (
    "家庭医生", "医生", "保姆", "助理", "司机", "秘书", "护士",
    "保安", "警察", "律师", "路人", "记者", "服务员", "管家",
    "员工", "群众",
)
_COMMON_NON_NAME_WORDS = frozenset({
    "经理", "经纪人", "队员", "嫌疑人", "犯罪分子", "孕妇", "伤员", "偷盗者",
    "大明星", "小可爱", "狗男人", "姑奶奶", "老公", "老婆", "阿妈", "形象大使",
    "大爷", "大妈", "阿姨", "叔叔", "哥哥", "姐姐", "弟弟", "妹妹", "爸爸", "妈妈",
    "老师", "老板", "朋友", "同学", "队长", "董事长", "总裁", "总经理", "副总",
})
_ID_TERM_WORDS = frozenset({
    "tuan", "nyonya", "nona", "direktur", "presdir", "kapten", "komandan", "keluarga",
    "grup", "perusahaan", "paman", "kakek", "bibi", "kakak", "ibu", "ayah", "pangkalan",
    "wilayah", "penggemar", "ketua", "manajer", "dokter", "polisi", "istri", "suami",
    "anak", "rumah", "kota", "tim", "markas", "kantor", "sekretaris", "asisten",
    "dokumen", "kontrak", "saham", "tersangka", "bintang", "pelaku", "korban",
})
_PINYIN_SYL_PAT = (
    r"(?:zh|ch|sh|[bpmfdtnlgkhjqxrzcsyw])?"
    r"(?:iang|iong|uang|ang|eng|ing|ong|iao|ian|uan|uai|uei|iou|ia|ie|iu|in|ua|uo|ui|un|ve|ue|ai|ei|ao|ou|an|en|er|a|o|e|i|u|v)"
)
_PINYIN_WORD_RE = re.compile(rf"^(?:{_PINYIN_SYL_PAT})+$", re.IGNORECASE)
_PINYIN_SYL_FIND_RE = re.compile(_PINYIN_SYL_PAT, re.IGNORECASE)
_PINYIN_MARKER_RE = re.compile(
    r"(?:zh|ch|sh|^[xqzcy]|iang|iong|uang|ang|eng|ing|ong|iao|ian|uan|uai|uei|ao|ou|ei|ui|uo|iu|ie|ue|yun|yuan|yue)",
    re.IGNORECASE,
)


def _is_generic_role_name(zh):
    s = str(zh or "").strip()
    if not s:
        return False
    if s in _COMMON_NON_NAME_WORDS:
        return True
    if s.startswith("某"):
        return True
    if len(s) >= 3 and any(m in s for m in _GENERIC_ROLE_MARKERS):
        return True
    return False


def _is_raw_pinyin_term(zh, val):
    ks = str(zh or "").strip()
    vs = str(val or "").strip()
    if not ks or not vs:
        return False
    low = vs.lower()
    words = [w.strip(".,!?()[]'\"") for w in low.split() if w.strip(".,!?()[]'\"")]
    if not words:
        return False
    if any(w in _ID_TERM_WORDS for w in words):
        return False
    if ks.endswith("氏") and low.endswith(" shi"):
        return True
    if not all(re.fullmatch(r"[A-Za-z']+", w) for w in vs.split()):
        return False
    orig_words = [w.replace("'", "") for w in vs.split() if w.replace("'", "")]
    if not orig_words:
        return False
    if all(w.islower() for w in orig_words) and len(orig_words) > 1:
        return False
    if len(orig_words) == 1 and orig_words[0].islower() and len(orig_words[0]) < 5:
        return False
    syl_total = 0
    has_marker = False
    for w in orig_words:
        if not _PINYIN_WORD_RE.fullmatch(w):
            return False
        syl_total += len(_PINYIN_SYL_FIND_RE.findall(w))
        if _PINYIN_MARKER_RE.search(w):
            has_marker = True
    cjk_cnt = len(_CJK_CHAR_RE.findall(ks))
    return bool(has_marker and cjk_cnt >= 2 and abs(syl_total - cjk_cnt) <= 1)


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
        "user_note": str(raw.get("user_note") or raw.get("context_note") or "").strip(),
    }


def _is_ignored_meta_filename(base):
    low = str(base or "").lower()
    if low.startswith((".", "chunk_")):
        return True
    if low.endswith(("_ocr.json", "_review.json", "_review_nonzh.json")):
        return True
    if low in (
        "translation_cache.json", "translation_cache_prov.json",
        "hardsub_concat.txt", "merged_chapter_timestamps.txt",
        "log-colab.txt", "log.txt", "requirements-ci.txt", "requirements-local.txt",
    ):
        return True
    return False


def find_context_metadata_files(directory, recursive_depth=1):
    directory = _resolve_ci_dir(directory)
    if not directory or not os.path.isdir(directory):
        return []
    try:
        entries = os.listdir(directory)
    except OSError:
        return []
    paths, subdirs = [], []
    for base in entries:
        if _is_ignored_meta_filename(base):
            continue
        p = os.path.join(directory, base)
        if base.lower().endswith(META_EXTS) and os.path.isfile(p):
            paths.append(p)
        elif os.path.isdir(p):
            subdirs.append(p)
    if not paths and recursive_depth > 0:
        for sub in sorted(subdirs, key=lambda s: os.path.basename(s).lower()):
            paths.extend(find_context_metadata_files(sub, recursive_depth - 1))
    paths.sort(key=lambda p: os.path.basename(p).lower())
    return paths


def parse_drama_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    if not any(k in data for k in ("title", "intro", "episodes", "episodeCount")):
        return None
    title_zh = str(data.get("title") or "").strip()
    intro_zh = str(data.get("intro") or "").strip()
    tags = [str(t).strip() for t in (data.get("tags") or []) if str(t).strip()]
    eps = data.get("episodes") if isinstance(data.get("episodes"), list) else []
    ep_ids = [str(e.get("videoId")).strip() for e in eps if isinstance(e, dict) and str(e.get("videoId") or "").strip()]
    try:
        ep_count = int(data.get("episodeCount") or len(ep_ids) or 0)
    except (TypeError, ValueError):
        ep_count = len(ep_ids)
    chars = []
    seen_chars = set()

    def _add_char(raw_role, gender="unknown"):
        cz = str(raw_role or "").strip()
        if cz.startswith("饰 ") or cz.startswith("饰"):
            stripped = re.sub(r"^饰\s*", "", cz).strip()
            if stripped:
                cz = stripped
        if not cz or _is_generic_role_name(cz) or cz in seen_chars:
            return
        seen_chars.add(cz)
        chars.append({"name": "", "zh": cz, "aliases": [], "gender": str(gender or "unknown").strip().lower(), "note": ""})

    for c in (data.get("cast") or []):
        if isinstance(c, dict):
            _add_char(c.get("role") or c.get("character") or c.get("zh") or c.get("name"), c.get("gender"))
        elif isinstance(c, str):
            _add_char(c)

    for c in (data.get("creatorItems") or []):
        if isinstance(c, dict):
            _add_char(c.get("role") or c.get("character") or c.get("zh"), c.get("gender"))

    context_note = str(data.get("contextNote") or data.get("context_note") or data.get("subaNote") or "").strip()

    return {
        "series_id": str(data.get("id") or data.get("series_id") or "").strip(),
        "title_zh": title_zh,
        "intro_zh": intro_zh,
        "tags": tags,
        "episode_count": ep_count,
        "episode_ids": ep_ids,
        "characters": chars,
        "context_note": context_note,
    }


def parse_drama_txt(path):
    try:
        with open(path, encoding="utf-8") as f:
            txt = f.read()
    except Exception:
        return None
    if not txt or not any(m in txt for m in ("剧名", "剧情简介", "演员资料", "本剧饰演")):
        return None
    m_title = re.search(r"(?m)^剧名[：:]\s*(.+)$", txt)
    title_zh = m_title.group(1).strip() if m_title else ""
    m_tags = re.search(r"(?m)^剧的标签[：:]\s*(.+)$", txt)
    tags = []
    if m_tags:
        tags = [t.strip() for t in re.split(r"[/,、|]+", m_tags.group(1)) if t.strip()]
    m_cnt = re.search(r"(?m)^总集数[：:]\s*(\d+)", txt)
    ep_count = int(m_cnt.group(1)) if m_cnt else 0
    m_intro = re.search(r"【剧情简介】\s*([\s\S]*?)(?=\n【[^】]+】|\Z)", txt)
    intro_zh = " ".join(ln.strip() for ln in (m_intro.group(1).splitlines() if m_intro else ()) if ln.strip())

    chars = []
    m_cast = re.search(r"【演员资料】\s*([\s\S]*)\Z", txt)
    if m_cast:
        blocks = re.split(r"(?m)^\s*\d+\.\s+", m_cast.group(1))
        for blk in blocks:
            m_role = re.search(r"本剧饰演[：:]\s*([^\r\n]+)", blk)
            if not m_role:
                continue
            raw_role = m_role.group(1).strip()
            role_parts = [p.strip() for p in re.split(r"[（()）/|、]+", raw_role) if p.strip()]
            main_zh = role_parts[0] if role_parts else raw_role
            aliases = [a for a in role_parts[1:] if a and _CJK_CHAR_RE.search(a) and not _is_generic_role_name(a)]
            if not main_zh or _is_generic_role_name(main_zh):
                continue
            gender = "unknown"
            if "男演员" in blk:
                gender = "male"
            elif "女演员" in blk:
                gender = "female"
            chars.append({
                "name": "",
                "zh": main_zh,
                "aliases": aliases,
                "gender": gender,
                "note": "",
            })
    return {
        "title_zh": title_zh,
        "intro_zh": intro_zh,
        "tags": tags,
        "episode_count": ep_count,
        "episode_ids": [],
        "characters": chars,
    }


def collect_local_metadata(meta_paths):
    merged = {
        "title_zh": "",
        "intro_zh": "",
        "tags": [],
        "episode_count": 0,
        "episode_ids": [],
        "characters": [],
        "context_note": "",
    }
    char_by_zh = {}
    seen_tags = set()
    seen_notes = []
    used_paths = []
    for p in (meta_paths or ()):
        low = os.path.basename(p).lower()
        parsed = parse_drama_json(p) if low.endswith(".json") else (parse_drama_txt(p) if low.endswith(".txt") else None)
        if not parsed:
            continue
        used_paths.append(p)
        if parsed["title_zh"] and not merged["title_zh"]:
            merged["title_zh"] = parsed["title_zh"]
        if len(parsed["intro_zh"]) > len(merged["intro_zh"]):
            merged["intro_zh"] = parsed["intro_zh"]
        for t in parsed["tags"]:
            if t not in seen_tags:
                seen_tags.add(t)
                merged["tags"].append(t)
        if parsed["episode_count"] > merged["episode_count"]:
            merged["episode_count"] = parsed["episode_count"]
        if parsed["episode_ids"] and not merged["episode_ids"]:
            merged["episode_ids"] = list(parsed["episode_ids"])
        p_note = str(parsed.get("context_note") or "").strip()
        if p_note and p_note not in seen_notes:
            seen_notes.append(p_note)
        for ch in parsed["characters"]:
            cz = ch["zh"]
            if cz not in char_by_zh:
                char_by_zh[cz] = dict(ch)
                merged["characters"].append(char_by_zh[cz])
            else:
                cur = char_by_zh[cz]
                if cur.get("gender") in ("", "unknown") and ch.get("gender") in ("male", "female"):
                    cur["gender"] = ch["gender"]
                for al in ch.get("aliases") or ():
                    if al not in cur["aliases"]:
                        cur["aliases"].append(al)
    if seen_notes:
        merged["context_note"] = "\n".join(seen_notes)
    return (merged, used_paths) if used_paths else (None, [])


def _format_metadata_seed(meta):
    if not meta:
        return ""
    lines = ["Metadata resmi drama (prioritas utama, gabungkan tanpa duplikat dengan screenshot jika ada):"]
    if meta.get("title_zh"):
        lines.append(f"- Judul Mandarin: {meta['title_zh']}")
    if meta.get("tags"):
        lines.append(f"- Tag/Genre: {', '.join(meta['tags'])}")
    if meta.get("episode_count"):
        lines.append(f"- Total episode: {meta['episode_count']}")
    if meta.get("intro_zh"):
        lines.append(f"- Sinopsis Mandarin:\n{meta['intro_zh']}")
    if meta.get("characters"):
        c_rows = [f"{c['zh']} (gender={c.get('gender') or 'unknown'})" for c in meta["characters"]]
        lines.append("- Tokoh resmi (本剧饰演, JANGAN masukkan nama aktornya): " + "; ".join(c_rows))
    if meta.get("context_note"):
        lines.append(f"- Catatan konteks & instruksi khusus pengguna (WAJIB DIPATUHI): {meta['context_note']}")
    return "\n".join(lines)


def _merge_seed_characters(ctx, meta):
    if not meta or not meta.get("characters"):
        return ctx
    out = dict(ctx)
    chars = list(out.get("characters") or [])
    names = dict(out.get("names") or {})
    by_zh = {}
    for c in chars:
        cz = str(c.get("zh") or "").strip()
        if cz:
            by_zh[cz] = c
    for mc in meta["characters"]:
        cz = mc["zh"]
        if cz in by_zh:
            if by_zh[cz].get("gender") in ("", "unknown") and mc.get("gender") in ("male", "female"):
                by_zh[cz]["gender"] = mc["gender"]
            if not by_zh[cz].get("name") and cz in names:
                by_zh[cz]["name"] = names[cz]
        else:
            entry = {
                "name": names.get(cz, ""),
                "zh": cz,
                "aliases": list(mc.get("aliases") or []),
                "gender": mc.get("gender") or "unknown",
                "note": "Tokoh resmi dari metadata drama",
            }
            chars.append(entry)
            by_zh[cz] = entry
    out["characters"] = chars
    if meta.get("title_zh") and not out.get("title_zh"):
        out["title_zh"] = meta["title_zh"]
    if meta.get("context_note") and not out.get("user_note"):
        out["user_note"] = str(meta["context_note"]).strip()
    return out


def extract_context_from_sources(meta_paths, image_paths, gemini_key="", gemini_url=_DEFAULT_GEMINI_URL,
                                 gemini_models=_DEFAULT_GEMINI_MODELS, timeout=90,
                                 ocr_fn=None, text_llm_fn=None):
    meta, used_meta = collect_local_metadata(meta_paths)
    imgs = list(image_paths or ())
    if not meta and not imgs:
        return None, []
    seed_txt = _format_metadata_seed(meta)
    prompt_txt = _EXTRACTION_PROMPT + (f"\n\n{seed_txt}" if seed_txt else "")

    if gemini_key:
        content = [{"type": "text", "text": prompt_txt}]
        for p in imgs:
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
                    norm = _normalize_context_dict(parsed)
                    return _merge_seed_characters(norm, meta), used_meta
            except Exception:
                continue

    if callable(text_llm_fn):
        raw_texts = []
        if seed_txt:
            raw_texts.append(seed_txt)
        if callable(ocr_fn) and imgs:
            for p in imgs:
                try:
                    t = ocr_fn(p)
                    if t and str(t).strip():
                        raw_texts.append(f"[{os.path.basename(p)}]\n{str(t).strip()}")
                except Exception:
                    continue
        if raw_texts:
            prompt = _EXTRACTION_PROMPT + "\n\nData sumber drama:\n" + "\n\n".join(raw_texts)
            try:
                txt = text_llm_fn(prompt)
                parsed = _parse_json_object(txt)
                if parsed is not None:
                    norm = _normalize_context_dict(parsed)
                    return _merge_seed_characters(norm, meta), used_meta
            except Exception:
                pass

    if meta:
        fallback_raw = {
            "title_zh": meta.get("title_zh", ""),
            "title_id": "",
            "synopsis": meta.get("intro_zh", ""),
            "names": {},
            "characters": meta.get("characters", []),
            "user_note": meta.get("context_note", ""),
        }
        return _normalize_context_dict(fallback_raw), used_meta
    return None, used_meta


def extract_context_from_images(image_paths, gemini_key="", gemini_url=_DEFAULT_GEMINI_URL,
                                gemini_models=_DEFAULT_GEMINI_MODELS, timeout=90,
                                ocr_fn=None, text_llm_fn=None):
    ctx, _ = extract_context_from_sources(
        [], image_paths, gemini_key=gemini_key, gemini_url=gemini_url,
        gemini_models=gemini_models, timeout=timeout, ocr_fn=ocr_fn, text_llm_fn=text_llm_fn,
    )
    return ctx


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
    if raw.get("expected_episode_count"):
        try:
            out["expected_episode_count"] = int(raw.get("expected_episode_count"))
        except (TypeError, ValueError):
            pass
    if isinstance(raw.get("episode_ids"), list) and raw.get("episode_ids"):
        out["episode_ids"] = [str(x) for x in raw.get("episode_ids") if str(x).strip()]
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
        "characters", "terms", "translation_style", "user_note",
    ))


def _cache_needs_llm_retry(existing, has_llm_creds):
    if not has_llm_creds or not isinstance(existing, dict) or existing.get("locked") is True:
        return False
    if existing.get("llm_extracted") is False:
        return True
    title_zh = str(existing.get("title_zh") or "").strip()
    title_id = str(existing.get("title_id") or "").strip()
    names = existing.get("names") or {}
    return bool(title_zh) and not title_id and not names


def load_or_build_drama_context(episodes_dir, base_out_dir, glossary_file="",
                                gemini_key="", gemini_url=_DEFAULT_GEMINI_URL,
                                gemini_models=_DEFAULT_GEMINI_MODELS,
                                ocr_fn=None, text_llm_fn=None,
                                auto_extract=True, log_fn=None):
    _log = log_fn or globals().get("dlog") or (lambda _m: None)
    ctx_path = os.path.join(base_out_dir, "drama_context.yaml") if base_out_dir else ""
    imgs = find_context_images(episodes_dir) if auto_extract else []
    metas = find_context_metadata_files(episodes_dir) if auto_extract else []
    meta_seed, valid_metas = collect_local_metadata(metas) if metas else (None, [])
    all_srcs = valid_metas + imgs
    img_hash = hash_files(all_srcs) if all_srcs else ""
    has_llm_creds = bool(str(gemini_key or "").strip() or callable(text_llm_fn))

    existing = _load_yaml_dict(ctx_path) if ctx_path else {}
    if existing:
        if existing.get("locked") is True:
            _log(f"[context] pakai drama_context.yaml (locked=True): {ctx_path}")
            norm = _normalize_context_dict(existing)
            return _attach_meta_fields(norm, existing), context_hash(norm)
        if all_srcs and existing.get("images_hash") == img_hash:
            if not _cache_needs_llm_retry(existing, has_llm_creds):
                _log(f"[context] pakai cache drama_context.yaml ({len(valid_metas)} metadata, {len(imgs)} gambar sama)")
                norm = _normalize_context_dict(existing)
                return _attach_meta_fields(norm, existing), context_hash(norm)
            _log("[context] cache drama_context.yaml belum punya hasil LLM, mencoba ekstraksi ulang...")
        elif not all_srcs and _has_semantic_context(existing):
            _log(f"[context] pakai drama_context.yaml tersimpan: {ctx_path}")
            norm = _normalize_context_dict(existing)
            return _attach_meta_fields(norm, existing), context_hash(norm)

    if all_srcs:
        _log(f"[context] mengekstrak konteks drama dari {len(valid_metas)} metadata + {len(imgs)} gambar...")
        extracted, used_meta = extract_context_from_sources(
            valid_metas,
            imgs,
            gemini_key=gemini_key,
            gemini_url=gemini_url,
            gemini_models=gemini_models,
            ocr_fn=ocr_fn,
            text_llm_fn=text_llm_fn,
        )
        if extracted is not None:
            llm_ok = bool(extracted.get("title_id") or extracted.get("names"))
            payload = {
                "locked": False,
                "llm_extracted": llm_ok,
                "images_hash": img_hash,
                "source_metadata": [os.path.basename(p) for p in used_meta],
                "source_images": [os.path.basename(p) for p in imgs],
                **extracted,
            }
            if meta_seed and meta_seed.get("episode_count"):
                payload["expected_episode_count"] = int(meta_seed["episode_count"])
            if meta_seed and meta_seed.get("episode_ids"):
                payload["episode_ids"] = list(meta_seed["episode_ids"])
            if isinstance(existing, dict):
                for meta_k in ("roi", "roi_locked", "auto_glossary_done", "source_folder_name"):
                    if meta_k in existing:
                        payload[meta_k] = existing[meta_k]
            if ctx_path:
                _save_yaml_atomic(ctx_path, payload)
                _log(f"[context] tersimpan ke {ctx_path} ({len(extracted['names'])} nama)")
            return _attach_meta_fields(extracted, payload), context_hash(extracted)
        if existing and _has_semantic_context(existing):
            _log("[context] ekstraksi ulang gagal, tetap pakai drama_context.yaml sebelumnya")
            norm = _normalize_context_dict(existing)
            return _attach_meta_fields(norm, existing), context_hash(norm)
        _log("[context] ekstraksi konteks gagal/dilewati, fallback ke glosarium")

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

    user_note = str(ctx.get("user_note") or "").strip()
    if user_note:
        parts.append(f"Instruksi khusus pengguna untuk drama ini (PRIORITAS TINGGI): {user_note}")

    parts.append(
        "Terjemahkan idiom, slang, dan sapaan drama Mandarin secara maknawi ke "
        "bahasa Indonesia percakapan natural dan ringkas, bukan harfiah "
        "(mis. 戴帽子/戴绿帽子 = diselingkuhi, 螺蛳粉 = mi siput/luosifen, "
        "不是我说你 = bukannya aku mau menegurmu, 老子 untuk diri sendiri = aku/gue bukan ayah, "
        "人家 = aku (manja), 恋爱脑 = bucin, 绿茶 = bermuka dua/sok polos, "
        "双开门 = bahu bidang/atletis, 流氓 = mesum, 小姐 = Nona bukan Nyonya, "
        "我的姑奶奶 = astaga/ya ampun bukan nenek moyang, 我去 (seruan) = waduh/astaga bukan aku pergi, "
        "不好了 = gawat/celaka, 破地方 = tempat bobrok/terpencil, "
        "早死早超生/早超生 = cepat mati cepat reinkarnasi bukan melahirkan, 旺子 = subur keturunan bukan nama marga, "
        "有车 = ada adegan dewasa, 无删减番外 = bab ekstra tanpa sensor, 精神食粮 = asupan jiwa/hiburan favorit, "
        "老登 = si tua kolot, 建模 = proporsi fisik/visual)."
    )
    parts.append(
        "Terjemahkan SEMUA baris termasuk berita TV, narasi dalam kurung (...), judul tempat/waktu, "
        "dan kartu nama/jabatan singkat (mis. Nama — Jabatan). Hanya balas [DROP] jika baris input "
        "benar-benar karakter rusak acak tanpa arti sama sekali (mis. 22 能C正 129); JANGAN PERNAH "
        "balas [DROP] untuk berita, narasi ber-kurung, atau kalimat Mandarin yang utuh."
    )
    parts.append(
        "ATURAN BARIS [ASR]: Baris berawalan [ASR] berasal dari pengenalan suara (tanpa hardsub) sehingga "
        "bisa mengandung salah dengar homofon Mandarin atau lirik lagu latar. Untuk baris [ASR]: "
        "(1) JANGAN pernah sertakan awalan [ASR] di hasil terjemahan; "
        "(2) Perbaiki secara kontekstual salah dengar homofon Mandarin atau salah bunyi nama tokoh berdasarkan "
        "dialog sekitar dan daftar nama/istilah drama; "
        "(3) KHUSUS baris [ASR], balas [DROP] jika baris tersebut jelas merupakan lirik lagu latar/OST atau "
        "senandung/SFX yang terputus total dari adegan — namun JANGAN drop monolog batin, dialog, maupun "
        "kalimat puitis yang masih relevan dengan adegan (terutama pada drama kolosal)."
    )
    parts.append(
        "Gaya bahasa: gunakan bahasa Indonesia percakapan standar yang natural (hindari slang "
        "berlebihan seperti nggak/doang/banget/dong kecuali diminta), jangan pakai format markdown "
        "(*teks* atau **teks**), dan lanjutkan huruf kecil jika baris adalah sambungan kalimat sebelumnya."
    )
    parts.append(
        "ATURAN FORMAT KETAT: Jawab HANYA dengan daftar bernomor 1..N yang jumlah dan urutannya "
        "PERSIS sama dengan input, satu terjemahan per baris, tanpa penjelasan. DILARANG "
        "menggabungkan dua baris berurutan ke satu nomor, DILARANG melewati nomor, dan DILARANG "
        "menggeser atau menduplikasi baris untuk menyamakan jumlah; jika kalimat terpotong di "
        "dua baris, terjemahkan bagian masing-masing pada nomornya sendiri."
    )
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
        "2. DILARANG memasukkan jabatan/kata benda umum atau sapaan keluarga ke 'names' maupun 'terms' "
        "(mis. 医生, 保姆, 司机, 经理, 经纪人, 队员, 嫌疑人, 犯罪分子, 孕妇, 伤员, 大明星, 小可爱, 老公, 老婆, 阿妈, 姑奶奶).\n"
        "3. Nilai pada 'terms' WAJIB terjemahan bahasa Indonesia yang natural (mis. '霍氏': 'Keluarga Huo', '陆总': 'Direktur Lu'), "
        "DILARANG keras mengisi 'terms' dengan romanisasi Pinyin mentah (mis. 'Xianyiren', 'Laogong', 'Huo Shi').\n"
        "4. Romanisasi nama tokoh di 'names' wajib Hanyu Pinyin standar tanpa tanda nada. Verifikasi pelafalan setiap "
        "karakter secara cermat (mis. 荞=Qiao bukan Kong, 婳=Hua, 淮=Huai); JANGAN menebak bunyi "
        "dari radikal yang terlihat mirip.\n"
        "5. Pisahkan marga dan nama depan dengan SPASI (mis. 'Lin Chen', BUKAN 'LinChen'), "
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

    def _normalize_cjk_pair(k, v):
        ks, vs = str(k or "").strip(), str(v or "").strip()
        if not ks or not vs:
            return "", ""
        k_cjk = bool(_CJK_CHAR_RE.search(ks))
        v_cjk = bool(_CJK_CHAR_RE.search(vs))
        if not k_cjk and v_cjk:
            ks, vs = vs, ks
        if not _CJK_CHAR_RE.search(ks) or _CJK_CHAR_RE.search(vs):
            return "", ""
        return ks, vs

    for k, v in (raw_new.get("names") or {}).items():
        ks, vs = _normalize_cjk_pair(k, v)
        if not ks or not vs or ks in names or _is_generic_role_name(ks):
            continue
        names[ks] = vs
        added_n += 1

    for k, v in (raw_new.get("terms") or {}).items():
        ks, vs = _normalize_cjk_pair(k, v)
        if (not ks or not vs or ks in terms or ks in names
                or ks in _COMMON_NON_NAME_WORDS or _is_raw_pinyin_term(ks, vs)):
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
