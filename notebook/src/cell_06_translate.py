import concurrent.futures, glob, json, os, re, threading, time, urllib.error, urllib.request

from tqdm import tqdm

if "dlog" not in globals():
    def dlog(msg):
        return None

# @include require.py
# @include srt_utils.py
# @include namecard.py
# @include drama_context.py
# @include multisub.py
require("has_mandarin", "Validator SRT")
require("normalize_segments", "Validator SRT")
require("assert_valid_segments", "Validator SRT")


def _build_translate_system():
    return build_translate_system_prompt(
        globals().get("DRAMA_CONTEXT") or {},
        names_override=globals().get("GLOSSARY_NAMES") or {},
    )


_TIPROUTER_SYSTEM = _build_translate_system()
_TIPROUTER_KEY_WARNED = False
_CF_KEY_WARNED = False
_GEMINI_KEY_WARNED = False
_DOWN_UNTIL = {}
_COUNT_429 = {}
_COUNT_5XX = {}
_GEMINI_RR_IDX = 0
_TR_LOCK = threading.Lock()


def _needs_no_reasoning(model):
    m = str(model or "").lower()
    return m.startswith("gemini-3") and "flash" in m and "lite" not in m


def _parse_429_info(err_body):
    err_low = str(err_body or "").lower()
    is_daily = any(tok in err_low for tok in ("perday", "per_day", "daily", "requests_per_model_per_day"))
    is_pm = any(tok in err_low for tok in ("perminute", "per_minute", "requests_per_minute", "rpm"))
    retry_after = None
    m_rd = re.search(r'"retrydelay"\s*:\s*"(\d+(?:\.\d+)?)s"', err_low) or re.search(r'retry in\s+(\d+(?:\.\d+)?)s', err_low)
    if m_rd:
        try:
            retry_after = float(m_rd.group(1))
        except Exception:
            retry_after = None
    if retry_after is not None and retry_after > 120:
        is_daily = True
    return is_daily, is_pm, retry_after


def mark_429(provider, daily=False, retry_after=None, per_minute=False):
    with _TR_LOCK:
        n = _COUNT_429.get(provider, 0) + 1
        _COUNT_429[provider] = n
        is_lim = bool(daily or (not per_minute and n >= 3))
        if is_lim:
            cooldown = 10**9
            tag = "sisa sesi (limit harian)" if daily else "sisa sesi"
        else:
            cooldown = max(15, min(90, int(round(retry_after)))) if retry_after else 60
            tag = f"{cooldown} dtk (limit/menit)" if per_minute else f"{cooldown}"
        _DOWN_UNTIL[provider] = time.time() + cooldown
    dlog(f"  [tr] {provider} kena 429 ke-{n}, jeda {tag}")


def _mark_5xx(provider):
    if not provider:
        return
    with _TR_LOCK:
        n = _COUNT_5XX.get(provider, 0) + 1
        _COUNT_5XX[provider] = n
        if n >= 2:
            _DOWN_UNTIL[provider] = time.time() + 30
            dlog(f"  [tr] {provider} kena 5xx/timeout ke-{n}, jeda 30 dtk")


def _reset_5xx(provider):
    if not provider:
        return
    with _TR_LOCK:
        _COUNT_5XX.pop(provider, None)


def is_down(provider):
    now = time.time()
    with _TR_LOCK:
        if now < _DOWN_UNTIL.get(provider, 0):
            return True
    p_str = str(provider or "")
    if "#k" not in p_str and p_str in set(globals().get("GEMINI_MODELS") or ()):
        keys = _get_gemini_keys()
        if len(keys) > 1:
            with _TR_LOCK:
                return all(now < _DOWN_UNTIL.get(f"{p_str}#k{idx}", 0) for idx in range(1, len(keys) + 1))
    return False


if "_get_secret" not in globals():
    _COLAB_SECRET_CACHE = {}
    _COLAB_USERDATA_UNAVAILABLE = False
    _SECRET_LOCK = threading.Lock()

    def _get_secret(name):
        global _COLAB_USERDATA_UNAVAILABLE
        if not _COLAB_USERDATA_UNAVAILABLE:
            with _SECRET_LOCK:
                has_cached = name in _COLAB_SECRET_CACHE
                cached = _COLAB_SECRET_CACHE.get(name) if has_cached else None
            if has_cached:
                if cached:
                    return cached
            else:
                try:
                    from google.colab import userdata
                except Exception:
                    _COLAB_USERDATA_UNAVAILABLE = True
                else:
                    try:
                        v = userdata.get(name)
                        val = str(v).strip() if v else ""
                    except Exception:
                        val = ""
                    with _SECRET_LOCK:
                        _COLAB_SECRET_CACHE[name] = val
                    if val:
                        return val
        return os.environ.get(name) or None
def _get_gemini_keys():
    fn = globals().get("_get_gemini_api_keys")
    if callable(fn):
        return fn()
    keys = []
    seen = set()
    for raw in [_get_secret("GEMINI_API_KEYS"), _get_secret("GEMINI_API_KEY")] + [
        _get_secret(f"GEMINI_API_KEY_{i}") for i in range(1, 11)
    ]:
        for part in re.split(r"[,;\r\n]+", str(raw or "").strip()):
            k = part.strip()
            if k and k not in seen:
                seen.add(k)
                keys.append(k)
    return keys


def apply_name_overrides(text):
    for k, v in NAME_OVERRIDES.items():
        if k in text:
            text = text.replace(k, v)
    return text


def _translate_via_api_ex(url, key, model, lines, timeout, max_tokens=None, down_key=None, context_lines=None):
    if down_key and is_down(down_key):
        return None, "down"
    if not key:
        return None, "quota"
    lines = [apply_name_overrides(x) for x in lines]
    ctx_block = ""
    if context_lines:
        ctx_items = [f"- {apply_name_overrides(str(c).strip())}" for c in context_lines if str(c).strip()]
        if ctx_items:
            ctx_block = "[KONTEKS SEBELUMNYA - JANGAN DITERJEMAHKAN]\n" + "\n".join(ctx_items) + "\n\n"
    user = ctx_block + "Terjemahkan baris-baris ini:\n" + "\n".join(
        f"{n}. {s}" for n, s in enumerate(lines, 1))
    payload = {"model": model,
               "messages": [{"role": "system", "content": _build_translate_system()},
                            {"role": "user", "content": user}],
               "temperature": 0}
    if _needs_no_reasoning(model):
        payload["reasoning_effort"] = "none"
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
            _reset_5xx(down_key)
            break
        except urllib.error.HTTPError as e:
            if e.code == 429:
                err_body = ""
                try:
                    err_body = (e.read() or b"").decode("utf-8", "ignore")
                except Exception:
                    pass
                is_daily, is_pm, retry_after = _parse_429_info(err_body)
                if down_key:
                    mark_429(down_key, daily=is_daily, retry_after=retry_after, per_minute=is_pm)
                return None, "quota"
            if e.code in (401, 403):
                if down_key:
                    with _TR_LOCK:
                        _DOWN_UNTIL[down_key] = time.time() + 10**9
                dlog(f"  [tr] {down_key or model} ditolak (HTTP {e.code}), key dilewati sisa sesi")
                return None, "quota"
            if e.code in (400, 404):
                if down_key:
                    with _TR_LOCK:
                        _DOWN_UNTIL[down_key] = time.time() + 10**9
                dlog(f"  [tr] {model} tidak tersedia (HTTP {e.code}), dilewati sisa sesi")
                return None, "model_unavailable"
            if e.code in (500, 502, 503, 504) and attempt == 1:
                dlog(f"  [tr] {model}: HTTP {e.code}, retry {TRANSLATE_RETRY_DELAY} dtk")
                time.sleep(TRANSLATE_RETRY_DELAY)
                continue
            _mark_5xx(down_key)
            dlog(f"  [tr] {model} gagal: HTTP {e.code}")
            return None, "transient"
        except Exception as e:
            if attempt == 1:
                dlog(f"  [tr] {model}: {type(e).__name__}, retry {TRANSLATE_RETRY_DELAY} dtk")
                time.sleep(TRANSLATE_RETRY_DELAY)
                continue
            _mark_5xx(down_key)
            dlog(f"  [tr] {model} gagal: {type(e).__name__}: {str(e)[:100]}")
            return None, "transient"
    if content is None:
        return None, "transient"
    indexed = {}
    dup_idx = False
    plain = []
    for ln in content.strip().splitlines():
        ln = ln.strip().replace("\u202f", " ").replace("\u00a0", " ")
        if not ln:
            continue
        plain.append(ln)
        m = re.match(r"^(\d+)[.)]\s*(.*)$", ln)
        if m:
            idx = int(m.group(1))
            if idx in indexed:
                dup_idx = True
            else:
                indexed[idx] = m.group(2).strip()
    if indexed:
        if dup_idx or len(indexed) != len(lines) or not all(i in indexed for i in range(1, len(lines) + 1)):
            dlog(f"  [tr] {model}: indeks baris tidak cocok ({len(indexed)} vs {len(lines)})")
            return None, "format"
        return [indexed[i] for i in range(1, len(lines) + 1)], "ok"
    if len(plain) != len(lines) or any(is_llm_meta_comment(x) for x in plain):
        dlog(f"  [tr] {model}: jumlah baris tidak cocok ({len(plain)} vs {len(lines)})")
        return None, "format"
    return plain, "ok"


def _translate_via_api(url, key, model, lines, timeout, max_tokens=None, down_key=None, context_lines=None):
    out, _ = _translate_via_api_ex(
        url, key, model, lines, timeout,
        max_tokens=max_tokens, down_key=down_key, context_lines=context_lines,
    )
    return out


def cf_translate(lines, model=None, context_lines=None):
    global _CF_KEY_WARNED
    m = model or LLAMA_MODEL
    key = _get_secret("CF_API_TOKEN")
    if not key or not CF_API_URL:
        if not _CF_KEY_WARNED:
            dlog("  [tr] Cloudflare/Llama dilewati: CF_ACCOUNT_ID atau CF_API_TOKEN tidak ada")
            _CF_KEY_WARNED = True
        return None
    return _translate_via_api(CF_API_URL, key, m, lines,
                              TRANSLATE_TIMEOUT, max_tokens=LLAMA_MAX_TOKENS,
                              down_key=m, context_lines=context_lines)


def llama_translate(lines, context_lines=None):
    return cf_translate(lines, LLAMA_MODEL, context_lines=context_lines)


def gemini_translate(lines, model, context_lines=None):
    global _GEMINI_KEY_WARNED, _GEMINI_RR_IDX
    keys = _get_gemini_keys()
    if not keys:
        if not _GEMINI_KEY_WARNED:
            dlog("  [tr] Gemini: GEMINI_API_KEY tidak ada di Colab Secrets "
                 "(tambah di Colab Secrets, lalu jalankan lagi)")
            _GEMINI_KEY_WARNED = True
        return None
    with _TR_LOCK:
        start = _GEMINI_RR_IDX % len(keys)
        _GEMINI_RR_IDX += 1
    order = [(start + off) % len(keys) for off in range(len(keys))]
    for k_pos in order:
        idx = k_pos + 1
        key = keys[k_pos]
        dk = model if len(keys) == 1 else f"{model}#k{idx}"
        out, kind = _translate_via_api_ex(
            GEMINI_API_URL, key, model, lines,
            TRANSLATE_TIMEOUT, down_key=dk, context_lines=context_lines,
        )
        if kind == "ok" and out is not None:
            return out
        if kind == "model_unavailable":
            with _TR_LOCK:
                _DOWN_UNTIL[model] = time.time() + 10**9
                for j in range(1, len(keys) + 1):
                    _DOWN_UNTIL[f"{model}#k{j}"] = time.time() + 10**9
            return None
        if kind in ("transient", "format"):
            return None
    return None


def tiprouter_translate(lines, model, context_lines=None):
    global _TIPROUTER_KEY_WARNED
    key = _get_secret("TIPROUTER_API_KEY")
    if not key:
        if not _TIPROUTER_KEY_WARNED:
            dlog("  [tr] TipRouter: TIPROUTER_API_KEY tidak ada di Colab Secrets")
            _TIPROUTER_KEY_WARNED = True
        return None
    return _translate_via_api(TIPROUTER_URL, key, model, lines,
                              TRANSLATE_TIMEOUT, down_key="step", context_lines=context_lines)


def _cf_chunk_lim(model, base_lim):
    m = str(model or "").lower()
    if "sea-lion" in m or "gemma" in m:
        return base_lim
    return min(base_lim, int(globals().get("LLAMA_CHUNK", 25)))


_ASR_TAG_RE = re.compile(r"^\s*\[ASR\]\s*:?\s*", re.IGNORECASE)


def _is_asr_gap_seg(seg):
    return str((seg or {}).get("source") or "").strip().lower() == "funasr-gap"


def _format_prompt_line(zh, is_asr):
    return f"[ASR] {zh}" if is_asr else zh


def _clean_id(text):
    text = _ASR_TAG_RE.sub("", str(text or "")).strip().replace("\u202f", " ").replace("\u00a0", " ")
    text = re.sub(r"\*{1,2}([^*\n]+?)\*{1,2}", r"\1", text)
    if len(text) >= 2 and text[0] in "\"“”'" and text[-1] in "\"“”'":
        text = text[1:-1].strip()
    return " ".join(text.split())


def _cache_key(zh):
    gh = globals().get("GLOSSARY_HASH", "default")
    return f"{gh}:{zh}"


def _cache_get(zh):
    ck = _cache_key(zh)
    if ck in _cache:
        return _cache[ck]
    return _cache.get(zh)


def _available_translate_providers():
    global _CF_KEY_WARNED, _GEMINI_KEY_WARNED, _TIPROUTER_KEY_WARNED
    tr_prov = str(globals().get("TRANSLATE_PROVIDER", "auto") or "auto").lower()
    tip_on = bool(globals().get("TIPROUTER_ENABLED", False))
    aktif = []
    pending_logs = []
    warn_cf = warn_gem = warn_tip = False
    if tr_prov in ("gemini", "auto"):
        if _get_gemini_keys():
            aktif.extend(GEMINI_MODELS)
        elif not _GEMINI_KEY_WARNED:
            pending_logs.append(f"  [tr] Gemini ({len(GEMINI_MODELS)} varian) dilewati: GEMINI_API_KEY tidak ada")
            warn_gem = True
    if tr_prov in ("cloudflare", "cf", "llama", "auto"):
        if _get_secret("CF_API_TOKEN") and CF_API_URL:
            aktif.extend(globals().get("CF_MODELS") or [LLAMA_MODEL])
        elif not _CF_KEY_WARNED:
            pending_logs.append("  [tr] Cloudflare/Llama dilewati: CF_ACCOUNT_ID atau CF_API_TOKEN tidak ada")
            warn_cf = True
    if tip_on:
        if _get_secret("TIPROUTER_API_KEY"):
            aktif.append("step")
        elif not _TIPROUTER_KEY_WARNED:
            pending_logs.append("  [tr] Step dilewati: TIPROUTER_API_KEY tidak ada")
            warn_tip = True
    if not aktif:
        for msg in pending_logs:
            dlog(msg)
        return []
    for msg in pending_logs:
        dlog(msg)
    if warn_cf:
        _CF_KEY_WARNED = True
    if warn_gem:
        _GEMINI_KEY_WARNED = True
    if warn_tip:
        _TIPROUTER_KEY_WARNED = True
    return aktif


def _call_raw_llm(prompt):
    cands = []
    gem_keys = _get_gemini_keys()
    for _k_idx, gem_tok in enumerate(gem_keys, 1):
        for m in GEMINI_MODELS:
            dk = m if len(gem_keys) == 1 else f"{m}#k{_k_idx}"
            if not is_down(dk):
                cands.append((GEMINI_API_URL, gem_tok, m, dk))
    cf_tok = _get_secret("CF_API_TOKEN")
    if cf_tok and CF_API_URL:
        for _cfm in (globals().get("CF_MODELS") or [LLAMA_MODEL]):
            if not is_down(_cfm):
                cands.append((CF_API_URL, cf_tok, _cfm, _cfm))
    tip_tok = _get_secret("TIPROUTER_API_KEY") if globals().get("TIPROUTER_ENABLED", False) else ""
    if tip_tok and not is_down("step"):
        cands.append((TIPROUTER_URL, tip_tok, STEP_MODEL, "step"))
    for url, key, model, down_k in cands:
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0}
        req = urllib.request.Request(
            url, method="POST",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=TRANSLATE_TIMEOUT) as r:
                body = json.loads(r.read() or b"{}")
            return body["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            if e.code == 429:
                mark_429(down_k)
        except Exception:
            continue
    return ""


def run_auto_glossary(videos, max_eps=10, max_lines=300):
    global DRAMA_CONTEXT, GLOSSARY_NAMES, NAME_OVERRIDES, ROLE_WORDS, GLOSSARY_HASH
    ctx = globals().get("DRAMA_CONTEXT") or {}
    if not globals().get("AUTO_GLOSSARY", True) or ctx.get("locked") is True or ctx.get("auto_glossary_done"):
        return False
    ctx_path = os.path.join(BASE_OUT_DIR, "drama_context.yaml") if globals().get("BASE_OUT_DIR") else ""
    if ctx_path and os.path.exists(ctx_path):
        try:
            import yaml
            raw_y = yaml.safe_load(open(ctx_path, encoding="utf-8").read()) or {}
            if raw_y.get("locked") is True or raw_y.get("auto_glossary_done"):
                return False
        except Exception:
            pass
    zh_lines = []
    vlist = list(videos or ())
    if max_eps and len(vlist) > max_eps:
        if max_eps == 1:
            vlist = [vlist[0]]
        else:
            step = (len(vlist) - 1) / float(max_eps - 1)
            idxs = sorted({int(round(k * step)) for k in range(max_eps)})
            vlist = [vlist[idx] for idx in idxs]
        per_ep_cap = max(20, max_lines // max(1, len(vlist)))
    else:
        vlist = vlist[:max_eps] if max_eps else vlist
        per_ep_cap = max_lines
    for vp in vlist:
        stem = os.path.splitext(os.path.basename(vp))[0]
        ep_json = os.path.join(PER_EP_DIR, f"{stem}_ocr.json")
        if not os.path.exists(ep_json):
            continue
        try:
            segs = json.load(open(ep_json, encoding="utf-8")).get("segments", [])
        except Exception:
            continue
        ep_added = 0
        for s in segs:
            t = (s.get("text_zh") or "").strip()
            dur = max(0.0, float(s.get("end", 0.0)) - float(s.get("start", 0.0)))
            if not t or not has_mandarin(t):
                continue
            if len(t) > 28 or is_flash_gibberish(t, dur):
                continue
            if dur <= 0.45 and (len(t) > 16 or float(s.get("conf", 1.0)) < 0.85):
                continue
            zh_lines.append(t)
            ep_added += 1
            if len(zh_lines) >= max_lines or ep_added >= per_ep_cap:
                break
        if len(zh_lines) >= max_lines:
            break
    if not zh_lines:
        return False
    prompt = build_auto_glossary_prompt(zh_lines, ctx)
    llm_fn = globals().get("auto_glossary_llm_fn") or _call_raw_llm
    raw_resp = llm_fn(prompt)
    parsed = _parse_json_object(raw_resp)
    if not parsed:
        dlog("[glossary] auto-glossary: respon LLM kosong/tidak valid, dilewati")
        return False
    updated, changed = merge_auto_glossary(ctx_path, parsed, log_fn=dlog)
    if changed:
        DRAMA_CONTEXT = updated
        GLOSSARY_NAMES = dict(updated.get("names") or {})
        NAME_OVERRIDES = dict(updated.get("overrides") or {})
        ROLE_WORDS = tuple(updated.get("role_words") or _DEFAULT_ROLE_WORDS)
        GLOSSARY_HASH = context_hash(updated)
    return changed


def _translate_segments_episode_mode(segs, bar=None, stem=""):
    min_pt = int(globals().get("PASSTHROUGH_MIN_LEN", 5))
    n_passthrough = n_noise = 0
    ep_items = []
    for idx, s in enumerate(segs):
        if s.get("drop"):
            continue
        zh = (s.get("text_zh") or "").strip()
        if not zh:
            s["text_id"] = ""
            continue
        if not has_mandarin(zh):
            inti = re.sub(r"[^0-9A-Za-z]", "", zh)
            if len(inti) < min_pt or is_latin_ocr_noise(zh):
                s["text_id"] = ""
                s["drop"] = True
                n_noise += 1
            else:
                s["text_id"] = _clean_id(zh)
                n_passthrough += 1
            continue
        if not (s.get("text_id") or "").strip():
            ep_items.append((idx, zh))
    if n_passthrough:
        dlog(f"  [tr] {n_passthrough} baris non-Mandarin diteruskan apa adanya")
    if n_noise:
        dlog(f"  [tr] {n_noise} baris noise non-Mandarin dibuang")

    stats = {}
    drop_votes = {}
    if ep_items:
        aktif = _available_translate_providers()
        if not aktif:
            raise RuntimeError("Tidak ada provider terjemahan yang punya key")
        active_providers = len(aktif)
        ep_chunk_lim = max(1, int(globals().get("TRANSLATE_EPISODE_CHUNK", 80)))
        ctx_n = max(0, int(globals().get("TRANSLATE_CONTEXT_LINES", 4)))
        bisect_min = max(1, int(globals().get("TRANSLATE_BISECT_MIN", 25)))

        def _invoke(fn, lines, ctx_lines):
            if ctx_lines:
                try:
                    return fn(lines, context_lines=ctx_lines)
                except TypeError:
                    pass
            return fn(lines)

        def _save_item(seg_idx, zh, id_, prov):
            s = segs[seg_idx]
            tr = s.get("track") or "dialog"
            id_clean = _ASR_TAG_RE.sub("", str(id_ or "")).strip()
            if is_llm_meta_comment(id_clean):
                return False
            if is_drop_translation(id_clean):
                need_votes = 1 if active_providers <= 1 else 2
                if _is_asr_gap_seg(s) or can_drop_source_zh(zh, tr):
                    s["drop"] = True
                    s["text_id"] = ""
                    stats[prov] = stats.get(prov, 0) + 1
                    return True
                voters = drop_votes.setdefault(seg_idx, set())
                voters.add(prov)
                if len(voters) >= need_votes:
                    s["drop"] = True
                    s["text_id"] = ""
                    stats[prov] = stats.get(prov, 0) + 1
                    return True
                return False
            if id_clean and id_clean != zh and not has_mandarin(id_clean):
                s["text_id"] = _clean_id(id_clean)
                stats[prov] = stats.get(prov, 0) + 1
                return True
            return False

        def _pending_indices():
            out_p = []
            for seg_idx, zh in ep_items:
                s = segs[seg_idx]
                if not s.get("drop") and not (s.get("text_id") or "").strip():
                    out_p.append((seg_idx, zh))
            return out_p

        def _run_ep_rung(fn, label, down_key=None, chunk_lim=None):
            if down_key and is_down(down_key):
                return
            still = _pending_indices()
            if not still:
                return
            dlog(f"  [tr] {len(still)} baris -> {label} (episode-context)")
            if bar is not None:
                bar.set_postfix_str(f"{stem} {label} {len(still)} baris", refresh=False)
            cs = max(1, int(chunk_lim or ep_chunk_lim))

            def _call_slice(slice_items, ctx_lines):
                if down_key and is_down(down_key):
                    return 0
                raw_lines = [zh for _, zh in slice_items]
                prompt_lines = [_format_prompt_line(zh, _is_asr_gap_seg(segs[s_idx])) for s_idx, zh in slice_items]
                out = _invoke(fn, prompt_lines, ctx_lines)
                if isinstance(out, list) and len(out) == len(slice_items):
                    shift_reason = detect_batch_alignment_shift(
                        raw_lines, out, glossary_names=globals().get("GLOSSARY_NAMES") or {}
                    )
                    if shift_reason:
                        dlog(f"  [tr] {label} terdeteksi pergeseran baris ({shift_reason}), "
                             f"tolak batch {len(slice_items)} baris")
                    else:
                        saved = 0
                        for (s_idx, zh), id_ in zip(slice_items, out):
                            if _save_item(s_idx, zh, id_, label):
                                saved += 1
                        return saved
                if down_key and is_down(down_key):
                    return 0
                if len(slice_items) > bisect_min:
                    mid = len(slice_items) // 2
                    left = _call_slice(slice_items[:mid], ctx_lines)
                    right_ctx = [zh for _, zh in slice_items[max(0, mid - ctx_n):mid]] if ctx_n else []
                    right = _call_slice(slice_items[mid:], right_ctx)
                    return left + right
                return 0

            for start_i in range(0, len(still), cs):
                sl = still[start_i:start_i + cs]
                prev_ctx = [zh for _, zh in still[max(0, start_i - ctx_n):start_i]] if (start_i > 0 and ctx_n) else []
                _call_slice(sl, prev_ctx)

        cf_set = set(globals().get("CF_MODELS") or [LLAMA_MODEL])
        for _prov in aktif:
            if _prov == "llama" or _prov in cf_set:
                _cf_m = LLAMA_MODEL if _prov == "llama" else _prov
                _run_ep_rung(
                    lambda chunk, context_lines=None, _m=_cf_m: cf_translate(chunk, _m, context_lines=context_lines)
                    if context_lines else cf_translate(chunk, _m),
                    _prov, down_key=_prov,
                    chunk_lim=_cf_chunk_lim(_cf_m, ep_chunk_lim),
                )
            elif _prov == "step":
                _run_ep_rung(lambda chunk, context_lines=None: tiprouter_translate(chunk, STEP_MODEL, context_lines=context_lines)
                             if context_lines else tiprouter_translate(chunk, STEP_MODEL), "step", down_key="step", chunk_lim=ep_chunk_lim)
            else:
                _run_ep_rung(lambda chunk, context_lines=None, _m=_prov: gemini_translate(chunk, _m, context_lines=context_lines)
                             if context_lines else gemini_translate(chunk, _m), _prov, down_key=_prov, chunk_lim=ep_chunk_lim)

    done = sum(1 for s in segs if not s.get("drop") and s.get("text_id"))
    failed_final = []
    for s in segs:
        if s.get("drop"):
            continue
        zh = (s.get("text_zh") or "").strip()
        if zh and not s.get("text_id"):
            failed_final.append({"start": s.get("start"), "end": s.get("end"),
                                 "text_zh": zh, "reason": "all_providers_failed"})
    _stat_parts = " ".join(f"{k}={v}" for k, v in stats.items() if v) or "none=0"
    dlog(f"  [tr] {_stat_parts} gagal={len(failed_final)} | {done}/{len(segs)} segmen")
    return segs, failed_final


def translate_segments(segs, bar=None, stem=""):
    if str(globals().get("TRANSLATE_MODE", "episode")).lower() == "episode":
        return _translate_segments_episode_mode(segs, bar=bar, stem=stem)
    todo = []
    n_passthrough = 0
    n_noise = 0
    min_pt = int(globals().get("PASSTHROUGH_MIN_LEN", 5))
    zh_tracks = {}
    zh_sources = {}
    for s in segs:
        zh = (s.get("text_zh") or "").strip()
        tr = s.get("track") or "dialog"
        if zh:
            zh_tracks.setdefault(zh, set()).add(tr)
            zh_sources.setdefault(zh, set()).add(str(s.get("source") or "").strip().lower())
        cached = _cache_get(zh) if zh else None
        if not zh:
            s["text_id"] = ""
        elif cached == "__DROP_CONFIRMED__" or (cached == "__DROP__" and (_is_asr_gap_seg(s) or can_drop_source_zh(zh, tr))):
            s["text_id"] = ""
            s["drop"] = True
            n_noise += 1
        elif cached is not None and cached not in ("__DROP__", "__DROP_CONFIRMED__"):
            s["text_id"] = cached
        elif not has_mandarin(zh):
            inti = re.sub(r"[^0-9A-Za-z]", "", zh)
            if len(inti) < min_pt or is_latin_ocr_noise(zh):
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
        dlog(f"  [tr] {n_noise} baris noise non-Mandarin dibuang")

    uniq = list(dict.fromkeys(todo))
    stats = {}
    drop_votes = {}
    active_providers = 2

    def _is_asr_zh(zh):
        srcs = zh_sources.get(zh) or set()
        return bool(srcs) and srcs == {"funasr-gap"}

    def _can_drop_zh(zh):
        return _is_asr_zh(zh) or all(can_drop_source_zh(zh, tr) for tr in zh_tracks.get(zh, ("dialog",)))

    def _batch_ok(chunk, out):
        return isinstance(out, list) and len(out) == len(chunk)

    def _simpan(chunk, out, prov):
        n = 0
        need_votes = 1 if active_providers <= 1 else 2
        import contextlib
        _lock = globals().get("_CACHE_LOCK")
        _cm = _lock if _lock is not None else contextlib.nullcontext()
        with _cm:
            for zh, id_ in zip(chunk, out):
                id_clean = _ASR_TAG_RE.sub("", str(id_ or "")).strip()
                if is_llm_meta_comment(id_clean):
                    continue
                if is_drop_translation(id_clean):
                    if _can_drop_zh(zh):
                        ck = _cache_key(zh)
                        _cache[ck] = "__DROP__"
                        stats[prov] = stats.get(prov, 0) + 1
                        _cache_prov[ck] = prov
                        n += 1
                    else:
                        voters = drop_votes.setdefault(zh, set())
                        voters.add(prov)
                        if len(voters) >= need_votes:
                            ck = _cache_key(zh)
                            _cache[ck] = "__DROP_CONFIRMED__"
                            stats[prov] = stats.get(prov, 0) + 1
                            _cache_prov[ck] = prov
                            n += 1
                elif id_clean and id_clean != zh and not has_mandarin(id_clean):
                    ck = _cache_key(zh)
                    _cache[ck] = _clean_id(id_clean)
                    stats[prov] = stats.get(prov, 0) + 1
                    _cache_prov[ck] = prov
                    n += 1
        return n

    def _belum():
        out_u = []
        for zh in uniq:
            c = _cache_get(zh)
            if c is None or (c == "__DROP__" and not _can_drop_zh(zh)) or (c not in ("__DROP__", "__DROP_CONFIRMED__") and has_mandarin(c or zh)):
                out_u.append(zh)
        return out_u

    def _run_rung(fn, label, down_key=None, chunk_size=None):
        still = _belum()
        if not still:
            return
        dlog(f"  [tr] {len(still)} baris -> {label}")
        if bar is not None:
            bar.set_postfix_str(f"{stem} {label} {len(still)} baris", refresh=False)
        bisect_min = max(1, int(globals().get("TRANSLATE_BISECT_MIN", 25)))
        cs = max(1, int(chunk_size or TRANSLATE_CHUNK))

        def _call_with_bisect(chunk):
            if down_key and is_down(down_key):
                return 0
            prompt_chunk = [_format_prompt_line(z, _is_asr_zh(z)) for z in chunk]
            out = fn(prompt_chunk)
            if _batch_ok(chunk, out):
                shift_reason = detect_batch_alignment_shift(
                    chunk, out, glossary_names=globals().get("GLOSSARY_NAMES") or {}
                )
                if shift_reason:
                    dlog(f"  [tr] {label} terdeteksi pergeseran baris ({shift_reason}), "
                         f"tolak batch {len(chunk)} baris")
                else:
                    n_saved = _simpan(chunk, out, label)
                    return n_saved
            if down_key and is_down(down_key):
                return 0
            if len(chunk) > bisect_min:
                mid = len(chunk) // 2
                dlog(f"  [tr] {label} pecah chunk {len(chunk)} -> {mid}+{len(chunk) - mid}")
                return _call_with_bisect(chunk[:mid]) + _call_with_bisect(chunk[mid:])
            return 0

        n_total = 0
        for i in range(0, len(still), cs):
            chunk = still[i:i + cs]
            n_saved = _call_with_bisect(chunk)
            n_total += n_saved
            dlog(f"  [tr] {label} tersimpan {n_saved}/{len(chunk)} (sisa {len(_belum())})")
            if bar is not None:
                bar.set_postfix_str(f"{stem} {label} {n_saved}/{len(chunk)}", refresh=False)
        if n_total > 0:
            save_cache()
        dlog(f"  [tr] {label} total tersimpan {n_total}/{len(still)} (sisa {len(_belum())})")
        if bar is not None:
            bar.set_postfix_str(f"{stem} {label} {n_total}/{len(still)}", refresh=False)

    if _belum():
        aktif = _available_translate_providers()
        if not aktif:
            raise RuntimeError("Tidak ada provider terjemahan yang punya key")
        active_providers = len(aktif)
        cf_set = set(globals().get("CF_MODELS") or [LLAMA_MODEL])
        for _prov in aktif:
            if _prov == "llama" or _prov in cf_set:
                _cf_m = LLAMA_MODEL if _prov == "llama" else _prov
                _run_rung(lambda chunk, _m=_cf_m: cf_translate(chunk, _m), _prov, down_key=_prov,
                          chunk_size=_cf_chunk_lim(_cf_m, TRANSLATE_CHUNK))
            elif _prov == "step":
                _run_rung(lambda chunk: tiprouter_translate(chunk, STEP_MODEL), "step", down_key="step")
            else:
                _run_rung(lambda chunk, _m=_prov: gemini_translate(chunk, _m), _prov, down_key=_prov)

    for s in segs:
        if s.get("drop"):
            continue
        zh = (s.get("text_zh") or "").strip()
        if zh:
            cand = _cache_get(zh)
            tr = s.get("track") or "dialog"
            if cand == "__DROP_CONFIRMED__" or ((cand == "__DROP__" or (cand and is_drop_translation(cand))) and (_is_asr_gap_seg(s) or can_drop_source_zh(zh, tr))):
                s["drop"] = True
                s["text_id"] = ""
                continue
            if cand in ("__DROP__", "__DROP_CONFIRMED__") or is_drop_translation(cand):
                cand = ""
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
    _stat_parts = " ".join(f"{k}={v}" for k, v in stats.items() if v) or "none=0"
    dlog(f"  [tr] {_stat_parts} gagal={len(failed_final)} | {done}/{len(segs)} segmen")
    return segs, failed_final


def _track_missing_count(segs):
    return sum(
        1 for s in (segs or ())
        if (s.get("text_zh") or "").strip()
        and not s.get("drop")
        and not (s.get("text_id") or "").strip()
    )


def _reuse_ocr_translations_for_hybrid(ocr_segs, hyb_segs):
    exact_map = {}
    start_map = {}
    for s in (ocr_segs or ()):
        zh = (s.get("text_zh") or "").strip()
        if not zh:
            continue
        is_drop = bool(s.get("drop"))
        tid = (s.get("text_id") or "").strip()
        if not is_drop and not tid:
            continue
        try:
            st2 = round(float(s.get("start", 0.0)), 2)
            en2 = round(float(s.get("end", 0.0)), 2)
        except (TypeError, ValueError):
            continue
        val = (tid, is_drop)
        exact_map.setdefault((st2, en2, zh), val)
        start_map.setdefault((st2, zh), val)

    reused = 0
    for s in (hyb_segs or ()):
        if s.get("drop") or (s.get("text_id") or "").strip():
            continue
        src = str(s.get("source") or "").strip().lower()
        if src in ("funasr-gap", "funasr-verify"):
            continue
        zh = (s.get("text_zh") or "").strip()
        if not zh:
            continue
        try:
            st2 = round(float(s.get("start", 0.0)), 2)
            en2 = round(float(s.get("end", 0.0)), 2)
        except (TypeError, ValueError):
            continue
        hit = exact_map.get((st2, en2, zh)) or start_map.get((st2, zh))
        if hit is None:
            continue
        tid, is_drop = hit
        if is_drop:
            s["drop"] = True
            s["text_id"] = ""
        else:
            s["text_id"] = tid
        reused += 1
    return reused


def _translate_extra_track(segs, stem, tag, label, out_srt, bar=None):
    if not isinstance(segs, list) or not segs:
        return segs, True
    if globals().get("NAMECARD_MODE", "overlay") == "drop":
        segs, _ = drop_name_cards(segs)
    miss = _track_missing_count(segs)
    if miss:
        dlog(f"[tr] {tag}{stem} ({label}): {len(segs)} segmen, {miss} baru")
        segs, failed_extra = translate_segments(segs, bar=bar, stem=stem)
        if failed_extra:
            dlog(f"[tr] {tag}{stem} ({label}): GAGAL {len(failed_extra)} baris")
            return segs, False
    segs = merge_consecutive_duplicate_id(segs)
    segs, _ = normalize_segments(segs)
    assert_valid_segments(segs, where=f"translate {stem} ({label})")
    write_srt(segs, out_srt, "text_id")
    return segs, True


def translate_episode(vid_path, i=None, total=None, bar=None):
    stem = os.path.splitext(os.path.basename(vid_path))[0]
    ep_json = os.path.join(PER_EP_DIR, f"{stem}_ocr.json")
    out_id_srt = os.path.join(PER_EP_DIR, f"{stem}_id.srt")
    out_hyb_srt = os.path.join(PER_EP_DIR, f"{stem}_id_hybrid.srt")
    out_asr_srt = os.path.join(PER_EP_DIR, f"{stem}_id_asr.srt")
    tag = f"{i}/{total} " if i is not None else ""
    if not os.path.exists(ep_json):
        dlog(f"[tr] {tag}{stem}: skip (belum OCR)")
        if bar is not None:
            bar.set_postfix_str(f"{stem} skip", refresh=False)
        return False
    with open(ep_json, encoding="utf-8") as f:
        payload = json.load(f)
    segs = payload.get("segments_ocr") if isinstance(payload.get("segments_ocr"), list) else payload.get("segments", [])
    hyb_raw = payload.get("segments_hybrid") if isinstance(payload.get("segments_hybrid"), list) else None
    asr_raw = payload.get("segments_asr") if isinstance(payload.get("segments_asr"), list) else None
    _n_cards = 0
    if globals().get("NAMECARD_MODE", "overlay") == "drop":
        segs, _n_cards = drop_name_cards(segs)
        if _n_cards:
            payload["segments"] = segs
            payload["segments_ocr"] = segs
            dlog(f"[tr] {tag}{stem}: kartu nama dibuang: {_n_cards}")
    _gh = globals().get("GLOSSARY_HASH", "")
    missing = _track_missing_count(segs)
    hyb_need = bool(hyb_raw) and (_track_missing_count(hyb_raw) > 0 or not os.path.exists(out_hyb_srt))
    asr_need = bool(asr_raw) and (_track_missing_count(asr_raw) > 0 or not os.path.exists(out_asr_srt))
    review_path = os.path.join(PER_EP_DIR, f"{stem}_review.json")
    if (not missing and not hyb_need and not asr_need
            and os.path.exists(out_id_srt) and payload.get("glossary_hash", _gh) == _gh):
        if os.path.exists(review_path):
            try:
                os.remove(review_path)
            except OSError:
                pass
        if str(globals().get("TRANSLATE_MODE", "episode")).lower() == "episode":
            segs = merge_consecutive_duplicate_id(segs)
            segs, _nstats = normalize_segments(segs)
            if (_n_cards or _nstats["trimmed"] or _nstats["dropped"]
                    or _nstats["wrapped"] or _nstats["split"]):
                assert_valid_segments(segs, where=f"translate {stem}")
                payload["segments"] = segs
                payload["segments_ocr"] = segs
                write_json_atomic(ep_json, payload)
                write_srt(segs, out_id_srt, "text_id")
                dlog(f"[tr] {tag}{stem}: dinormalisasi ulang "
                     f"durasi_dipangkas={_nstats['trimmed']} dibuang={_nstats['dropped']} "
                     f"dibungkus={_nstats['wrapped']} dipecah={_nstats['split']}")
            else:
                dlog(f"[tr] {tag}{stem}: skip ({len(segs)} segmen sudah diterjemah)")
            if bar is not None:
                bar.set_postfix_str(f"{stem} skip", refresh=False)
            return True
        segs, failed_final = translate_segments(segs, bar=bar, stem=stem)
        payload["segments"] = segs
        payload["segments_ocr"] = segs
        if failed_final:
            review_path = os.path.join(PER_EP_DIR, f"{stem}_review.json")
            write_json_atomic(review_path, {"episode": stem, "failed": failed_final})
            with _TR_LOCK:
                globals().setdefault("FAILED_EPISODES", []).append(
                    {"episode": stem, "failed": len(failed_final), "review": review_path}
                )
            dlog(f"[tr] {tag}{stem}: GAGAL {len(failed_final)} baris, daftar review: {review_path}")
            if str(globals().get("TRANSLATE_ON_ERR", "continue")).lower() == "raise":
                raise RuntimeError(
                    f"translate gagal {len(failed_final)} baris di {stem} (lihat {review_path})"
                )
            return False
        segs = merge_consecutive_duplicate_id(segs)
        segs, _nstats = normalize_segments(segs)
        if (_n_cards or _nstats["trimmed"] or _nstats["dropped"]
                or _nstats["wrapped"] or _nstats["split"]):
            payload["segments"] = segs
            payload["segments_ocr"] = segs
            write_json_atomic(ep_json, payload)
            write_srt(segs, out_id_srt, "text_id")
            dlog(f"[tr] {tag}{stem}: dinormalisasi ulang "
                 f"durasi_dipangkas={_nstats['trimmed']} dibuang={_nstats['dropped']} "
                 f"dibungkus={_nstats['wrapped']} dipecah={_nstats['split']}")
        else:
            dlog(f"[tr] {tag}{stem}: skip ({len(segs)} segmen sudah diterjemah)")
        if os.path.exists(review_path):
            try:
                os.remove(review_path)
            except OSError:
                pass
        if bar is not None:
            bar.set_postfix_str(f"{stem} skip", refresh=False)
        return True
    if missing or not os.path.exists(out_id_srt) or payload.get("glossary_hash", _gh) != _gh:
        dlog(f"[tr] {tag}{stem}: {len(segs)} segmen, {missing} baru")
        if bar is not None:
            bar.set_postfix_str(f"{stem} {missing} baru", refresh=False)
        segs, failed_final = translate_segments(segs, bar=bar, stem=stem)
        payload["segments"] = segs
        payload["segments_ocr"] = segs
        if failed_final:
            write_json_atomic(review_path, {"episode": stem, "failed": failed_final})
            with _TR_LOCK:
                globals().setdefault("FAILED_EPISODES", []).append(
                    {"episode": stem, "failed": len(failed_final), "review": review_path}
                )
            dlog(f"[tr] {tag}{stem}: GAGAL {len(failed_final)} baris, "
                 f"daftar review: {review_path}")
            if str(globals().get("TRANSLATE_ON_ERR", "continue")).lower() == "raise":
                raise RuntimeError(
                    f"translate gagal {len(failed_final)} baris di {stem} "
                    f"(lihat {review_path}); perbaiki API key / koneksi lalu jalankan "
                    f"cell ini lagi — hanya baris di daftar review yang dicoba ulang")
            return False
    if os.path.exists(review_path):
        try:
            os.remove(review_path)
        except OSError:
            pass
    _nonzh = []
    for s in segs:
        _zh = (s.get("text_zh") or "").strip()
        if _zh and not has_mandarin(_zh):
            row = {"start": s.get("start"), "end": s.get("end"), "text_zh": _zh}
            if s.get("drop"):
                row["reason"] = "noise_pendek"
            _nonzh.append(row)
    ocr_pre_norm = [dict(s) for s in segs]
    segs = merge_consecutive_duplicate_id(segs)
    segs, _nstats = normalize_segments(segs)
    assert_valid_segments(segs, where=f"translate {stem}")
    payload["segments"] = segs
    payload["segments_ocr"] = segs
    if hyb_raw:
        _reused_hyb = _reuse_ocr_translations_for_hybrid(ocr_pre_norm, hyb_raw)
        if _reused_hyb:
            dlog(f"[tr] {tag}{stem} (hybrid): reuse {_reused_hyb}/{len(hyb_raw)} segmen dari OCR")
        hyb_done, _hyb_ok = _translate_extra_track(hyb_raw, stem, tag, "hybrid", out_hyb_srt, bar=bar)
        payload["segments_hybrid"] = hyb_done
    if asr_raw:
        asr_done, _asr_ok = _translate_extra_track(asr_raw, stem, tag, "asr", out_asr_srt, bar=bar)
        payload["segments_asr"] = asr_done
    payload["glossary_hash"] = _gh
    dlog(f"[tr] {tag}{stem}: normalisasi "
         f"durasi_dipangkas={_nstats['trimmed']} dibuang={_nstats['dropped']} "
         f"dibungkus={_nstats['wrapped']} dipecah={_nstats['split']}")
    write_json_atomic(ep_json, payload)
    write_srt(segs, out_id_srt, "text_id")
    if _nonzh:
        write_json_atomic(os.path.join(PER_EP_DIR, f"{stem}_review_nonzh.json"),
                          {"episode": stem, "non_mandarin": _nonzh})
    if bar is not None:
        bar.set_postfix_str(f"{stem} {len(segs)} segmen", refresh=False)
    return True


translate_episode_v3 = translate_episode


if MAX_EPISODES != 0 and callable(globals().get("ensure_series_on_progress")):
    ensure_series_on_progress("translate")

t_tr0 = time.time()
FAILED_EPISODES = []
videos = list_episode_videos(EPISODES_DIR, MAX_EPISODES)
if videos and globals().get("AUTO_DRAMA_CONTEXT", True) and callable(globals().get("refresh_drama_context")):
    _prev_ep_dir_tr = EPISODES_DIR
    refresh_drama_context(auto_extract=True)
    if os.path.abspath(EPISODES_DIR) != os.path.abspath(_prev_ep_dir_tr):
        videos = list_episode_videos(EPISODES_DIR, MAX_EPISODES)
if videos and globals().get("AUTO_GLOSSARY", True):
    run_auto_glossary(videos)
dlog(f"[tr] {len(videos)} episode (maks {MAX_EPISODES}) | mode={globals().get('TRANSLATE_MODE', 'episode')} | cache {len(_cache)} entri")

_n_tr_proc = 0
_n_tr_skip = 0
_n_tr_workers = max(1, int(globals().get("TRANSLATE_WORKERS", 1) or 1))
_tr_bar = tqdm(total=len(videos), desc="[tr]", mininterval=1.0)
if _n_tr_workers <= 1 or len(videos) <= 1:
    for i, vid_path in enumerate(videos, 1):
        _tr_bar.set_postfix_str(os.path.basename(vid_path), refresh=False)
        if translate_episode(vid_path, i, len(videos), bar=_tr_bar):
            _n_tr_proc += 1
        else:
            _n_tr_skip += 1
        _tr_bar.update(1)
else:
    dlog(f"[tr] mode paralel {_n_tr_workers} worker")
    with concurrent.futures.ThreadPoolExecutor(max_workers=_n_tr_workers) as _tr_ex:
        _tr_futs = {
            _tr_ex.submit(translate_episode, vp, idx, len(videos), None): os.path.basename(vp)
            for idx, vp in enumerate(videos, 1)
        }
        for _fut in concurrent.futures.as_completed(_tr_futs):
            _vp_nm = _tr_futs[_fut]
            _ok = _fut.result()
            _tr_bar.update(1)
            if _ok:
                _n_tr_proc += 1
                _tr_bar.set_postfix_str(f"{_vp_nm} OK", refresh=False)
            else:
                _n_tr_skip += 1
                _tr_bar.set_postfix_str(f"{_vp_nm} skip", refresh=False)
_tr_bar.close()

_dt_tr = time.time() - t_tr0
if "STAGE_TIMES" in globals():
    STAGE_TIMES["translate"] = _dt_tr
print(f"[tr] selesai: {_n_tr_proc} diproses, {_n_tr_skip} dilewati, {_dt_tr:.1f} dtk", flush=True)
if FAILED_EPISODES:
    print(f"[tr] PERINGATAN {len(FAILED_EPISODES)} episode gagal translate: "
          + ", ".join(x["episode"] for x in FAILED_EPISODES), flush=True)
