#!/root/suba-0c3r/.venv/bin/python
import concurrent.futures
import configparser
import datetime
try:
    import fcntl
except ImportError:
    fcntl = None
import html
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time

import requests

BOT_DIR = "/root/suba-bot"
ENV_FILE = os.path.join(BOT_DIR, ".env")
SUBA_REPO = "/root/suba-0c3r"
SUBA_BIN = "/usr/local/bin/suba"
COLAB_BIN = "/usr/local/bin/colab"
VAULT_ENV_FILE = os.environ.get("HGDL_ENV_FILE", "/root/hgdl-data/.env")
SUBA_ENV_FILE = os.environ.get("SUBA_ENV_FILE", os.path.join(SUBA_REPO, ".env.colab"))
RCLONE_CONF_PATH = os.environ.get("RCLONE_CONFIG", os.path.expanduser("~/.config/rclone/rclone.conf"))
CONFIGURABLE_ENV_KEYS = ("GEMINI_API_KEYS", "CF_ACCOUNT_ID", "CF_API_TOKEN", "HGDL_AUTH_TOKEN", "RCLONE_DRIVE_SUBPATH")
AUTH_FLOW_TTL_SEC = 600
LOG_DIR = "/root/suba-logs"
COLAB_LOG_FILE = "/root/.config/colab-cli/colab.log"
COLAB_LOG_MAX_BYTES = 5 * 1024 * 1024
AUTO_REFRESH_MAX_SEC = 120 * 60
STUCK_ALERT_SEC = 15 * 60
LIST_CACHE_TTL = 300
LOCK_FILE = "/tmp/suba-bot.lock"
ALLOWED_STAGES = {"calibrate", "ocr", "translate", "render", "merge_srt", "merge_vid"}
ORDERED_STAGES = ("calibrate", "ocr", "translate", "render", "merge_srt", "merge_vid")
ALLOWED_HARDSUB_SOURCES = {"ocr", "hybrid", "asr"}
MAX_MSG_LEN = 3850

WIB = datetime.timezone(datetime.timedelta(hours=7))
START_TIME = time.time()

SERIES_STAGE_RE = re.compile(r"^\[cli\] \[(\d+/\d+)\] (.+?) \| stage=(\S+)")
PROGRESS_RE = re.compile(r"^\[cli\] \[([^\]]+)\] (\d+/\d+) \((\d+%)\)(?: \| (.*))?")
MERGE_NORM_RE = re.compile(r"^\[merge-norm\] (\d+/\d+) \((\d+%)\)(?: \| (.*))?")
DRIVE_RE = re.compile(r"^\s*\[drive\] (pull|push|upload) (.+)")
UPLOAD_100_RE = re.compile(r"^\s*\[drive\] upload (.+?):\s*100%\s*\(([^)]+)\)")
PUSH_DONE_RE = re.compile(r"^\s*\[drive\] push (.+?)\s*->\s*in=(\S+),\s*out=(\S+)")
DRIVE_URL_RE = re.compile(r"^\s*\[drive\] url (.+?)\s*\|\s*(.+?)\s*->\s*(https://\S+)")
RENAME_RE = re.compile(r"^\[rename\] Folder series otomatis diubah:\s*'(.+?)'\s*->\s*'(.+?)'")
INCOMPLETE_RE = re.compile(r"^\[batch\] (.+?): masih belum lengkap setelah retry")
ERROR_RE = re.compile(r"(ERROR|Traceback|RuntimeError|gagal:|FAILED)", re.IGNORECASE)
WARN_RE = re.compile(r"(PERINGATAN|masih belum lengkap|gagal|WARNING)", re.IGNORECASE)
TABLE_ROW_RE = re.compile(r"^\s*(\d+)\s*\|\s*([A-Z-]+)\s*\|\s*(.+?)\s*\|")
LOG_TS_RE = re.compile(r"^run-(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})\.log$")
COLAB_LINE_RE = re.compile(r"^\[([^\]]+)\]\s+\S+\s*\|\s*Hardware:\s*([^|\n]+?)\s*\|\s*Shape:\s*([^|\n]+?)(?:\s*\|\s*Variant:\s*(\S+)|\s*$)")
USAGE_BAL_RE = re.compile(r"Current balance:\s*([0-9.]+)", re.IGNORECASE)
USAGE_RATE_RE = re.compile(r"Usage rate:\s*([^\s]+)", re.IGNORECASE)
USAGE_ASSIGN_RE = re.compile(r"Active assignments:\s*(\d+)", re.IGNORECASE)
ETA_RE = re.compile(r"(ETA\s+\d{2}:\d{2}(?::\d{2})?)")
ETA_SEC_RE = re.compile(r"\bETA\s+(\d+)s\b", re.IGNORECASE)
ELAPSED_SEC_RE = re.compile(r"\belapsed\s+(\d+)s\b", re.IGNORECASE)
SPEED_RE = re.compile(r"(\d+(?:\.\d+)?\s*(?:s/ep|ep/s))")
TAG_RE = re.compile(r"<[^>]+>")

_RE_BEARER = re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{10,}")
_RE_AIZA = re.compile(r"AIza[A-Za-z0-9_-]{20,}")
_RE_HF = re.compile(r"hf_[A-Za-z0-9]{15,}")
_RE_TG_URL = re.compile(r"(bot\d+:)[A-Za-z0-9_-]{20,}")


def esc(s):
    return html.escape(str(s if s is not None else ""), quote=False)


def make_bar(pct, width=10):
    try:
        p = max(0.0, min(100.0, float(pct)))
    except Exception:
        p = 0.0
    filled = int(round(p / 100.0 * width))
    return ("█" * filled) + ("░" * (width - filled))


def load_env(path=ENV_FILE):
    data = {}
    if not os.path.isfile(path):
        return data
    with open(path, encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if len(v) >= 2 and ((v[0] == v[-1] == '"') or (v[0] == v[-1] == "'")):
                v = v[1:-1]
            if k:
                data[k] = v
    return data


def mask_secrets(text, bot_token=""):
    s = str(text or "")
    if bot_token:
        s = s.replace(bot_token, "<BOT_TOKEN_REDACTED>")
    s = _RE_BEARER.sub(r"\1<REDACTED>", s)
    s = _RE_AIZA.sub("<GEMINI_KEY_REDACTED>", s)
    s = _RE_HF.sub("<HF_TOKEN_REDACTED>", s)
    s = _RE_TG_URL.sub(r"\1<REDACTED>", s)
    return s


def fmt_wib(ts=None, fmt="%Y-%m-%d %H:%M:%S WIB"):
    dt = datetime.datetime.fromtimestamp(time.time() if ts is None else ts, tz=WIB)
    return dt.strftime(fmt)


def fmt_duration(sec):
    sec = max(0, int(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}j {m}m {s}d"
    if m:
        return f"{m}m {s}d"
    return f"{s}d"


def _get_proc_start_ts(pid):
    try:
        clk = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
        btime = None
        with open("/proc/stat", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("btime "):
                    btime = int(line.split()[1])
                    break
        if btime is None:
            return None
        with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as f:
            raw = f.read()
        after = raw[raw.rfind(")") + 2:].split()
        starttime_ticks = int(after[19])
        return btime + (starttime_ticks / float(clk))
    except Exception:
        return None


def _parse_log_start_ts(log_name):
    m = LOG_TS_RE.match(log_name or "")
    if not m:
        return None
    try:
        y, mo, d, hh, mm, ss = (int(x) for x in m.groups())
        dt = datetime.datetime(y, mo, d, hh, mm, ss, tzinfo=WIB)
        return dt.timestamp()
    except Exception:
        return None


def find_active_batch_pids():
    self_pid = os.getpid()
    found = []
    try:
        entries = os.listdir("/proc")
    except OSError:
        return found
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        if pid == self_pid:
            continue
        cmdline_path = f"/proc/{pid}/cmdline"
        try:
            with open(cmdline_path, "rb") as f:
                raw = f.read()
        except OSError:
            continue
        if not raw:
            continue
        parts = [p.decode("utf-8", errors="replace") for p in raw.split(b"\x00") if p]
        cmd_str = " ".join(parts)
        if "colab_batch.py" not in cmd_str:
            continue
        if "run" not in parts:
            continue
        if "--dry-run" in parts:
            continue
        start_ts = _get_proc_start_ts(pid)
        found.append((pid, start_ts, cmd_str))
    found.sort(key=lambda x: x[0])
    return found


def get_latest_run_log(log_dir=LOG_DIR):
    if not os.path.isdir(log_dir):
        return None
    cands = []
    for name in os.listdir(log_dir):
        if name.startswith("run-") and name.endswith(".log"):
            p = os.path.join(log_dir, name)
            if os.path.isfile(p):
                try:
                    cands.append((os.path.getmtime(p), p))
                except OSError:
                    pass
    if not cands:
        return None
    cands.sort(key=lambda x: x[0], reverse=True)
    return cands[0][1]


def list_run_logs(log_dir=None, limit=10):
    target_dir = LOG_DIR if log_dir is None else log_dir
    if not target_dir or not os.path.isdir(target_dir):
        return []
    items = []
    for name in os.listdir(target_dir):
        p = os.path.join(target_dir, name)
        if not os.path.isfile(p):
            continue
        try:
            st = os.stat(p)
        except OSError:
            continue
        items.append((st.st_mtime, name, st.st_size, p))
    items.sort(reverse=True)
    return items[:limit] if limit else items


def parse_log_file(path, tail_n=25):
    if not path or not os.path.isfile(path):
        return None
    try:
        st = os.stat(path)
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        return None

    name = os.path.basename(path)
    info = {
        "path": path,
        "name": name,
        "mtime": st.st_mtime,
        "mtime_str": fmt_wib(st.st_mtime, "%H:%M:%S WIB"),
        "idle_sec": max(0.0, time.time() - st.st_mtime),
        "start_ts": _parse_log_start_ts(name),
        "size_kb": round(st.st_size / 1024.0, 1),
        "series_idx": None,
        "series_name": None,
        "stage": None,
        "progress_label": None,
        "progress_frac": None,
        "progress_pct": None,
        "progress_detail": None,
        "last_drive": None,
        "batch_done": False,
        "session_stopped": False,
        "has_incomplete": False,
        "series_outcomes": [],
        "recent_errors": [],
        "tail_lines": lines[-tail_n:],
    }

    outcomes = {}

    def _ensure_outcome(s_name):
        nm = (s_name or "").strip()
        if not nm:
            return None
        if nm not in outcomes:
            outcomes[nm] = {"name": nm, "status": "ON-PROGRESS", "size": "", "note": "", "url": "", "url_name": ""}
        return outcomes[nm]

    for line in lines:
        s = line.strip()
        m_rn = RENAME_RE.match(s)
        if m_rn:
            old_nm, new_nm = m_rn.group(1).strip(), m_rn.group(2).strip()
            if old_nm in outcomes:
                old_rec = outcomes.pop(old_nm)
                if new_nm in outcomes:
                    dst_rec = outcomes[new_nm]
                    for fk in ("size", "url", "url_name", "note"):
                        if not dst_rec.get(fk) and old_rec.get(fk):
                            dst_rec[fk] = old_rec[fk]
                    if dst_rec.get("status") == "ON-PROGRESS" and old_rec.get("status") in ("DONE", "INCOMPLETE"):
                        dst_rec["status"] = old_rec["status"]
                else:
                    old_rec["name"] = new_nm
                    outcomes[new_nm] = old_rec
            else:
                _ensure_outcome(new_nm)
            if info["series_name"] == old_nm:
                info["series_name"] = new_nm
            continue
        m_st = SERIES_STAGE_RE.match(s)
        if m_st:
            info["series_idx"] = m_st.group(1)
            info["series_name"] = m_st.group(2)
            info["stage"] = m_st.group(3)
            info["progress_label"] = None
            info["progress_frac"] = None
            info["progress_pct"] = None
            info["progress_detail"] = None
            _ensure_outcome(m_st.group(2))
            continue
        m_mn = MERGE_NORM_RE.match(s)
        if m_mn:
            info["progress_label"] = "merge-norm"
            info["progress_frac"] = m_mn.group(1)
            info["progress_pct"] = m_mn.group(2)
            info["progress_detail"] = (m_mn.group(3) or "").strip()
            continue
        m_pr = PROGRESS_RE.match(s)
        if m_pr:
            info["progress_label"] = m_pr.group(1)
            info["progress_frac"] = m_pr.group(2)
            info["progress_pct"] = m_pr.group(3)
            info["progress_detail"] = (m_pr.group(4) or "").strip()
            continue
        m_up = UPLOAD_100_RE.match(line)
        if m_up:
            info["last_drive"] = f"upload {m_up.group(1)}: 100% ({m_up.group(2)})"
            if info["series_name"]:
                rec = _ensure_outcome(info["series_name"])
                if rec is not None:
                    rec["size"] = m_up.group(2).strip()
            continue
        m_pd = PUSH_DONE_RE.match(line)
        if m_pd:
            info["last_drive"] = f"push {m_pd.group(1)} -> in={m_pd.group(2)}, out={m_pd.group(3)}"
            rec = _ensure_outcome(m_pd.group(1))
            if rec is not None and m_pd.group(2) == "DONE" and m_pd.group(3) == "DONE":
                rec["status"] = "DONE"
            continue
        m_url = DRIVE_URL_RE.match(line)
        if m_url:
            rec = _ensure_outcome(m_url.group(1))
            new_nm = m_url.group(2).strip()
            new_url = m_url.group(3).strip()
            if rec is not None:
                cur_is_mkv = (rec.get("url_name") or "").lower().endswith(".mkv")
                new_is_mkv = new_nm.lower().endswith(".mkv")
                if not rec.get("url") or not (cur_is_mkv and not new_is_mkv):
                    rec["url"] = new_url
                    rec["url_name"] = new_nm
            continue
        m_dr = DRIVE_RE.match(line)
        if m_dr:
            info["last_drive"] = f"{m_dr.group(1)} {m_dr.group(2)}"
            continue
        m_inc = INCOMPLETE_RE.match(s)
        if m_inc:
            info["has_incomplete"] = True
            rec = _ensure_outcome(m_inc.group(1))
            if rec is not None:
                rec["status"] = "INCOMPLETE"
                rec["note"] = "lewati merge_vid"
            continue
        if "[cli] Batch selesai." in s:
            info["batch_done"] = True
        if "[colab] Session terminated." in s:
            info["session_stopped"] = True
        if ERROR_RE.search(s):
            info["recent_errors"].append(s)

    info["recent_errors"] = info["recent_errors"][-5:]
    info["series_outcomes"] = list(outcomes.values())
    return info


def parse_latest_log(log_dir=LOG_DIR, tail_n=25):
    path = get_latest_run_log(log_dir)
    if not path:
        return None
    return parse_log_file(path, tail_n=tail_n)


def _compact_progress_detail(detail):
    if not detail:
        return ""
    bits = []
    m_sp = SPEED_RE.search(detail)
    if m_sp:
        bits.append(m_sp.group(1))
    m_eta = ETA_RE.search(detail)
    if m_eta:
        bits.append(m_eta.group(1))
    else:
        m_es = ETA_SEC_RE.search(detail)
        if m_es:
            bits.append(f"ETA {fmt_duration(int(m_es.group(1)))}")
    if not bits:
        m_el = ELAPSED_SEC_RE.search(detail)
        if m_el:
            bits.append(f"elapsed {fmt_duration(int(m_el.group(1)))}")
    return " • ".join(bits)


def _compact_drive(drive_str):
    if not drive_str:
        return ""
    s = drive_str.replace(" -> ", " → ")
    if len(s) > 78:
        s = s[:75] + "..."
    return s


def parse_free_quota_from_colab_log(path=COLAB_LOG_FILE):
    if not os.path.isfile(path):
        return None
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            if size > 65536:
                f.seek(size - 65536)
            raw = f.read().decode("utf-8", errors="replace")
    except OSError:
        return None

    for line in reversed(raw.splitlines()):
        if '"freeCcuQuotaInfo"' not in line:
            continue
        start = line.find("{")
        if start < 0:
            continue
        try:
            data = json.loads(line[start:])
        except Exception:
            continue
        fq = data.get("freeCcuQuotaInfo")
        if not isinstance(fq, dict):
            continue
        rem_raw = fq.get("remainingTokens")
        if rem_raw is None:
            continue
        try:
            rem_tokens = int(rem_raw)
        except Exception:
            continue
        rate_raw = float(data.get("consumptionRateHourly") or 0.0)
        est_t4 = rate_raw <= 0.0
        rate = 1.32 if est_t4 else rate_raw
        rem_cu = rem_tokens / 1000.0
        rem_sec = int((rem_cu / rate) * 3600) if rate > 0 and rem_tokens > 0 else 0
        refill_raw = fq.get("nextRefillTimestampSec")
        refill_str = ""
        if refill_raw:
            try:
                refill_str = fmt_wib(int(refill_raw), "%d %b %H:%M WIB")
            except Exception:
                refill_str = ""
        return {
            "remaining_tokens": rem_tokens,
            "rem_cu": rem_cu,
            "rem_sec": rem_sec,
            "rate": rate,
            "est_t4": est_t4,
            "refill_str": refill_str,
        }
    return None


def _format_free_quota_html(fq):
    if not fq:
        return ""
    if fq["remaining_tokens"] <= 0:
        time_part = "<code>Habis</code>"
    else:
        total_min = max(0, fq["rem_sec"] // 60)
        h, m = divmod(total_min, 60)
        if h:
            time_part = f"<code>~{h}j {m}m</code>"
        else:
            time_part = f"<code>~{m}m</code>"
    extra = f" ({fq['rem_cu']:.2f} CU)"
    refill = f" • Refill {esc(fq['refill_str'])}" if fq["refill_str"] else ""
    est = " <i>(est. T4)</i>" if fq["est_t4"] else ""
    return f"<b>Free GPU:</b> {time_part}{extra}{refill}{est}"


def _is_colab_auth_prompt(raw):
    low = str(raw or "").lower()
    return ("to authorize colab-cli" in low) or ("enter the authorization code" in low)


def _compact_colab_usage(rc, raw):
    if _is_colab_auth_prompt(raw):
        return "<b>Quota:</b> Perlu login ulang (/auth colab)"
    if rc == 124:
        return "<b>Quota:</b> sedang mengecek..."
    if rc != 0:
        return "<b>Quota:</b> belum tersedia"
    txt = raw or ""
    m_b = USAGE_BAL_RE.search(txt)
    m_r = USAGE_RATE_RE.search(txt)
    m_a = USAGE_ASSIGN_RE.search(txt)
    bits = []
    if m_b:
        bits.append(f"<code>{esc(m_b.group(1))} CU</code>")
    if m_r:
        bits.append(esc(m_r.group(1)))
    if m_a:
        bits.append(f"{esc(m_a.group(1))} aktif")
    if bits:
        return "<b>Quota:</b> " + " • ".join(bits)
    first = next((l.strip() for l in txt.splitlines() if l.strip()), "")
    return f"<b>Quota:</b> <code>{esc(first[:80])}</code>" if first else "<b>Quota:</b> -"


def _compact_colab_sessions(rc, raw):
    if _is_colab_auth_prompt(raw):
        return "Perlu login ulang (/auth colab)"
    if rc == 124:
        return "sedang mengecek..."
    if rc != 0:
        return "belum tersedia"
    lines = [l.strip() for l in (raw or "").splitlines() if l.strip()]
    if not lines or any("no active sessions" in l.lower() for l in lines):
        return "Idle"
    out = []
    for l in lines:
        m = COLAB_LINE_RE.match(l)
        if m:
            hw = m.group(2).strip().upper()
            out.append(f"{esc(hw)} Aktif")
        else:
            out.append(esc(l[:40]))
    return ", ".join(out)


def _short_series_name(name, max_len=20):
    s = str(name or "").strip()
    m = re.match(r"^\d{10,}_(.+)$", s)
    if m:
        s = m.group(1).strip()
    return s[:max_len]


def _should_alert_stuck(info, pids, stuck_alert_sec):
    if not pids or not info:
        return False
    if info.get("batch_done") or info.get("session_stopped"):
        return False
    pid_starts = [p[1] for p in pids if p[1]]
    if pid_starts:
        earliest = min(pid_starts)
        if info.get("mtime", 0) < (earliest - 30):
            return False
    elapsed = _compute_batch_elapsed(pids, info)
    if elapsed is None or elapsed < stuck_alert_sec:
        return False
    return info.get("idle_sec", 0.0) >= stuck_alert_sec


def _parse_series_rows(raw_table):
    rows = []
    for line in (raw_table or "").splitlines():
        m = TABLE_ROW_RE.match(line)
        if m:
            rows.append((m.group(1), m.group(2), m.group(3).strip()))
    return rows


def _format_series_html(raw_table):
    rows = _parse_series_rows(raw_table)
    if not rows:
        return f"<b>DAFTAR SERIES</b>\n\n<pre>{esc(raw_table[:3500])}</pre>"
    active = [r for r in rows if r[1] != "DONE"]
    done = [r for r in rows if r[1] == "DONE"]
    lines = [f"<b>DAFTAR SERIES</b> • {len(rows)} total", "<i>Sumber: gdrive:duanju</i>", ""]
    if active:
        lines.append(f"<b>Aktif ({len(active)})</b>")
        for idx, status, name in active:
            lines.append(f"{idx}. <code>{esc(status)}</code> {esc(name)}")
        lines.append("")
    if done:
        lines.append(f"<b>Selesai ({len(done)})</b>")
        for idx, status, name in done:
            lines.append(f"{idx}. {esc(name)}")
        lines.append("")
    lines.append("<i>Tap tombol di bawah untuk mulai.</i>")
    return "\n".join(lines).strip()


def default_run_draft(stage_preset="full", view="main", series_nums=None, include_done=False, target_mode="active"):
    return {
        "series_nums": list(series_nums or []),
        "include_done": bool(include_done),
        "target_mode": target_mode,
        "stage_preset": stage_preset,
        "custom_stages": list(ORDERED_STAGES),
        "output_fmt": "srt",
        "no_asr": False,
        "res_720p": False,
        "per_ep_mkv": False,
        "keep_gpu": False,
        "view": view,
    }


def _draft_stage_list(draft):
    preset = draft.get("stage_preset", "full")
    if preset == "merge_vid":
        return ["merge_vid"]
    if preset == "ocr_tr":
        return ["calibrate", "ocr", "translate", "merge_srt"]
    if preset == "render_merge":
        return ["render", "merge_srt", "merge_vid"]
    if preset == "custom":
        cur = [s for s in ORDERED_STAGES if s in set(draft.get("custom_stages") or ())]
        return cur or list(ORDERED_STAGES)
    return list(ORDERED_STAGES)


def build_cmd_from_draft(draft, smap):
    cmd = [SUBA_BIN, "run"]
    s_nums = [str(n) for n in (draft.get("series_nums") or ())]
    tmode = draft.get("target_mode", "active")
    if s_nums:
        names = [smap[n] for n in s_nums if n in smap]
        if names:
            cmd.extend(["--series", *names])
        elif tmode == "waiting":
            cmd.extend(["--series", "ALL_WAITING"])
        else:
            cmd.extend(["--series", "ALL" if draft.get("include_done") else "ALL_ACTIVE"])
    elif tmode == "waiting":
        cmd.extend(["--series", "ALL_WAITING"])
    else:
        cmd.extend(["--series", "ALL" if draft.get("include_done") else "ALL_ACTIVE"])
    stages = _draft_stage_list(draft)
    if set(stages) != set(ORDERED_STAGES):
        cmd.extend(["--stages", ",".join(stages)])
    fmt = draft.get("output_fmt", "srt")
    if fmt == "ass":
        cmd.extend(["--softsub-codec", "ass"])
    elif fmt == "hardsub_ocr":
        cmd.extend(["--hardsub", "--hardsub-source", "ocr"])
    elif fmt == "hardsub_hybrid":
        cmd.extend(["--hardsub", "--hardsub-source", "hybrid"])
    elif fmt == "hardsub_asr":
        cmd.extend(["--hardsub", "--hardsub-source", "asr"])
    if draft.get("no_asr"):
        cmd.append("--no-asr")
    if draft.get("res_720p"):
        cmd.append("--720p")
    if draft.get("per_ep_mkv"):
        cmd.append("--per-episode-mkv")
    if draft.get("keep_gpu"):
        cmd.append("--keep")
    return cmd


_FMT_LABELS = {
    "srt": "Softsub MKV (SRT)",
    "ass": "Softsub MKV (ASS)",
    "hardsub_ocr": "Hardsub MP4 (OCR)",
    "hardsub_hybrid": "Hardsub MP4 (OCR+ASR)",
    "hardsub_asr": "Hardsub MP4 (ASR)",
}

_PRESET_LABELS = {
    "full": "Full Pipeline",
    "merge_vid": "Merge MKV Saja",
    "ocr_tr": "OCR + Translate + SRT",
    "render_merge": "Render + Merge",
    "custom": "Custom Stage",
}


def build_run_wizard_html(draft, rows, smap):
    s_nums = [str(n) for n in (draft.get("series_nums") or ())]
    tmode = draft.get("target_mode", "active")
    if s_nums:
        picked = [f"#{n} {_short_series_name(smap.get(n, '?'), 22)}" for n in s_nums]
        target_txt = ", ".join(picked)
        if draft.get("include_done"):
            target_txt += " (+DONE)"
    elif tmode == "waiting":
        w_cnt = sum(1 for r in (rows or ()) if r[1] == "WAITING")
        target_txt = f"Semua Waiting ({w_cnt})" if rows else "Semua Waiting"
    else:
        target_txt = "Semua Aktif"
        if draft.get("include_done"):
            target_txt += " (+DONE)"

    preset = draft.get("stage_preset", "full")
    stage_txt = _PRESET_LABELS.get(preset, preset)
    if preset == "custom":
        stage_txt = ",".join(_draft_stage_list(draft))

    fmt_txt = _FMT_LABELS.get(draft.get("output_fmt", "srt"), "Softsub MKV (SRT)")
    res_txt = "720p" if draft.get("res_720p") else "1080p"
    extras = []
    if draft.get("no_asr"):
        extras.append("ASR:OFF")
    if draft.get("per_ep_mkv"):
        extras.append("Per-Ep MKV")
    if draft.get("keep_gpu"):
        extras.append("Keep GPU")
    fmt_line = f"{fmt_txt} • {res_txt}" + (f" • {' • '.join(extras)}" if extras else "")

    view = draft.get("view", "main")
    sub = {
        "series": "<i>Pilih target series:</i>\n\n",
        "opts": "<i>Atur mode & format:</i>\n\n",
    }.get(view, "")
    return (
        f"<b>MULAI BATCH</b>\n\n"
        f"{sub}"
        f"<b>Target :</b> {esc(target_txt)}\n"
        f"<b>Mode   :</b> {esc(stage_txt)}\n"
        f"<b>Format :</b> {esc(fmt_line)}"
    )


def kb_run_wizard(draft, rows):
    view = draft.get("view", "main")
    sel = {str(x) for x in (draft.get("series_nums") or ())}
    tmode = draft.get("target_mode", "active")
    is_all_active = (not sel) and tmode != "waiting"
    is_all_waiting = (not sel) and tmode == "waiting"
    if view == "series":
        kb = []
        row_btns = []
        for idx, status, name in (rows or [])[:12]:
            mark = "[x]" if str(idx) in sel else "[ ]"
            short = _short_series_name(name, 16)
            row_btns.append({"text": f"{mark} #{idx} {short}", "callback_data": f"cb:rw:tog:{idx}"})
            if len(row_btns) == 2:
                kb.append(row_btns)
                row_btns = []
        if row_btns:
            kb.append(row_btns)
        done_lbl = "+DONE: ON" if draft.get("include_done") else "+DONE: OFF"
        kb.append([
            {"text": "• Semua Aktif" if is_all_active else "Semua Aktif", "callback_data": "cb:rw:all"},
            {"text": "• Semua Waiting" if is_all_waiting else "Semua Waiting", "callback_data": "cb:rw:waiting"},
        ])
        kb.append([
            {"text": done_lbl, "callback_data": "cb:rw:opt:done"},
            {"text": "Kembali", "callback_data": "cb:rw:view:main"},
            {"text": "Mulai Batch", "callback_data": "cb:rw:start"},
        ])
        return {"inline_keyboard": kb}

    if view in ("opts", "stages", "format"):
        preset = draft.get("stage_preset", "full")
        fmt = draft.get("output_fmt", "srt")

        def _pm(k, lbl):
            return f"• {lbl}" if preset == k else lbl

        def _fm(k, lbl):
            return f"• {lbl}" if fmt == k else lbl

        return {"inline_keyboard": [
            [
                {"text": _pm("full", "Full"), "callback_data": "cb:rw:stg:full"},
                {"text": _pm("merge_vid", "Merge MKV"), "callback_data": "cb:rw:stg:merge_vid"},
                {"text": _pm("ocr_tr", "OCR+TR"), "callback_data": "cb:rw:stg:ocr_tr"},
            ],
            [
                {"text": _fm("srt", "SRT"), "callback_data": "cb:rw:fmt:srt"},
                {"text": _fm("ass", "ASS"), "callback_data": "cb:rw:fmt:ass"},
                {"text": _fm("hardsub_ocr", "Hardsub"), "callback_data": "cb:rw:fmt:hardsub_ocr"},
            ],
            [
                {"text": f"ASR: {'OFF' if draft.get('no_asr') else 'ON'}", "callback_data": "cb:rw:opt:asr"},
                {"text": f"{'720p' if draft.get('res_720p') else '1080p'}", "callback_data": "cb:rw:opt:720p"},
                {"text": f"+DONE: {'ON' if draft.get('include_done') else 'OFF'}", "callback_data": "cb:rw:opt:done"},
            ],
            [
                {"text": "Kembali", "callback_data": "cb:rw:view:main"},
                {"text": "Mulai Batch", "callback_data": "cb:rw:start"},
            ],
        ]}

    return {"inline_keyboard": [
        [
            {"text": "• Semua Aktif" if is_all_active else "Semua Aktif", "callback_data": "cb:rw:all"},
            {"text": "• Semua Waiting" if is_all_waiting else "Semua Waiting", "callback_data": "cb:rw:waiting"},
        ],
        [
            {"text": "Pilih Series", "callback_data": "cb:rw:view:series"},
            {"text": "Mode & Format", "callback_data": "cb:rw:view:opts"},
        ],
        [
            {"text": "Mulai Batch", "callback_data": "cb:rw:start"},
            {"text": "Batal", "callback_data": "cb:rw:cancel"},
        ],
    ]}


def build_run_help_html():
    return (
        "<b>PANDUAN OPSI /run</b>\n\n"
        "<b>Perintah Cepat</b>\n"
        "/run — Buka Wizard interaktif (inline button)\n"
        "/merge [nomor] — Shortcut merge MKV saja (mis. <code>/merge 4</code>)\n"
        "/runall — Wizard semua series aktif (ALL_ACTIVE)\n"
        "/runwaiting — Wizard semua series di folder WAITING (ALL_WAITING)\n"
        "/run &lt;opsi...&gt; — Jalankan langsung tanpa wizard\n\n"
        "<b>Daftar Opsi Langsung</b>\n"
        "<code>series=1,2</code> — Pilih nomor series dari /list\n"
        "<code>all</code> — Semua series aktif (ALL_ACTIVE)\n"
        "<code>waiting</code> — Semua series di folder WAITING (ALL_WAITING)\n"
        "<code>done</code> — Izinkan proses ulang series DONE\n"
        "<code>stages=merge_vid</code> — Subset stage: calibrate, ocr, translate, render, merge_srt, merge_vid\n"
        "<code>hardsub</code> — Render MP4 hardsub (default: softsub MKV)\n"
        "<code>source=ocr|hybrid|asr</code> — Sumber teks hardsub\n"
        "<code>srt</code> / <code>ass</code> — Codec track softsub MKV\n"
        "<code>perep</code> — Simpan MKV softsub per episode\n"
        "<code>noasr</code> — Matikan verifikasi FunASR\n"
        "<code>720p</code> — Output resolusi 720p\n"
        "<code>max=N</code> — Batasi N episode\n"
        "<code>keep</code> — Pertahankan GPU Colab setelah selesai\n\n"
        "<b>Contoh</b>\n"
        "<code>/run series=4 stages=merge_vid</code>\n"
        "<code>/run series=1,2 stages=merge_vid done</code>\n"
        "<code>/run all hardsub source=hybrid 720p</code>\n"
        "<code>/run waiting</code>\n"
        "<code>/run series=3 max=5 noasr</code>"
    )


def _format_cpu_quota(raw):
    parts = (raw or "").split()
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit() and int(parts[1]) > 0:
        cores = int(parts[0]) / float(parts[1])
        return f"{cores:.2f} vCPU"
    return raw or "-"


def _format_tmux_names(raw):
    names = []
    for line in (raw or "").splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        name = line.split(":", 1)[0].strip()
        if name:
            names.append(f"<code>{esc(name)}</code>")
    return ", ".join(names) if names else "<i>(tidak ada)</i>"


def run_cmd(args, timeout=30):
    env = dict(os.environ)
    env["TZ"] = "Asia/Jakarta"
    env["PYTHON_KEYRING_BACKEND"] = "keyrings.alt.file.PlaintextKeyring"
    env["PYTHONUNBUFFERED"] = "1"
    try:
        res = subprocess.run(
            list(args),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
        )
        out = ((res.stdout or "") + ("\n" + res.stderr if res.stderr else "")).strip()
        return res.returncode, out
    except subprocess.TimeoutExpired:
        return 124, f"timeout ({timeout}s)"
    except Exception as exc:
        return 1, f"{type(exc).__name__}: {exc}"


def build_health_html():
    lines = [
        "<b>SERVER STATUS</b>",
        f"<i>{esc(fmt_wib(fmt='%d %b %Y, %H:%M WIB'))}</i>",
        "",
    ]
    try:
        mem_cur = int(open("/sys/fs/cgroup/memory.current").read().strip())
        mem_max_raw = open("/sys/fs/cgroup/memory.max").read().strip()
        cur_mb = mem_cur / 1048576.0
        if mem_max_raw.isdigit():
            max_mb = int(mem_max_raw) / 1048576.0
            pct = (cur_mb / max_mb * 100.0) if max_mb else 0.0
            lines.append(f"<b>RAM  :</b> <code>{make_bar(pct, 10)}</code> {pct:.0f}% ({cur_mb:.0f}/{max_mb:.0f} MB)")
        else:
            lines.append(f"<b>RAM  :</b> {cur_mb:.0f} MB")
    except Exception:
        lines.append("<b>RAM  :</b> tidak terbaca")

    try:
        du = shutil.disk_usage("/")
        used_tb = du.used / (1024 ** 4)
        tot_tb = du.total / (1024 ** 4)
        pct = du.used / du.total * 100.0 if du.total else 0.0
        lines.append(f"<b>Disk :</b> <code>{make_bar(pct, 10)}</code> {pct:.0f}% ({used_tb:.1f}/{tot_tb:.1f} TB)")
    except Exception:
        pass

    pids = find_active_batch_pids()
    lines.append("")
    lines.append(f"<b>Job  :</b> {'Aktif' if pids else 'Idle'}")
    lines.append(f"<b>Bot  :</b> aktif {fmt_duration(time.time() - START_TIME)}")
    return "\n".join(lines)


def check_colab_auth_status():
    rc, out = run_cmd([COLAB_BIN, "sessions"], timeout=15)
    if _is_colab_auth_prompt(out):
        return False, "Token kedaluwarsa — kirim /auth colab"
    if rc != 0:
        return False, f"Error (exit {rc})"
    return True, "OK"


def _read_rclone_token_dict(conf_path=RCLONE_CONF_PATH, remote="gdrive"):
    if not conf_path or not os.path.isfile(conf_path):
        return None, None
    cp = configparser.RawConfigParser()
    cp.read(conf_path, encoding="utf-8")
    if not cp.has_section(remote):
        return cp, None
    raw_tok = cp.get(remote, "token", fallback="").strip()
    if not raw_tok:
        return cp, None
    try:
        return cp, json.loads(raw_tok)
    except ValueError:
        return cp, None


def check_rclone_auth_status(conf_path=RCLONE_CONF_PATH, remote="gdrive"):
    cp, tok = _read_rclone_token_dict(conf_path=conf_path, remote=remote)
    if cp is None:
        return False, "rclone.conf tidak ditemukan"
    if not cp.has_section(remote) or not isinstance(tok, dict):
        return False, f"remote [{remote}] / token tidak valid"
    cid = cp.get(remote, "client_id", fallback="").strip() or tok.get("client_id", "")
    csec = cp.get(remote, "client_secret", fallback="").strip() or tok.get("client_secret", "")
    rtok = str(tok.get("refresh_token") or "").strip()
    if not rtok:
        return False, "refresh_token kosong"
    if not cid or not csec:
        return True, "token tersedia (client_id default rclone)"
    try:
        r = requests.post(
            "https://oauth2.googleapis.com/token",
            data={
                "client_id": cid,
                "client_secret": csec,
                "refresh_token": rtok,
                "grant_type": "refresh_token",
            },
            timeout=8,
        )
        if r.status_code == 200 and (r.json() or {}).get("access_token"):
            return True, "OAuth OK"
        return False, f"HTTP {r.status_code}"
    except Exception as exc:
        return False, f"{type(exc).__name__}"


def count_env_secrets():
    merged = {}
    for p in (SUBA_ENV_FILE, VAULT_ENV_FILE):
        merged.update(load_env(p))
    raw_keys = merged.get("GEMINI_API_KEYS") or merged.get("GEMINI_API_KEY") or ""
    keys = [k.strip() for k in re.split(r"[,;\r\n\s]+", str(raw_keys)) if k.strip()]
    for i in range(1, 11):
        v = (merged.get(f"GEMINI_API_KEY_{i}") or "").strip()
        if v and v not in keys:
            keys.append(v)
    cf_ready = bool((merged.get("CF_ACCOUNT_ID") or "").strip() and (merged.get("CF_API_TOKEN") or "").strip())
    vault_auth_on = bool((merged.get("HGDL_AUTH_TOKEN") or "").strip())
    return {
        "gemini_count": len(keys),
        "cf_ready": cf_ready,
        "vault_auth_on": vault_auth_on,
        "drive_subpath": (merged.get("RCLONE_DRIVE_SUBPATH") or "duanju").strip(),
    }


def start_colab_oauth_flow():
    os.environ["PYTHON_KEYRING_BACKEND"] = "keyrings.alt.file.PlaintextKeyring"
    from importlib import resources
    from colab_cli import auth as colab_auth
    from google_auth_oauthlib.flow import InstalledAppFlow

    cfg_path = os.path.expanduser("~/.colab-cli-oauth-config.json")
    client_config = None
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            client_config = json.load(f)
    else:
        res = resources.files("colab_cli").joinpath("oauth_config.json")
        if res.is_file():
            client_config = json.loads(res.read_text(encoding="utf-8"))
    if not client_config:
        raise RuntimeError("OAuth client config colab-cli tidak ditemukan")

    flow = InstalledAppFlow.from_client_config(client_config, colab_auth.PUBLIC_SCOPES)
    flow.redirect_uri = colab_auth.REMOTE_REDIRECT_URI
    auth_url, _ = flow.authorization_url(prompt="consent", token_usage="remote")
    return flow, auth_url


def complete_colab_oauth_flow(flow, code):
    os.environ["PYTHON_KEYRING_BACKEND"] = "keyrings.alt.file.PlaintextKeyring"
    from colab_cli import auth as colab_auth

    cleaned = str(code or "").strip()
    if not cleaned:
        raise ValueError("Authorization code kosong")
    flow.oauth2session.scope = None
    token = flow.fetch_token(code=cleaned)
    flow.oauth2session.scope = token.get("scope")
    colab_auth._save_token_to_keyring(flow.credentials.to_json())
    try:
        colab_auth._remove_legacy_token()
    except Exception:
        pass
    return check_colab_auth_status()


def update_env_key_in_file(path, key, value):
    key = str(key or "").strip().upper()
    if key not in CONFIGURABLE_ENV_KEYS:
        raise ValueError(f"Key tidak diizinkan: {key}")
    val = str(value or "").replace("\r", "").replace("\n", "").strip()
    disable_auth = key == "HGDL_AUTH_TOKEN" and val.upper() in ("", "OFF", "NONE")

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    lines = []
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()

    new_lines = []
    replaced = False
    pat = re.compile(rf"^\s*#?\s*(?:export\s+)?{re.escape(key)}\s*=")
    for ln in lines:
        if pat.match(ln):
            if not replaced:
                new_lines.append(f"# {key}=" if disable_auth else f"{key}={val}")
                replaced = True
            continue
        new_lines.append(ln)
    if not replaced:
        new_lines.append(f"# {key}=" if disable_auth else f"{key}={val}")

    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(new_lines) + "\n")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return not disable_auth


def update_rclone_token_json(raw_json, conf_path=RCLONE_CONF_PATH, remote="gdrive"):
    parsed = json.loads(str(raw_json or "").strip())
    if not isinstance(parsed, dict) or not (parsed.get("refresh_token") or parsed.get("access_token")):
        raise ValueError("JSON token harus berisi refresh_token atau access_token")
    cp = configparser.RawConfigParser()
    if os.path.isfile(conf_path):
        cp.read(conf_path, encoding="utf-8")
    if not cp.has_section(remote):
        cp.add_section(remote)
        cp.set(remote, "type", "drive")
    cp.set(remote, "token", json.dumps(parsed, separators=(",", ":")))
    os.makedirs(os.path.dirname(os.path.abspath(conf_path)), exist_ok=True)
    tmp = f"{conf_path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        cp.write(f)
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, conf_path)
    try:
        os.chmod(conf_path, 0o600)
    except OSError:
        pass
    return check_rclone_auth_status(conf_path=conf_path, remote=remote)


def build_auth_status_html():
    c_ok, c_msg = check_colab_auth_status()
    r_ok, r_msg = check_rclone_auth_status()
    sec = count_env_secrets()
    return "\n".join([
        "<b>STATUS AUTH &amp; CREDENTIALS</b>",
        "",
        f"<b>Colab CLI :</b> {'OK' if c_ok else 'PERLU LOGIN'} — {esc(c_msg)}",
        f"<b>Drive     :</b> {'OK' if r_ok else 'ERROR'} — {esc(r_msg)}",
        f"<b>Gemini    :</b> {sec['gemini_count']} key terdaftar",
        f"<b>CF AI     :</b> {'Siap' if sec['cf_ready'] else 'Belum diisi'}",
        f"<b>Vault Auth:</b> {'ON' if sec['vault_auth_on'] else 'OFF'}",
        f"<b>Subpath   :</b> <code>{esc(sec['drive_subpath'])}</code>",
        "",
        "<i>Gunakan tombol di bawah atau</i> <code>/auth help</code>.",
    ])


def build_auth_help_html():
    return "\n".join([
        "<b>PANDUAN /auth</b>",
        "",
        "<code>/auth</code> — Cek status Colab, Drive, &amp; API keys",
        "<code>/auth colab</code> — Login ulang OAuth Google Colab",
        "<code>/auth code &lt;KODE&gt;</code> — Kirim kode otorisasi (pesan otomatis dihapus)",
        "<code>/auth set &lt;KEY&gt; &lt;VAL&gt;</code> — Ubah env secret (pesan otomatis dihapus)",
        "<code>/auth rclone &lt;JSON&gt;</code> — Perbarui token OAuth Drive (pesan otomatis dihapus)",
        "",
        "<b>Key yang diizinkan:</b>",
        "<code>GEMINI_API_KEYS</code>, <code>CF_ACCOUNT_ID</code>, <code>CF_API_TOKEN</code>, "
        "<code>HGDL_AUTH_TOKEN</code> (isi <code>OFF</code> untuk mematikan), <code>RCLONE_DRIVE_SUBPATH</code>",
    ])


def kb_auth():
    return {"inline_keyboard": [
        [
            {"text": "Login Colab", "callback_data": "cb:auth:colab"},
            {"text": "Cek Ulang", "callback_data": "cb:auth:refresh"},
        ],
        [
            {"text": "Panduan Keys", "callback_data": "cb:auth:help"},
            {"text": "Status Batch", "callback_data": "cb:status"},
        ],
    ]}


def build_help_html():
    return (
        "<b>SUBA BOT</b>\n\n"
        "/status — Progres batch & GPU\n"
        "/cari — Cari drama dari teks/poster komunitas (atau kirim foto langsung)\n"
        "/list — Daftar series Drive\n"
        "/run — Mulai batch baru\n"
        "/merge — Merge MKV saja\n"
        "/log — Lihat log terbaru\n"
        "/stop — Stop batch & GPU\n"
        "/auth — Kelola login Colab, Drive & API keys\n"
        "/health — Cek kondisi server\n"
        "/help — Panduan singkat"
    )


def _get_vault_urls():
    hgdl_env = load_env("/root/hgdl-data/.env") if os.path.exists("/root/hgdl-data/.env") else {}
    local_url = (os.environ.get("HGDL_LOCAL_URL") or hgdl_env.get("HGDL_LOCAL_URL") or "http://127.0.0.1:8765").rstrip("/")
    public_url = (os.environ.get("HGDL_PUBLIC_URL") or hgdl_env.get("HGDL_PUBLIC_URL") or "https://vault.putraunyil.biz.id").rstrip("/")
    auth_token = (os.environ.get("HGDL_AUTH_TOKEN") or hgdl_env.get("HGDL_AUTH_TOKEN") or "").strip()
    return local_url, public_url, auth_token


def build_community_search_html(data):
    ex = data.get("extracted") or {}
    cands = data.get("candidates") or []
    hanzi = ex.get("hanziTitles") or []
    actors = ex.get("actors") or []
    meta_bits = []
    if data.get("cached"):
        meta_bits.append("cache")
    if data.get("visualReranked"):
        meta_bits.append("visual re-rank")
    if isinstance(data.get("elapsedMs"), (int, float)):
        meta_bits.append(f"{data['elapsedMs'] / 1000.0:.1f}s")
    head_meta = f" <i>({', '.join(meta_bits)})</i>" if meta_bits else ""
    lines = [f"<b>HASIL CARI POST KOMUNITAS</b>{head_meta}"]
    if hanzi:
        lines.append(f"<b>Hanzi:</b> {esc(' / '.join(str(x) for x in hanzi[:3]))}")
    if actors:
        lines.append(f"<b>Pemeran:</b> {esc(', '.join(str(x) for x in actors[:4]))}")
    if not cands:
        lines.append("\nBelum ditemukan kandidat cocok di Hongguo.")
        tried = data.get("triedQueries") or ex.get("triedQueries") or []
        if tried:
            lines.append(f"<i>Query dicoba:</i> {esc(', '.join(str(q) for q in tried[:6]))}")
        return "\n".join(lines)
    lines.append("")
    for i, c in enumerate(cands[:5]):
        title = str(c.get("title") or c.get("titleOrig") or c.get("id") or "?")
        orig = str(c.get("titleOrig") or "")
        ep = c.get("episodeCount") or 0
        sc = int(round(float(c.get("matchScore") or 0)))
        lvl = str(c.get("matchLevel") or "")
        status_label = str(c.get("vaultStatusLabel") or "")
        reasons = c.get("reasons") or []
        c_actors = c.get("actors") or []
        lines.append(f"<b>#{i + 1} {esc(title)}</b> ({sc}% {esc(lvl)})")
        if orig and orig != title:
            lines.append(f"   {esc(orig)}")
        sub_parts = []
        if ep:
            sub_parts.append(f"{ep} ep")
        if c_actors:
            sub_parts.append(", ".join(str(a) for a in c_actors[:3]))
        if sub_parts:
            lines.append(f"   <i>{esc(' | '.join(sub_parts))}</i>")
        if reasons:
            lines.append(f"   {esc(' · '.join(str(r) for r in reasons[:3]))}")
        if status_label:
            lines.append(f"   <b>[{esc(status_label)}]</b>")
    return "\n".join(lines)


def kb_community_results(token, candidates, public_url):
    rows = []
    pub = (public_url or "https://vault.putraunyil.biz.id").rstrip("/")
    for i, c in enumerate((candidates or [])[:5]):
        sid = str(c.get("id") or "").strip()
        if not sid:
            continue
        url = f"{pub}/?detail={sid}"
        status = str(c.get("vaultStatus") or "none")
        dl_label = f"#{i + 1} Status" if status in ("drive_done", "drive_progress", "drive_waiting", "queued") else f"#{i + 1} Download"
        rows.append([
            {"text": f"#{i + 1} Buka di Vault", "url": url},
            {"text": dl_label, "callback_data": f"cb:cs:ask:{token}:{i}"},
        ])
    return {"inline_keyboard": rows} if rows else None


def extract_media_from_message(msg):
    """Return (file_id_or_none, caption_str, media_group_id_or_none, is_image_doc)."""
    if not isinstance(msg, dict):
        return None, "", None, False
    caption = str(msg.get("caption") or "").strip()
    mgid = str(msg.get("media_group_id") or "").strip() or None
    photos = msg.get("photo")
    if isinstance(photos, list) and photos:
        best = photos[-1]
        if isinstance(best, dict) and best.get("file_id"):
            return str(best["file_id"]), caption, mgid, False
    doc = msg.get("document")
    if isinstance(doc, dict) and str(doc.get("mime_type") or "").startswith("image/") and doc.get("file_id"):
        return str(doc["file_id"]), caption, mgid, True
    return None, caption, mgid, False


def kb_help():
    return {"inline_keyboard": [
        [
            {"text": "Status", "callback_data": "cb:status"},
            {"text": "List", "callback_data": "cb:list"},
            {"text": "Mulai Batch", "callback_data": "cb:rw:open"},
        ],
    ]}


def kb_status(auto_on=False, interval_s=30, is_running=None):
    if is_running is None:
        is_running = bool(find_active_batch_pids())
    auto_lbl = f"Auto: ON ({int(interval_s)}d)" if auto_on else "Auto: OFF"
    row2 = (
        [{"text": "Log", "callback_data": "cb:log_20"}, {"text": "Stop", "callback_data": "cb:confirm_ask:stop"}]
        if is_running
        else [{"text": "Mulai Batch", "callback_data": "cb:rw:open"}, {"text": "Daftar Series", "callback_data": "cb:list"}]
    )
    return {"inline_keyboard": [
        [{"text": "Refresh", "callback_data": "cb:status_refresh"}, {"text": auto_lbl, "callback_data": "cb:auto_toggle"}],
        row2,
    ]}


def kb_health():
    return {"inline_keyboard": [
        [{"text": "Refresh", "callback_data": "cb:health_refresh"}, {"text": "Status", "callback_data": "cb:status"}],
    ]}


def kb_list(raw_table=""):
    return {"inline_keyboard": [
        [
            {"text": "Mulai Batch", "callback_data": "cb:rw:open"},
            {"text": "Refresh", "callback_data": "cb:list_force"},
        ],
    ]}


def kb_log():
    return {"inline_keyboard": [
        [{"text": "Log 20", "callback_data": "cb:log_20"}, {"text": "Log 40", "callback_data": "cb:log_40"}],
        [{"text": "Status", "callback_data": "cb:status"}],
    ]}


def kb_logs_list(count):
    n = min(5, max(0, int(count)))
    kb = []
    if n > 0:
        kb.append([{"text": f"#{i}", "callback_data": f"cb:log_idx:{i}"} for i in range(1, n + 1)])
    kb.append([{"text": "Log Terbaru", "callback_data": "cb:log_20"}, {"text": "Status", "callback_data": "cb:status"}])
    return {"inline_keyboard": kb}


def kb_confirm(action, yes_label="Ya, Stop"):
    return {"inline_keyboard": [
        [
            {"text": yes_label, "callback_data": f"cb:confirm:{action}"},
            {"text": "Batal", "callback_data": "cb:confirm:cancel"},
        ]
    ]}


def kb_stuck_alert():
    return {"inline_keyboard": [
        [{"text": "Log 20", "callback_data": "cb:log_20"}, {"text": "Status", "callback_data": "cb:status"}],
        [{"text": "Stop Batch", "callback_data": "cb:confirm_ask:stop"}],
    ]}


def _trim_pre_lines(lines, header_len, max_len=MAX_MSG_LEN):
    budget = max(400, max_len - header_len - 40)
    kept = []
    used = 0
    for line in reversed(lines):
        el = esc(line)
        if used + len(el) + 1 > budget and kept:
            break
        kept.append(el)
        used += len(el) + 1
    kept.reverse()
    return "\n".join(kept)


def lookup_drive_done_videos(series_names, repo_dir=SUBA_REPO):
    names = [str(n or "").strip() for n in (series_names or ()) if str(n or "").strip()]
    if not names:
        return {}
    res = {}
    try:
        src_dir = os.path.join(repo_dir, "notebook", "src")
        for p in (repo_dir, src_dir):
            if os.path.isdir(p) and p not in sys.path:
                sys.path.insert(0, p)
        import colab_batch
        import colab_cli_runner
        from shared.gdrive_api import GDriveClient

        env = colab_batch.load_env_file(os.path.join(repo_dir, ".env.colab"))
        rclone_conf = colab_batch.find_rclone_config()
        remote = env.get("RCLONE_REMOTE", "gdrive")
        subpath = env.get("RCLONE_DRIVE_SUBPATH", "duanju").strip("/")
        creds = colab_batch.extract_rclone_oauth_creds(rclone_conf, remote)
        client = GDriveClient(
            creds["GDRIVE_CLIENT_ID"],
            creds["GDRIVE_CLIENT_SECRET"],
            creds["GDRIVE_REFRESH_TOKEN"],
        )
        base_id = client.resolve_path(subpath, create=False)
        if not base_id:
            return {}
        out_root = client.find_child(base_id, "output", folders_only=True)
        if not out_root:
            return {}
        done_root = client.find_child(out_root["id"], "DONE", folders_only=True)
        if not done_root:
            return {}
        for sn in dict.fromkeys(names):
            sf = client.find_child(done_root["id"], sn, folders_only=True)
            if not sf:
                continue
            mv = colab_cli_runner._find_remote_merged_video_item(client, sf["id"])
            if not mv:
                continue
            mv_name, mv_id = mv
            size_str = ""
            try:
                mf = client.find_child(sf["id"], "merged", folders_only=True)
                if mf:
                    for item in (client.list_children(mf["id"], folders_only=False) or ()):
                        if str(item.get("id") or "") == mv_id:
                            sz_b = int(item.get("size") or 0)
                            if sz_b > 0:
                                size_str = f"{sz_b / 1048576.0:.1f} MB"
                            break
            except Exception:
                pass
            res[sn] = {
                "url": f"https://drive.google.com/file/d/{mv_id}/view",
                "url_name": mv_name,
                "size": size_str,
            }
    except Exception:
        return {}
    return res


def enrich_outcomes_with_drive_urls(info_fin, lookup_fn=None):
    if not info_fin or not info_fin.get("series_outcomes"):
        return info_fin
    need = [
        r["name"]
        for r in info_fin["series_outcomes"]
        if r.get("status") != "INCOMPLETE" and (r.get("status") != "DONE" or not r.get("url"))
    ]
    if not need:
        return info_fin
    try:
        found = (lookup_fn or lookup_drive_done_videos)(need) or {}
    except Exception:
        found = {}
    for rec in info_fin["series_outcomes"]:
        hit = found.get(rec["name"])
        if not hit or not hit.get("url"):
            continue
        rec["status"] = "DONE"
        cur_is_mkv = (rec.get("url_name") or "").lower().endswith(".mkv")
        new_is_mkv = (hit.get("url_name") or "").lower().endswith(".mkv")
        if not rec.get("url") or (not cur_is_mkv and new_is_mkv):
            rec["url"] = hit["url"]
            rec["url_name"] = hit.get("url_name", "")
        if not rec.get("size") and hit.get("size"):
            rec["size"] = hit["size"]
    if (
        info_fin["series_outcomes"]
        and not info_fin.get("has_incomplete")
        and all(r.get("status") == "DONE" for r in info_fin["series_outcomes"])
    ):
        if not info_fin.get("batch_done"):
            info_fin["batch_done"] = True
            info_fin["recovered_via_drive"] = True
    return info_fin


def build_batch_done_notification(info_fin, rc_col, col_out, token=""):
    gpu_still_on = bool(rc_col == 0 and COLAB_LINE_RE.search(col_out or ""))
    if info_fin and info_fin["batch_done"]:
        if info_fin.get("has_incomplete"):
            title = "<b>BATCH SELESAI (ADA SERIES INCOMPLETE)</b>"
        else:
            title = "<b>BATCH SUBA SELESAI</b>"
    else:
        title = "<b>BATCH SUBA BERHENTI / CEK LOG</b>"
    parts = [title]
    done_urls = []
    if info_fin:
        dur_txt = ""
        if info_fin.get("start_ts") and info_fin["mtime"] >= info_fin["start_ts"]:
            dur_txt = f" • {fmt_duration(info_fin['mtime'] - info_fin['start_ts'])}"
        parts.append(f"<b>Log:</b> <code>{esc(info_fin['name'])}</code> ({info_fin['size_kb']} KB{dur_txt})")
        if info_fin.get("recovered_via_drive"):
            parts.append("<i>(Terverifikasi selesai di Google Drive setelah koneksi log terputus)</i>")
        if info_fin.get("series_outcomes"):
            parts.append("<b>Ringkasan Series:</b>")
            for rec in info_fin["series_outcomes"]:
                extra = []
                if rec.get("size"):
                    extra.append(rec["size"])
                if rec.get("note"):
                    extra.append(rec["note"])
                ex_txt = f" ({', '.join(extra)})" if extra else ""
                parts.append(f"• {esc(rec['name'])} — <b>{esc(rec['status'])}</b>{esc(ex_txt)}")
                if info_fin.get("batch_done") and rec.get("status") == "DONE" and rec.get("url"):
                    nm_f = rec.get("url_name") or ""
                    lbl = "MKV" if nm_f.lower().endswith(".mkv") else "Video"
                    parts.append(f"  {lbl}: <a href=\"{esc(rec['url'])}\">{esc(rec['url'])}</a>")
                    done_urls.append((rec["name"], rec["url"], nm_f))
        elif info_fin["series_name"]:
            idx = f"[{info_fin['series_idx']}] " if info_fin["series_idx"] else ""
            parts.append(f"<b>Terakhir:</b> {esc(idx + info_fin['series_name'])} • <code>{esc(info_fin['stage'] or '-')}</code>")
    parts.append("")
    parts.append("<b>Colab GPU</b>")
    parts.append(_compact_colab_sessions(rc_col, col_out))
    reply_kb = kb_status()
    if gpu_still_on:
        parts.append("<b>PERINGATAN:</b> Sesi GPU Colab masih aktif!")
        reply_kb = {"inline_keyboard": [
            [{"text": "Kill GPU Sekarang", "callback_data": "cb:confirm_ask:colabstop"}],
            [{"text": "Refresh", "callback_data": "cb:status_refresh"}, {"text": "Log 20", "callback_data": "cb:log_20"}],
        ]}
    elif done_urls:
        url_rows = []
        if len(done_urls) == 1:
            _nm, url, nm_f = done_urls[0]
            btn_lbl = "Buka MKV di Drive" if nm_f.lower().endswith(".mkv") else "Buka Video di Drive"
            url_rows.append([{"text": btn_lbl, "url": url}])
        else:
            for nm, url, nm_f in done_urls[:3]:
                kind = "MKV" if nm_f.lower().endswith(".mkv") else "Video"
                url_rows.append([{"text": f"{kind}: {_short_series_name(nm, 22)}", "url": url}])
        reply_kb = {"inline_keyboard": url_rows + list(reply_kb.get("inline_keyboard") or [])}
    msg_head = "\n".join(parts)
    if info_fin and info_fin["tail_lines"]:
        safe_tail = [mask_secrets(l, token) for l in info_fin["tail_lines"]]
        body = _trim_pre_lines(safe_tail, len(msg_head))
        msg_head = f"{msg_head}\n\n<b>12 baris terakhir</b>\n<pre>{body}</pre>"
    return msg_head, reply_kb


def _compute_batch_elapsed(pids, info):
    if not pids:
        return None
    now = time.time()
    if info and info.get("start_ts") and (now - info["mtime"]) < 1800 and info["start_ts"] <= now:
        return now - info["start_ts"]
    if pids[0][1] and pids[0][1] <= now:
        return now - pids[0][1]
    return None


class SubaTelegramBot:
    def __init__(self, token, allowed_chats, poll_timeout=25, watch_interval=15,
                 auto_refresh_interval=30, stuck_alert_sec=STUCK_ALERT_SEC):
        self.token = token
        self.allowed_chats = set(allowed_chats)
        self.poll_timeout = max(5, min(50, int(poll_timeout)))
        self.watch_interval = max(5, int(watch_interval))
        self.auto_refresh_interval = max(15, min(600, int(auto_refresh_interval)))
        self.stuck_alert_sec = max(60, int(stuck_alert_sec))
        self.api_base = f"https://api.telegram.org/bot{token}"
        self.session = requests.Session()
        self._series_cache = (0.0, "", {})
        self._sessions_cache = (0.0, 0, "")
        self._usage_cache = (0.0, 0, "")
        self._live_status = {}
        self._pending_confirms = {}
        self._pending_auth = {}
        self._run_drafts = {}
        self._media_groups = {}
        self._community_results = {}
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._offset = None

    def _tg_download_file_b64(self, file_id, max_bytes=6 * 1024 * 1024):
        import base64
        meta = self._tg("getFile", {"file_id": file_id}, timeout=20)
        fpath = (meta or {}).get("file_path")
        if not fpath:
            raise RuntimeError("Telegram getFile tidak mengembalikan file_path")
        url = f"https://api.telegram.org/file/bot{self.token}/{fpath}"
        r = self.session.get(url, timeout=30)
        if not r.ok:
            raise RuntimeError(mask_secrets(f"Gagal unduh media HTTP {r.status_code}", self.token))
        raw = r.content
        if len(raw) > max_bytes:
            raise RuntimeError("Ukuran gambar melebihi batas 6 MB")
        return base64.b64encode(raw).decode("ascii")

    def _vault_api(self, method, path, payload=None, timeout=90):
        local_url, _pub_url, auth_token = _get_vault_urls()
        url = f"{local_url}{path}"
        headers = {"Accept": "application/json"}
        if auth_token:
            headers["Authorization"] = f"Bearer {auth_token}"
        kwargs = {"headers": headers, "timeout": timeout}
        if payload is not None:
            headers["Content-Type"] = "application/json"
            kwargs["json"] = payload
        resp = self.session.request(method.upper(), url, **kwargs)
        try:
            body = resp.json()
        except Exception:
            body = {"error": (resp.text or f"HTTP {resp.status_code}")[:300]}
        return resp.status_code, body if isinstance(body, dict) else {"data": body}

    def _store_community_result(self, candidates):
        import secrets as _sec
        tok = _sec.token_hex(4)
        now = time.time()
        with self._lock:
            expired = [k for k, v in self._community_results.items() if now - v["ts"] > 1800]
            for k in expired:
                self._community_results.pop(k, None)
            if len(self._community_results) >= 50:
                oldest = min(self._community_results.items(), key=lambda kv: kv[1]["ts"])[0]
                self._community_results.pop(oldest, None)
            self._community_results[tok] = {"ts": now, "candidates": list(candidates or [])}
        return tok

    def _get_community_candidate(self, tok, idx):
        with self._lock:
            slot = self._community_results.get(tok)
            if not slot or time.time() - slot["ts"] > 1800:
                return None
            cands = slot.get("candidates") or []
            if 0 <= idx < len(cands):
                return cands[idx]
        return None

    def _handle_community_search(self, chat_id, file_ids, text=""):
        label = "Membaca poster & mencari di Hongguo..." if file_ids else "Mencari drama di Hongguo..."
        wait_mid = self.send(chat_id, f"<i>{esc(label)}</i>")
        try:
            images_b64 = [self._tg_download_file_b64(fid) for fid in (file_ids or [])[:2]]
            status_code, data = self._vault_api(
                "POST",
                "/api/search/community",
                {"images": images_b64, "text": (text or "").strip()},
                timeout=95,
            )
            if status_code >= 400:
                err_msg = data.get("error") or f"HTTP {status_code}"
                out_html = f"<b>Gagal mencari drama:</b> {esc(err_msg)}"
                if wait_mid is not None:
                    self.edit(chat_id, wait_mid, out_html)
                else:
                    self.send(chat_id, out_html)
                return
            _local_url, public_url, _tok = _get_vault_urls()
            cands = data.get("candidates") or []
            tok = self._store_community_result(cands)
            out_html = build_community_search_html(data)
            markup = kb_community_results(tok, cands, public_url)
            if wait_mid is not None:
                self.edit(chat_id, wait_mid, out_html, reply_markup=markup)
            else:
                self.send(chat_id, out_html, reply_markup=markup)
        except Exception as exc:
            err_html = f"<b>Gagal mencari drama:</b> <code>{esc(mask_secrets(str(exc), self.token))}</code>"
            if wait_mid is not None:
                self.edit(chat_id, wait_mid, err_html)
            else:
                self.send(chat_id, err_html)

    def _enqueue_media_group(self, chat_id, mgid, file_id, caption):
        def _flush():
            with self._lock:
                grp = self._media_groups.pop(mgid, None)
            if not grp:
                return
            t = threading.Thread(
                target=self._handle_community_search,
                args=(grp["chat_id"], grp["file_ids"][:2], grp["caption"]),
                daemon=True,
            )
            t.start()

        with self._lock:
            grp = self._media_groups.get(mgid)
            if grp is None:
                timer = threading.Timer(1.6, _flush)
                timer.daemon = True
                grp = {"chat_id": chat_id, "file_ids": [], "caption": "", "timer": timer}
                self._media_groups[mgid] = grp
                timer.start()
            if len(grp["file_ids"]) < 2 and file_id not in grp["file_ids"]:
                grp["file_ids"].append(file_id)
            if caption and not grp["caption"]:
                grp["caption"] = caption

    def delete_message(self, chat_id, message_id):
        if message_id is None:
            return
        try:
            self._tg("deleteMessage", {"chat_id": chat_id, "message_id": message_id}, timeout=8)
        except Exception:
            pass

    def _tg(self, method, payload=None, timeout=35):
        url = f"{self.api_base}/{method}"
        resp = self.session.post(url, json=payload or {}, timeout=timeout)
        data = resp.json()
        if not data.get("ok"):
            desc = data.get("description", "unknown error")
            params = data.get("parameters") or {}
            retry_after = params.get("retry_after")
            err = RuntimeError(f"Telegram {method} gagal: {mask_secrets(desc, self.token)}")
            if retry_after is not None:
                err.retry_after = int(retry_after)
            raise err
        return data.get("result")

    def send(self, chat_id, text, html_mode=True, reply_markup=None):
        safe = mask_secrets(text, self.token).strip()
        if not safe:
            return None
        payload = {
            "chat_id": chat_id,
            "text": safe[:MAX_MSG_LEN],
            "disable_web_page_preview": True,
        }
        if html_mode:
            payload["parse_mode"] = "HTML"
        if reply_markup:
            payload["reply_markup"] = reply_markup
        try:
            res = self._tg("sendMessage", payload, timeout=20)
            return res.get("message_id") if isinstance(res, dict) else None
        except Exception as exc:
            err_msg = mask_secrets(exc, self.token)
            if html_mode and "can't parse entities" in err_msg.lower():
                payload.pop("parse_mode", None)
                payload["text"] = html.unescape(TAG_RE.sub("", safe))[:MAX_MSG_LEN]
                try:
                    res = self._tg("sendMessage", payload, timeout=20)
                    return res.get("message_id") if isinstance(res, dict) else None
                except Exception as exc2:
                    err_msg = mask_secrets(exc2, self.token)
            print(f"[bot] sendMessage err: {err_msg}", flush=True)
            return None

    def edit(self, chat_id, message_id, text, html_mode=True, reply_markup=None):
        safe = mask_secrets(text, self.token).strip()
        if not safe:
            return False, 0
        payload = {
            "chat_id": chat_id,
            "message_id": message_id,
            "text": safe[:MAX_MSG_LEN],
            "disable_web_page_preview": True,
        }
        if html_mode:
            payload["parse_mode"] = "HTML"
        if reply_markup:
            payload["reply_markup"] = reply_markup
        try:
            self._tg("editMessageText", payload, timeout=20)
            return True, 0
        except Exception as exc:
            retry_after = int(getattr(exc, "retry_after", 0) or 0)
            err_msg = mask_secrets(exc, self.token)
            if "message is not modified" in err_msg.lower():
                return True, 0
            if retry_after > 0:
                print(f"[bot] editMessageText 429 retry_after={retry_after}s", flush=True)
                return False, retry_after
            if html_mode and "can't parse entities" in err_msg.lower():
                payload.pop("parse_mode", None)
                payload["text"] = html.unescape(TAG_RE.sub("", safe))[:MAX_MSG_LEN]
                try:
                    self._tg("editMessageText", payload, timeout=20)
                    return True, 0
                except Exception as exc2:
                    err_msg = mask_secrets(exc2, self.token)
            print(f"[bot] editMessageText err: {err_msg}", flush=True)
            return False, 0

    def answer_cb(self, cb_id, text=""):
        try:
            self._tg("answerCallbackQuery", {"callback_query_id": cb_id, "text": text[:180]}, timeout=10)
        except Exception:
            pass

    def broadcast(self, text, html_mode=True, reply_markup=None):
        for cid in sorted(self.allowed_chats):
            self.send(cid, text, html_mode=html_mode, reply_markup=reply_markup)

    def get_colab_sessions(self, force=False):
        now = time.time()
        with self._lock:
            ts, cached_rc, cached_out = self._sessions_cache
            if not force and cached_out and (now - ts) < 45:
                return cached_rc, cached_out
        rc, out = run_cmd([COLAB_BIN, "sessions"], timeout=20)
        masked = mask_secrets(out, self.token)
        if rc == 0 and masked:
            with self._lock:
                self._sessions_cache = (now, rc, masked)
        return rc, masked

    def get_colab_usage(self, force=False):
        now = time.time()
        with self._lock:
            ts, cached_rc, cached_out = self._usage_cache
            if not force and cached_out and (now - ts) < 60:
                return cached_rc, cached_out
        rc, out = run_cmd([COLAB_BIN, "usage"], timeout=25)
        masked = mask_secrets(out, self.token)
        if rc == 0 and masked:
            with self._lock:
                self._usage_cache = (now, rc, masked)
        return rc, masked

    def get_series_list(self, force=False):
        now = time.time()
        with self._lock:
            ts, cached_txt, cached_map = self._series_cache
            if not force and cached_txt and (now - ts) < LIST_CACHE_TTL:
                return cached_txt, dict(cached_map)
        rc, out = run_cmd([SUBA_BIN, "list"], timeout=35)
        if rc != 0:
            return f"Gagal ambil daftar series (exit {rc}):\n{out}", {}
        smap = {idx: name for idx, _st, name in _parse_series_rows(out)}
        with self._lock:
            self._series_cache = (now, out, smap)
        return out, dict(smap)

    def build_status_html(self, force_colab=False, auto_on=False):
        pids = find_active_batch_pids()
        info = parse_latest_log(tail_n=10)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            f_sess = ex.submit(self.get_colab_sessions, force_colab)
            f_usage = ex.submit(self.get_colab_usage, force_colab)
            rc, colab_out = f_sess.result()
            rc_u, usage_out = f_usage.result()
        gpu_txt = _compact_colab_sessions(rc, colab_out)
        gpu_active = bool(rc == 0 and COLAB_LINE_RE.search(colab_out or ""))
        is_clean_idle = (
            (not pids)
            and (not gpu_active)
            and (not info or info.get("batch_done") or info.get("session_stopped"))
        )

        if pids:
            elapsed = _compute_batch_elapsed(pids, info)
            dur = f" ({fmt_duration(elapsed)})" if elapsed is not None else ""
            lines = [f"<b>SUBA</b> • <b>AKTIF</b>{esc(dur)}"]
        else:
            lines = ["<b>SUBA</b> • <b>IDLE</b>"]
        lines.append("")

        if is_clean_idle:
            lines.append("<i>Tidak ada batch berjalan.</i>")
        elif info:
            if info["series_name"]:
                idx = f"[{info['series_idx']}] " if info["series_idx"] else ""
                lines.append(f"<b>Series:</b> {esc(idx + _short_series_name(info['series_name'], 32))}")
            if info["stage"]:
                lines.append(f"<b>Stage:</b>  <code>{esc(info['stage'])}</code>")
            if info["progress_frac"] and info["progress_pct"]:
                pct_num = info["progress_pct"].rstrip("%")
                bar = make_bar(pct_num, 10)
                det = _compact_progress_detail(info["progress_detail"])
                tail = f"{info['progress_frac']}" + (f" • {det}" if det else "")
                lines.append(f"<code>{bar}</code> <b>{esc(info['progress_pct'])}</b>")
                lines.append(f"<i>{esc(tail)}</i>")
            if pids and info["last_drive"] and info["last_drive"].startswith(("pull ", "upload ")):
                lines.append(f"<b>Drive:</b>  {esc(_compact_drive(info['last_drive']))}")
            if not pids and info["recent_errors"]:
                lines.append(f"<b>Error:</b>  <code>{esc(info['recent_errors'][-1][:100])}</code>")
            if not pids and gpu_active:
                lines.append("<i>GPU Colab masih aktif di cloud (cek hasil setelah selesai).</i>")
        elif gpu_active:
            lines.append("<i>GPU Colab masih aktif di cloud (cek hasil setelah selesai).</i>")
        else:
            lines.append("<i>Tidak ada batch berjalan.</i>")

        fq = parse_free_quota_from_colab_log()
        gpu_extra = ""
        if fq and fq.get("remaining_tokens", 0) > 0:
            total_min = max(0, fq["rem_sec"] // 60)
            h, m = divmod(total_min, 60)
            gpu_extra = f" • Sisa ~{h}j {m}m" if h else f" • Sisa ~{m}m"
        elif rc_u == 0 and USAGE_BAL_RE.search(usage_out or ""):
            m_b = USAGE_BAL_RE.search(usage_out or "")
            if float(m_b.group(1)) > 0:
                gpu_extra = f" • {m_b.group(1)} CU"
        lines.append("")
        lines.append(f"<b>GPU:</b> {gpu_txt}{esc(gpu_extra)}")

        foot_bits = []
        if not is_clean_idle and info:
            foot_bits.append(f"Update {info['mtime_str']}")
        if auto_on:
            foot_bits.append(f"Auto {self.auto_refresh_interval}d")
        if foot_bits:
            lines.append(f"<i>{' • '.join(foot_bits)}</i>")
        return "\n".join(lines)

    def build_log_html(self, n=25, log_idx=None):
        n = max(5, min(80, int(n)))
        if log_idx is not None:
            logs = list_run_logs(limit=10)
            if log_idx < 1 or log_idx > len(logs):
                return f"<i>Log #{log_idx} tidak ditemukan (tersedia {len(logs)} log).</i>"
            info = parse_log_file(logs[log_idx - 1][3], tail_n=n)
        else:
            info = parse_latest_log(tail_n=n)
        if not info:
            return "<i>Belum ada file run-*.log di /root/suba-logs.</i>"
        lbl = f"LOG #{log_idx}" if log_idx is not None else "LOG TERBARU"
        header = (
            f"<b>{lbl}</b> • <code>{esc(info['name'])}</code>\n"
            f"<i>{n} baris terakhir • update {esc(info['mtime_str'])}</i>\n\n"
        )
        safe_lines = [mask_secrets(l, self.token) for l in info["tail_lines"]]
        body = _trim_pre_lines(safe_lines, len(header))
        return f"{header}<pre>{body}</pre>"

    def _set_confirm(self, chat_id, action, ttl=60):
        self._pending_confirms[(chat_id, action)] = time.time() + ttl

    def _consume_confirm(self, chat_id, action):
        key = (chat_id, action)
        exp = self._pending_confirms.get(key)
        if not exp or time.time() > exp:
            self._pending_confirms.pop(key, None)
            return False
        self._pending_confirms.pop(key, None)
        return True

    def _parse_run_args(self, tokens):
        cmd = [SUBA_BIN, "run"]
        want_done = False
        for tok in tokens:
            low = tok.lower()
            if low == "noasr":
                cmd.append("--no-asr")
            elif low == "720p":
                cmd.append("--720p")
            elif low == "keep":
                cmd.append("--keep")
            elif low == "hardsub":
                cmd.append("--hardsub")
            elif low == "ass":
                cmd.extend(["--softsub-codec", "ass"])
            elif low == "srt":
                cmd.extend(["--softsub-codec", "srt"])
            elif low == "perep":
                cmd.append("--per-episode-mkv")
            elif low == "done":
                want_done = True
            elif low == "all":
                cmd.extend(["--series", "ALL_ACTIVE"])
            elif low == "waiting":
                cmd.extend(["--series", "ALL_WAITING"])
            elif low.startswith("source="):
                val = tok.split("=", 1)[1].strip().lower()
                if val not in ALLOWED_HARDSUB_SOURCES:
                    raise ValueError("source hanya boleh: " + ", ".join(sorted(ALLOWED_HARDSUB_SOURCES)))
                cmd.extend(["--hardsub-source", val])
            elif low.startswith("max="):
                val = tok.split("=", 1)[1].strip()
                if not val.isdigit() or int(val) < 1:
                    raise ValueError("max=<N> harus angka positif.")
                cmd.extend(["--max-episodes", val])
            elif low.startswith("stages="):
                raw = tok.split("=", 1)[1].strip()
                parts = [p.strip().lower() for p in raw.split(",") if p.strip()]
                if not parts or any(p not in ALLOWED_STAGES for p in parts):
                    raise ValueError("stages hanya boleh: " + ",".join(sorted(ALLOWED_STAGES)))
                cmd.extend(["--stages", ",".join(parts)])
            elif low.startswith("series="):
                raw = tok.split("=", 1)[1].strip()
                nums = [p.strip() for p in raw.split(",") if p.strip()]
                if not nums or any(not n.isdigit() for n in nums):
                    raise ValueError("series= harus nomor dari /list, mis. series=1,2")
                _, smap = self.get_series_list(force=False)
                if any(n not in smap for n in nums):
                    _, smap = self.get_series_list(force=True)
                names = []
                for n in nums:
                    if n not in smap:
                        raise ValueError(f"Nomor series {n} tidak ditemukan di /list.")
                    names.append(smap[n])
                cmd.extend(["--series", *names])
            else:
                raise ValueError(
                    f"Opsi tidak dikenal: {tok}\n"
                    "Opsi valid: all, waiting, done, hardsub, ass, srt, source=<ocr|hybrid|asr>, "
                    "perep, noasr, 720p, keep, max=<N>, stages=<a,b>, series=<1,2>"
                )
        if want_done and "ALL_ACTIVE" in cmd:
            cmd[cmd.index("ALL_ACTIVE")] = "ALL"
        return cmd

    def _launch_batch_cmd(self, chat_id, run_cmd_args, edit_mid=None, summary_html=None):
        pids = find_active_batch_pids()
        if pids:
            msg = "<b>Batch masih berjalan.</b>\nTunggu selesai atau <code>/stop</code> dulu."
            if edit_mid is not None:
                self.edit(chat_id, edit_mid, msg, reply_markup=kb_status(is_running=True))
            else:
                self.send(chat_id, msg, reply_markup=kb_status(is_running=True))
            return False
        rc_c, col_out = self.get_colab_sessions(force=True)
        if rc_c == 0 and COLAB_LINE_RE.search(col_out or ""):
            msg = (
                "<b>Sesi GPU Colab masih aktif di cloud.</b>\n"
                "Kemungkinan batch sebelumnya masih berjalan (mis. setelah container restart). "
                "Tunggu selesai atau hentikan GPU dulu dengan <code>/stop</code>."
            )
            kb = {"inline_keyboard": [
                [{"text": "Kill GPU Sekarang", "callback_data": "cb:confirm_ask:colabstop"}],
                [{"text": "Lihat Status", "callback_data": "cb:status"}],
            ]}
            if edit_mid is not None:
                self.edit(chat_id, edit_mid, msg, reply_markup=kb)
            else:
                self.send(chat_id, msg, reply_markup=kb)
            return False
        sess_name = f"suba-job-{datetime.datetime.now(tz=WIB).strftime('%H%M%S')}"
        rc, out = run_cmd(["tmux", "new-session", "-d", "-s", sess_name, "--", *run_cmd_args], timeout=15)
        if rc != 0:
            err_msg = f"<b>Gagal memulai batch</b>\n<pre>{esc(out)}</pre>"
            if edit_mid is not None:
                self.edit(chat_id, edit_mid, err_msg)
            else:
                self.send(chat_id, err_msg)
            return False
        ok_kb = {"inline_keyboard": [[{"text": "Lihat Status", "callback_data": "cb:status"}]]}
        ok_msg = summary_html or f"<b>BATCH DIMULAI</b>\n<i>Sedang menyiapkan GPU Colab...</i>"
        if edit_mid is not None:
            self.edit(chat_id, edit_mid, ok_msg, reply_markup=ok_kb)
        else:
            self.send(chat_id, ok_msg, reply_markup=ok_kb)
        return True

    def _open_run_wizard(self, chat_id, draft=None, edit_mid=None):
        txt, smap = self.get_series_list(force=False)
        rows = _parse_series_rows(txt)
        d = draft if draft is not None else default_run_draft()
        with self._lock:
            self._run_drafts[chat_id] = d
        html_txt = build_run_wizard_html(d, rows, smap)
        kb = kb_run_wizard(d, rows)
        if edit_mid is not None:
            self.edit(chat_id, edit_mid, html_txt, reply_markup=kb)
        else:
            self.send(chat_id, html_txt, reply_markup=kb)

    def _exec_stop(self, chat_id, kill_only=False):
        if kill_only:
            rc, out = run_cmd([SUBA_BIN, "stop"], timeout=30)
            self.send(chat_id, f"<b>COLAB STOP</b> (exit {rc})\n<pre>{esc(out or 'ok')}</pre>", reply_markup=kb_status())
            return
        pids = find_active_batch_pids()
        notes = []
        for pid, _, _ in pids:
            try:
                os.kill(pid, signal.SIGINT)
                notes.append(f"SIGINT → PID {pid}")
            except OSError as exc:
                notes.append(f"PID {pid} gagal: {exc}")
        if pids:
            deadline = time.time() + 6
            while time.time() < deadline and find_active_batch_pids():
                time.sleep(0.5)
        rc, out = run_cmd([SUBA_BIN, "stop"], timeout=30)
        notes.append(f"suba stop (exit {rc}): {out or 'ok'}")
        self.send(chat_id, "<b>STOP DIJALANKAN</b>\n<pre>" + esc("\n".join(notes)) + "</pre>", reply_markup=kb_status())

    def handle_callback(self, cb):
        cb_id = cb.get("id")
        data = cb.get("data") or ""
        msg = cb.get("message") or {}
        chat = msg.get("chat") or {}
        cid = chat.get("id")
        mid = msg.get("message_id")
        if cid is None or cid not in self.allowed_chats:
            self.answer_cb(cb_id, "Tidak diizinkan")
            return

        if data.startswith("cb:rw:"):
            parts = data.split(":")
            act = parts[2] if len(parts) > 2 else ""
            val = parts[3] if len(parts) > 3 else ""
            if act == "open":
                self.answer_cb(cb_id)
                self._open_run_wizard(cid, default_run_draft())
                return
            if act == "merge":
                self.answer_cb(cb_id)
                self._open_run_wizard(cid, default_run_draft(stage_preset="merge_vid", view="series"))
                return
            if act == "pick" and val.isdigit():
                self.answer_cb(cb_id)
                txt, _ = self.get_series_list(force=False)
                rows = _parse_series_rows(txt)
                is_done = any(r[0] == val and r[1] == "DONE" for r in rows)
                self._open_run_wizard(cid, default_run_draft(series_nums=[val], include_done=is_done, view="main"))
                return
            if act == "cancel":
                with self._lock:
                    self._run_drafts.pop(cid, None)
                self.answer_cb(cb_id, "Dibatalkan")
                self.edit(cid, mid, "<i>Run wizard dibatalkan.</i>")
                return
            with self._lock:
                draft = dict(self._run_drafts.get(cid) or default_run_draft())
                draft["series_nums"] = list(draft.get("series_nums") or [])
                draft["custom_stages"] = list(draft.get("custom_stages") or ORDERED_STAGES)
            if act == "view":
                draft["view"] = val or "main"
            elif act == "all":
                draft["series_nums"] = []
                draft["target_mode"] = "active"
            elif act == "waiting":
                draft["series_nums"] = []
                draft["target_mode"] = "waiting"
                draft["include_done"] = False
            elif act == "tog" and val.isdigit():
                if val in draft["series_nums"]:
                    draft["series_nums"].remove(val)
                else:
                    draft["series_nums"].append(val)
                    draft["target_mode"] = "active"
                txt_r, _ = self.get_series_list(force=False)
                if any(r[0] == val and r[1] == "DONE" for r in _parse_series_rows(txt_r)):
                    if val in draft["series_nums"]:
                        draft["include_done"] = True
            elif act == "stg":
                draft["stage_preset"] = val or "full"
                if val == "full":
                    draft["custom_stages"] = list(ORDERED_STAGES)
            elif act == "cst" and val in ALLOWED_STAGES:
                cur_list = list(_draft_stage_list(draft))
                if val in cur_list:
                    if len(cur_list) > 1:
                        cur_list.remove(val)
                else:
                    cur_list.append(val)
                draft["stage_preset"] = "custom"
                draft["custom_stages"] = [s for s in ORDERED_STAGES if s in set(cur_list)]
            elif act == "fmt" and val in _FMT_LABELS:
                draft["output_fmt"] = val
            elif act == "opt":
                if val == "asr":
                    draft["no_asr"] = not draft.get("no_asr", False)
                elif val == "720p":
                    draft["res_720p"] = not draft.get("res_720p", False)
                elif val == "perep":
                    draft["per_ep_mkv"] = not draft.get("per_ep_mkv", False)
                elif val == "keep":
                    draft["keep_gpu"] = not draft.get("keep_gpu", False)
                elif val == "done":
                    draft["include_done"] = not draft.get("include_done", False)
                    if draft["include_done"] and not draft["series_nums"] and draft.get("target_mode") == "waiting":
                        draft["target_mode"] = "active"
            elif act == "start":
                txt_l, smap = self.get_series_list(force=False)
                run_cmd_args = build_cmd_from_draft(draft, smap)
                s_nums = [str(n) for n in (draft.get("series_nums") or ())]
                if s_nums:
                    tgt_txt = ", ".join(_short_series_name(smap.get(n, n), 24) for n in s_nums)
                elif draft.get("target_mode") == "waiting":
                    tgt_txt = "Semua Waiting"
                else:
                    tgt_txt = "Semua Aktif (+DONE)" if draft.get("include_done") else "Semua Aktif"
                mode_txt = _PRESET_LABELS.get(draft.get("stage_preset", "full"), "Full Pipeline")
                fmt_txt = _FMT_LABELS.get(draft.get("output_fmt", "srt"), "Softsub MKV (SRT)")
                summary_html = (
                    f"<b>BATCH DIMULAI</b>\n\n"
                    f"<b>Target :</b> {esc(tgt_txt)}\n"
                    f"<b>Mode   :</b> {esc(mode_txt)}\n"
                    f"<b>Format :</b> {esc(fmt_txt)}"
                )
                with self._lock:
                    self._run_drafts.pop(cid, None)
                self.answer_cb(cb_id, "Memulai batch...")
                self._launch_batch_cmd(cid, run_cmd_args, edit_mid=mid, summary_html=summary_html)
                return
            self.answer_cb(cb_id)
            self._open_run_wizard(cid, draft, edit_mid=mid)
            return

        if data.startswith("cb:confirm_ask:"):
            act = data.split(":", 2)[2]
            if act in ("stop", "colabstop"):
                self._set_confirm(cid, act)
                self.answer_cb(cb_id)
                lbl = "Matikan sesi GPU Colab sekarang?" if act == "colabstop" else "Hentikan batch dan matikan GPU Colab?"
                self.send(cid, f"<b>Konfirmasi</b>\n{lbl}", reply_markup=kb_confirm(act))
                return

        if data.startswith("cb:confirm:"):
            act = data.split(":", 2)[2]
            if act == "cancel":
                with self._lock:
                    self._pending_confirms.pop((cid, "stop"), None)
                    self._pending_confirms.pop((cid, "colabstop"), None)
                self.answer_cb(cb_id, "Dibatalkan")
                self.edit(cid, mid, "<i>Aksi dibatalkan.</i>")
                return
            if act in ("stop", "colabstop"):
                if not self._consume_confirm(cid, act):
                    self.answer_cb(cb_id, "Kedaluwarsa")
                    self.edit(cid, mid, "<i>Konfirmasi kedaluwarsa. Kirim perintah lagi.</i>")
                    return
                self.answer_cb(cb_id, "Menjalankan...")
                self._exec_stop(cid, kill_only=(act == "colabstop"))
                return

        if data.startswith("cb:log_idx:"):
            raw_idx = data.split(":", 2)[2]
            if raw_idx.isdigit():
                self.answer_cb(cb_id)
                self.send(cid, self.build_log_html(25, log_idx=int(raw_idx)), reply_markup=kb_log())
                return

        if data == "cb:status_refresh":
            with self._lock:
                entry = self._live_status.get(cid)
                is_auto = bool(entry and entry["message_id"] == mid)
            self.answer_cb(cb_id, "Memperbarui status...")
            html_txt = self.build_status_html(force_colab=True, auto_on=is_auto)
            ok, retry_after = self.edit(cid, mid, html_txt, reply_markup=kb_status(auto_on=is_auto, interval_s=self.auto_refresh_interval))
            if is_auto:
                with self._lock:
                    cur = self._live_status.get(cid)
                    if cur and cur["message_id"] == mid:
                        cur["last_edit"] = time.time()
                        if ok:
                            cur["last_text"] = html_txt
                        if retry_after > 0:
                            cur["backoff_until"] = time.time() + retry_after + 2
        elif data == "cb:auto_toggle":
            now = time.time()
            with self._lock:
                entry = self._live_status.get(cid)
                turning_off = bool(entry and entry["message_id"] == mid)
                if turning_off:
                    self._live_status.pop(cid, None)
                else:
                    self._live_status[cid] = {
                        "message_id": mid,
                        "expires_at": now + AUTO_REFRESH_MAX_SEC,
                        "last_edit": now,
                        "last_text": "",
                        "backoff_until": 0.0,
                    }
            if turning_off:
                self.answer_cb(cb_id, "Auto-refresh dimatikan")
                html_txt = self.build_status_html(force_colab=False, auto_on=False)
                self.edit(cid, mid, html_txt, reply_markup=kb_status(auto_on=False, interval_s=self.auto_refresh_interval))
            else:
                self.answer_cb(cb_id, f"Auto-refresh ON tiap {self.auto_refresh_interval} detik")
                html_txt = self.build_status_html(force_colab=False, auto_on=True)
                ok, retry_after = self.edit(cid, mid, html_txt, reply_markup=kb_status(auto_on=True, interval_s=self.auto_refresh_interval))
                with self._lock:
                    cur = self._live_status.get(cid)
                    if cur and cur["message_id"] == mid:
                        if ok:
                            cur["last_text"] = html_txt
                        if retry_after > 0:
                            cur["backoff_until"] = time.time() + retry_after + 2
        elif data == "cb:status":
            self.answer_cb(cb_id)
            self.send(cid, self.build_status_html(), reply_markup=kb_status())
        elif data == "cb:health_refresh":
            self.answer_cb(cb_id, "Memperbarui health...")
            self.edit(cid, mid, build_health_html(), reply_markup=kb_health())
        elif data == "cb:health":
            self.answer_cb(cb_id)
            self.send(cid, build_health_html(), reply_markup=kb_health())
        elif data == "cb:list_force":
            self.answer_cb(cb_id, "Memuat ulang Drive...")
            txt, _ = self.get_series_list(force=True)
            self.edit(cid, mid, _format_series_html(txt), reply_markup=kb_list(txt))
        elif data == "cb:list":
            self.answer_cb(cb_id)
            txt, _ = self.get_series_list(force=False)
            self.send(cid, _format_series_html(txt), reply_markup=kb_list(txt))
        elif data == "cb:log_20":
            self.answer_cb(cb_id)
            self.send(cid, self.build_log_html(20), reply_markup=kb_log())
        elif data == "cb:log_40":
            self.answer_cb(cb_id)
            self.send(cid, self.build_log_html(40), reply_markup=kb_log())
        elif data == "cb:auth:open":
            self.answer_cb(cb_id)
            self.send(cid, build_auth_status_html(), reply_markup=kb_auth())
        elif data == "cb:auth:refresh":
            self.answer_cb(cb_id, "Mengecek auth...")
            self.edit(cid, mid, build_auth_status_html(), reply_markup=kb_auth())
        elif data == "cb:auth:help":
            self.answer_cb(cb_id)
            self.send(cid, build_auth_help_html(), reply_markup=kb_auth())
        elif data == "cb:auth:colab":
            self.answer_cb(cb_id, "Membuat link OAuth...")
            self._start_colab_auth_cmd(cid)
        elif data.startswith("cb:cs:ask:"):
            parts = data.split(":")
            if len(parts) != 5 or not parts[4].isdigit():
                self.answer_cb(cb_id, "Tombol tidak valid.")
                return
            tok, idx = parts[3], int(parts[4])
            cand = self._get_community_candidate(tok, idx)
            if not cand:
                self.answer_cb(cb_id, "Hasil sudah kedaluwarsa. Cari ulang.")
                return
            self.answer_cb(cb_id)
            _local_url, public_url, _auth = _get_vault_urls()
            sid = str(cand.get("id") or "")
            title = str(cand.get("title") or cand.get("titleOrig") or sid)
            ep = cand.get("episodeCount") or 0
            st = str(cand.get("vaultStatus") or "none")
            st_lbl = str(cand.get("vaultStatusLabel") or "")
            if st in ("drive_done", "drive_progress", "drive_waiting", "queued"):
                self.send(
                    cid,
                    f"<b>{esc(title)}</b> sudah berstatus: <b>{esc(st_lbl or st)}</b>.\nTidak diantrekan ulang.",
                    reply_markup={"inline_keyboard": [[{"text": "Buka di Vault", "url": f"{public_url}/?detail={sid}"}]]},
                )
                return
            ep_txt = f" ({ep} ep, 1080p)" if ep else " (1080p)"
            self.send(
                cid,
                f"<b>Konfirmasi Download</b>\nYakin download <b>{esc(title)}</b>{ep_txt} ke Google Drive?",
                reply_markup={"inline_keyboard": [[
                    {"text": "Ya, Download", "callback_data": f"cb:cs:go:{tok}:{idx}"},
                    {"text": "Batal", "callback_data": f"cb:cs:no:{tok}:{idx}"},
                ]]},
            )
        elif data.startswith("cb:cs:go:"):
            parts = data.split(":")
            if len(parts) != 5 or not parts[4].isdigit():
                self.answer_cb(cb_id, "Tombol tidak valid.")
                return
            tok, idx = parts[3], int(parts[4])
            cand = self._get_community_candidate(tok, idx)
            if not cand:
                self.answer_cb(cb_id, "Hasil sudah kedaluwarsa.")
                return
            self.answer_cb(cb_id, "Mengantrekan unduhan...")
            sid = str(cand.get("id") or "")
            title = str(cand.get("title") or cand.get("titleOrig") or sid)
            auto_run = False
            try:
                sc_st, st_body = self._vault_api("GET", "/api/status", timeout=10)
                if sc_st == 200:
                    auto_run = bool(st_body.get("subaAutoRun", False))
            except Exception:
                auto_run = False
            try:
                sc_dl, dl_body = self._vault_api(
                    "POST",
                    "/api/download",
                    {"seriesId": sid, "quality": "1080p", "sendToSuba": True, "autoRunSuba": auto_run},
                    timeout=20,
                )
                if sc_dl in (200, 201, 202):
                    run_note = " (auto-run Suba ON)" if auto_run else ""
                    self.edit(cid, mid, f"<b>Berhasil masuk antrean!</b>\n{esc(title)} (1080p -> Drive WAITING{run_note})")
                else:
                    self.edit(cid, mid, f"<b>Gagal antre download:</b> {esc(dl_body.get('error') or f'HTTP {sc_dl}')}")
            except Exception as exc:
                self.edit(cid, mid, f"<b>Gagal antre download:</b> {esc(mask_secrets(str(exc), self.token))}")
        elif data.startswith("cb:cs:no:"):
            self.answer_cb(cb_id, "Dibatalkan.")
            self.edit(cid, mid, "<i>Download dibatalkan.</i>")
        else:
            self.answer_cb(cb_id)

    def _start_colab_auth_cmd(self, chat_id):
        try:
            flow, auth_url = start_colab_oauth_flow()
        except Exception as exc:
            self.send(chat_id, f"<b>Gagal memulai OAuth Colab</b>\n<code>{esc(exc)}</code>")
            return
        with self._lock:
            self._pending_auth[chat_id] = {"flow": flow, "expires_at": time.time() + AUTH_FLOW_TTL_SEC}
        self.send(
            chat_id,
            "<b>LOGIN ULANG COLAB CLI</b>\n\n"
            f"1. Buka link ini di browser:\n{esc(auth_url)}\n\n"
            "2. Approve akun Google lalu salin authorization code.\n"
            "3. Balas chat ini dengan kode tersebut (atau <code>/auth code &lt;KODE&gt;</code>).\n"
            "<i>Pesan kode akan otomatis dihapus. Berlaku 10 menit.</i>",
            html_mode=True,
        )

    def _finish_colab_auth_cmd(self, chat_id, code, message_id=None):
        self.delete_message(chat_id, message_id)
        with self._lock:
            entry = self._pending_auth.get(chat_id)
        if not entry or time.time() >= entry["expires_at"]:
            with self._lock:
                self._pending_auth.pop(chat_id, None)
            self.send(chat_id, "Tidak ada sesi login Colab aktif. Kirim <code>/auth colab</code> dulu.")
            return
        try:
            ok, msg = complete_colab_oauth_flow(entry["flow"], code)
        except Exception as exc:
            self.send(chat_id, f"<b>Login Colab gagal</b>\n<code>{esc(mask_secrets(exc, self.token))}</code>")
            return
        with self._lock:
            self._pending_auth.pop(chat_id, None)
            self._sessions_cache = (0.0, 0, "")
            self._usage_cache = (0.0, 0, "")
        if ok:
            self.send(
                chat_id,
                f"<b>Login Colab berhasil</b> ({esc(msg)})\nKedua antrean drama di Drive siap dijalankan.",
                reply_markup={"inline_keyboard": [[{"text": "Mulai Batch", "callback_data": "cb:rw:open"}, {"text": "Cek Auth", "callback_data": "cb:auth:open"}]]},
            )
        else:
            self.send(chat_id, f"<b>Token tersimpan, verifikasi gagal:</b> {esc(msg)}", reply_markup=kb_auth())

    def handle_command(self, chat_id, text, message_id=None):
        raw_text = text.strip()
        parts = raw_text.split()
        if not parts:
            return
        if not raw_text.startswith("/"):
            with self._lock:
                pend = self._pending_auth.get(chat_id)
            if pend and time.time() < pend["expires_at"]:
                self._finish_colab_auth_cmd(chat_id, raw_text, message_id=message_id)
                return
        cmd = parts[0].split("@", 1)[0].lower()
        args = parts[1:]

        if cmd in ("/start", "/help"):
            self.send(chat_id, build_help_html(), reply_markup=kb_help())
            return

        if cmd == "/status":
            self.send(chat_id, self.build_status_html(auto_on=False), reply_markup=kb_status(auto_on=False, interval_s=self.auto_refresh_interval))
            return

        if cmd == "/live":
            html_txt = self.build_status_html(force_colab=False, auto_on=True)
            mid = self.send(chat_id, html_txt, reply_markup=kb_status(auto_on=True, interval_s=self.auto_refresh_interval))
            if mid is not None:
                now = time.time()
                with self._lock:
                    self._live_status[chat_id] = {
                        "message_id": mid,
                        "expires_at": now + AUTO_REFRESH_MAX_SEC,
                        "last_edit": now,
                        "last_text": html_txt,
                        "backoff_until": 0.0,
                    }
            return

        if cmd == "/usage":
            rc_u, usage_out = self.get_colab_usage(force=True)
            summary = _compact_colab_usage(rc_u, usage_out)
            fq_line = _format_free_quota_html(parse_free_quota_from_colab_log())
            head = f"<b>COLAB USAGE</b>\n{summary}"
            if fq_line:
                head += f"\n{fq_line}"
            self.send(
                chat_id,
                f"{head}\n\n<pre>{esc(usage_out or '(kosong)')}</pre>",
                reply_markup=kb_status(),
            )
            return

        if cmd == "/log":
            n = 25
            log_idx = None
            if args and args[0].startswith("#") and args[0][1:].isdigit():
                log_idx = int(args[0][1:])
                if len(args) > 1 and args[1].isdigit():
                    n = max(5, min(80, int(args[1])))
            elif args and args[0].isdigit():
                n = max(5, min(80, int(args[0])))
            self.send(chat_id, self.build_log_html(n, log_idx=log_idx), reply_markup=kb_log())
            return

        if cmd == "/logs":
            items = list_run_logs(limit=10)
            if not items:
                self.send(chat_id, "<i>Tidak ada file log.</i>")
                return
            lines = ["<b>ARSIP LOG</b> • <code>/root/suba-logs</code>", ""]
            for i, (mtime, name, size, _path) in enumerate(items, 1):
                lines.append(f"{i}. <code>{esc(name)}</code>\n   {size / 1024.0:.1f} KB • {esc(fmt_wib(mtime, '%d %b %H:%M WIB'))}")
            lines.append("\n<i>Ketik</i> <code>/log #2</code> <i>atau tap nomor di bawah.</i>")
            self.send(chat_id, "\n".join(lines), reply_markup=kb_logs_list(len(items)))
            return

        if cmd == "/list":
            force = bool(args and args[0].lower() == "force")
            txt, _ = self.get_series_list(force=force)
            self.send(chat_id, _format_series_html(txt), reply_markup=kb_list(txt))
            return

        if cmd == "/runhelp":
            self.send(chat_id, build_run_help_html(), reply_markup=kb_help())
            return

        if cmd == "/runall":
            self._open_run_wizard(chat_id, default_run_draft(stage_preset="full", view="main"))
            return

        if cmd == "/runwaiting":
            self._open_run_wizard(chat_id, default_run_draft(stage_preset="full", view="main", target_mode="waiting"))
            return

        if cmd == "/merge":
            nums = []
            for a in args:
                for p in a.split(","):
                    p = p.strip()
                    if p.isdigit():
                        nums.append(p)
            if nums:
                txt_r, _ = self.get_series_list(force=False)
                rows = _parse_series_rows(txt_r)
                any_done = any(r[0] in set(nums) and r[1] == "DONE" for r in rows)
                self._open_run_wizard(
                    chat_id,
                    default_run_draft(stage_preset="merge_vid", series_nums=nums, include_done=any_done, view="main"),
                )
            else:
                self._open_run_wizard(chat_id, default_run_draft(stage_preset="merge_vid", view="series"))
            return

        if cmd == "/auth":
            if not args:
                self.send(chat_id, build_auth_status_html(), reply_markup=kb_auth())
                return
            sub = args[0].lower()
            if sub in ("help", "?"):
                self.send(chat_id, build_auth_help_html(), reply_markup=kb_auth())
                return
            if sub == "colab":
                self._start_colab_auth_cmd(chat_id)
                return
            if sub == "code":
                code_val = " ".join(args[1:]).strip()
                if not code_val:
                    self.send(chat_id, "Format: <code>/auth code &lt;KODE&gt;</code>")
                    return
                self._finish_colab_auth_cmd(chat_id, code_val, message_id=message_id)
                return
            if sub == "set":
                self.delete_message(chat_id, message_id)
                if len(args) < 3:
                    self.send(chat_id, "Format: <code>/auth set &lt;KEY&gt; &lt;VALUE&gt;</code>")
                    return
                key_name = args[1].strip().upper()
                val_str = raw_text.split(None, 3)[3].strip() if len(raw_text.split(None, 3)) >= 4 else ""
                if key_name not in CONFIGURABLE_ENV_KEYS:
                    self.send(chat_id, f"Key tidak diizinkan: <code>{esc(key_name)}</code>\nLihat <code>/auth help</code>.")
                    return
                targets = [VAULT_ENV_FILE]
                if key_name in ("GEMINI_API_KEYS", "CF_ACCOUNT_ID", "CF_API_TOKEN", "RCLONE_DRIVE_SUBPATH"):
                    targets.append(SUBA_ENV_FILE)
                updated = []
                for tf in targets:
                    if tf == VAULT_ENV_FILE or os.path.isdir(os.path.dirname(tf)):
                        update_env_key_in_file(tf, key_name, val_str)
                        updated.append(os.path.basename(tf))
                self.send(
                    chat_id,
                    f"<b>Env diperbarui:</b> <code>{esc(key_name)}</code>\n"
                    f"File: <code>{esc(', '.join(updated))}</code>\n"
                    "<i>Pesan asli dihapus untuk keamanan. Restart Vault bila mengubah HGDL_AUTH_TOKEN.</i>",
                    reply_markup=kb_auth(),
                )
                return
            if sub == "rclone":
                self.delete_message(chat_id, message_id)
                json_part = raw_text.split(None, 2)[2].strip() if len(raw_text.split(None, 2)) >= 3 else ""
                if not json_part:
                    self.send(chat_id, "Format: <code>/auth rclone &lt;JSON&gt;</code>")
                    return
                try:
                    ok, msg = update_rclone_token_json(json_part)
                except Exception as exc:
                    self.send(chat_id, f"<b>Gagal update rclone.conf</b>\n<code>{esc(mask_secrets(exc, self.token))}</code>")
                    return
                self.send(
                    chat_id,
                    f"<b>Token Drive diperbarui</b>\nStatus: {'OK' if ok else 'ERROR'} — {esc(msg)}",
                    reply_markup=kb_auth(),
                )
                return
            self.send(chat_id, build_auth_help_html(), reply_markup=kb_auth())
            return

        if cmd == "/health":
            self.send(chat_id, build_health_html(), reply_markup=kb_health())
            return

        if cmd == "/pull":
            rc, out = run_cmd(["git", "-C", SUBA_REPO, "pull", "--ff-only"], timeout=30)
            self.send(chat_id, f"<b>GIT PULL</b> (exit {rc})\n<pre>{esc(out or '(kosong)')}</pre>")
            return

        if cmd == "/run":
            if not args:
                self._open_run_wizard(chat_id, default_run_draft())
                return
            try:
                run_cmd_args = self._parse_run_args(args)
            except ValueError as exc:
                self.send(chat_id, f"<b>Argumen tidak valid</b>\n{esc(exc)}\n\nKirim <code>/runhelp</code> untuk contoh.")
                return
            self._launch_batch_cmd(chat_id, run_cmd_args)
            return

        if cmd == "/cari":
            query = raw_text[len("/cari"):].strip()
            if not query:
                self.send(
                    chat_id,
                    "<b>Cari Drama Komunitas</b>\n"
                    "Kirim/forward foto poster (+ caption opsional) langsung ke bot, atau ketik:\n"
                    "<code>/cari judul Indonesia atau sinopsis</code>",
                )
                return
            t = threading.Thread(target=self._handle_community_search, args=(chat_id, [], query), daemon=True)
            t.start()
            return

        if cmd == "/stop":
            if args and args[0].lower() == "confirm":
                if not self._consume_confirm(chat_id, "stop"):
                    self.send(chat_id, "Konfirmasi kedaluwarsa. Kirim <code>/stop</code> lagi.")
                    return
                self._exec_stop(chat_id, kill_only=False)
                return
            pids = find_active_batch_pids()
            self._set_confirm(chat_id, "stop")
            if pids:
                pid_txt = ", ".join(str(p[0]) for p in pids)
                self.send(
                    chat_id,
                    f"<b>Konfirmasi Stop</b>\nHentikan batch PID <code>{esc(pid_txt)}</code> dan matikan GPU Colab?\n\n"
                    "Tap tombol di bawah atau kirim <code>/stop confirm</code> <i>(60 detik)</i>",
                    reply_markup=kb_confirm("stop", "Ya, Stop Batch"),
                )
            else:
                self.send(
                    chat_id,
                    "<b>Konfirmasi Stop</b>\nTidak ada PID batch aktif. Tetap jalankan <code>suba stop</code>?\n\n"
                    "Tap tombol di bawah atau kirim <code>/stop confirm</code> <i>(60 detik)</i>",
                    reply_markup=kb_confirm("stop", "Ya, Jalankan"),
                )
            return

        if cmd == "/colabstop":
            if args and args[0].lower() == "confirm":
                if not self._consume_confirm(chat_id, "colabstop"):
                    self.send(chat_id, "Konfirmasi kedaluwarsa. Kirim <code>/colabstop</code> lagi.")
                    return
                self._exec_stop(chat_id, kill_only=True)
                return
            self._set_confirm(chat_id, "colabstop")
            self.send(
                chat_id,
                "<b>Konfirmasi Kill Switch GPU</b>\nMatikan sesi GPU Colab sekarang?\n\n"
                "Tap tombol di bawah atau kirim <code>/colabstop confirm</code> <i>(60 detik)</i>",
                reply_markup=kb_confirm("colabstop", "Ya, Matikan GPU"),
            )
            return

        self.send(chat_id, f"Perintah tidak dikenal: <code>{esc(cmd)}</code>\nKirim /help untuk daftar perintah.")

    def _watcher_loop(self):
        pids0 = find_active_batch_pids()
        info0 = parse_latest_log(tail_n=12)
        was_running = bool(pids0)
        last_series_key = None
        if info0 and info0["series_name"]:
            last_series_key = (info0["path"], info0["series_idx"], info0["series_name"])
        print(
            f"[watcher] init was_running={was_running} pids={[p[0] for p in pids0]} series={last_series_key}",
            flush=True,
        )
        stuck_alerted_key = None
        was_detached_gpu = False
        notified_done_log = None
        tick = 0
        while not self._stop_event.wait(self.watch_interval):
            tick += 1
            try:
                pids = find_active_batch_pids()
                is_running = bool(pids)
                info = parse_latest_log(tail_n=12)

                if (is_running and tick % 3 == 0) or (not is_running and tick % 20 == 0):
                    try:
                        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                            ex.submit(self.get_colab_sessions, True)
                            ex.submit(self.get_colab_usage, True)
                    except Exception:
                        pass

                if not is_running and tick % 20 == 0 and os.path.isfile(COLAB_LOG_FILE):
                    try:
                        if os.path.getsize(COLAB_LOG_FILE) > COLAB_LOG_MAX_BYTES:
                            rot = COLAB_LOG_FILE + ".1"
                            os.replace(COLAB_LOG_FILE, rot)
                            os.chmod(rot, 0o600)
                            print("[watcher] rotated colab.log (>5 MB)", flush=True)
                    except OSError:
                        pass

                if is_running and info and info["series_name"]:
                    cur_key = (info["path"], info["series_idx"], info["series_name"])
                    if cur_key != last_series_key:
                        if was_running:
                            idx = f"[{info['series_idx']}] " if info["series_idx"] else ""
                            self.broadcast(
                                f"<b>SERIES DIMULAI</b>\n{esc(idx + _short_series_name(info['series_name'], 36))}",
                                reply_markup={"inline_keyboard": [[{"text": "Lihat Status", "callback_data": "cb:status"}]]},
                            )
                        last_series_key = cur_key

                if _should_alert_stuck(info, pids, self.stuck_alert_sec):
                    cur_stuck_key = (info["path"], int(info["mtime"]))
                    if cur_stuck_key != stuck_alerted_key:
                        idle_m = int(info["idle_sec"] // 60)
                        s_lbl = _short_series_name(info["series_name"] or "-", 32)
                        stg_lbl = info["stage"] or "-"
                        tail5 = [mask_secrets(l, self.token) for l in info["tail_lines"][-5:]]
                        head = (
                            f"<b>PERINGATAN: LOG DIAM &gt;{idle_m}m</b>\n"
                            f"<b>Series:</b> {esc(s_lbl)} • <code>{esc(stg_lbl)}</code>\n"
                            f"<b>Update terakhir:</b> {esc(info['mtime_str'])}"
                        )
                        body = _trim_pre_lines(tail5, len(head))
                        self.broadcast(f"{head}\n\n<pre>{body}</pre>", reply_markup=kb_stuck_alert())
                        stuck_alerted_key = cur_stuck_key
                else:
                    stuck_alerted_key = None

                if is_running:
                    was_detached_gpu = False
                elif info and not info["batch_done"] and info["path"] != notified_done_log and tick % 4 == 0:
                    rc_c, col_out = self.get_colab_sessions(force=True)
                    gpu_now = bool(rc_c == 0 and COLAB_LINE_RE.search(col_out or ""))
                    if was_detached_gpu and not gpu_now:
                        info_fin = parse_latest_log(tail_n=12)
                        enrich_outcomes_with_drive_urls(info_fin)
                        if info_fin and info_fin.get("batch_done"):
                            msg_head, reply_kb = build_batch_done_notification(info_fin, rc_c, col_out, token=self.token)
                            self.broadcast(msg_head, reply_markup=reply_kb)
                            notified_done_log = info_fin["path"]
                    was_detached_gpu = gpu_now

                if was_running and not is_running:
                    time.sleep(3)
                    info_fin = parse_latest_log(tail_n=12)
                    enrich_outcomes_with_drive_urls(info_fin)
                    rc_col, col_out = self.get_colab_sessions(force=True)
                    msg_head, reply_kb = build_batch_done_notification(info_fin, rc_col, col_out, token=self.token)
                    self.broadcast(msg_head, reply_markup=reply_kb)
                    if info_fin:
                        notified_done_log = info_fin["path"]
                    last_series_key = None

                # Auto-refresh active /live status messages (rate-limit safe)
                now = time.time()
                with self._lock:
                    live_items = list(self._live_status.items())
                for cid, entry in live_items:
                    if now < entry.get("backoff_until", 0.0):
                        continue
                    if (now - entry.get("last_edit", 0.0)) < self.auto_refresh_interval:
                        continue
                    mid = entry["message_id"]
                    if now >= entry.get("expires_at", 0.0) or not is_running:
                        final_html = self.build_status_html(force_colab=True, auto_on=False)
                        self.edit(cid, mid, final_html, reply_markup=kb_status(auto_on=False, interval_s=self.auto_refresh_interval))
                        with self._lock:
                            cur = self._live_status.get(cid)
                            if cur and cur["message_id"] == mid:
                                self._live_status.pop(cid, None)
                        continue
                    html_txt = self.build_status_html(force_colab=False, auto_on=True)
                    if html_txt != entry.get("last_text", ""):
                        ok, retry_after = self.edit(cid, mid, html_txt, reply_markup=kb_status(auto_on=True, interval_s=self.auto_refresh_interval))
                        with self._lock:
                            cur = self._live_status.get(cid)
                            if cur and cur["message_id"] == mid:
                                cur["last_edit"] = now
                                if ok:
                                    cur["last_text"] = html_txt
                                if retry_after > 0:
                                    cur["backoff_until"] = now + retry_after + 2
                    else:
                        with self._lock:
                            cur = self._live_status.get(cid)
                            if cur and cur["message_id"] == mid:
                                cur["last_edit"] = now

                was_running = is_running
            except Exception as exc:
                print(f"[watcher] err: {mask_secrets(exc, self.token)}", flush=True)

    def run(self):
        try:
            self._tg("setMyCommands", {"commands": [
                {"command": "status", "description": "Progres batch & GPU"},
                {"command": "cari", "description": "Cari drama dari post/poster komunitas"},
                {"command": "list", "description": "Daftar series Drive"},
                {"command": "run", "description": "Mulai batch baru"},
                {"command": "merge", "description": "Merge MKV saja"},
                {"command": "log", "description": "Lihat log terbaru"},
                {"command": "stop", "description": "Stop batch & GPU"},
                {"command": "auth", "description": "Kelola login Colab, Drive & API keys"},
                {"command": "health", "description": "Cek kondisi server"},
                {"command": "help", "description": "Panduan singkat"},
            ]}, timeout=15)
            print("[bot] setMyCommands: OK", flush=True)
        except Exception as exc:
            print(f"[bot] setMyCommands err: {mask_secrets(exc, self.token)}", flush=True)

        t = threading.Thread(target=self._watcher_loop, daemon=True)
        t.start()
        print(f"[bot] started | allowed_chats={sorted(self.allowed_chats)} | poll={self.poll_timeout}s", flush=True)
        try:
            self.broadcast(f"<b>Bot diperbarui & aktif</b>\n\n{self.build_status_html()}", reply_markup=kb_status())
        except Exception as exc:
            print(f"[bot] startup notify err: {mask_secrets(exc, self.token)}", flush=True)

        while not self._stop_event.is_set():
            try:
                payload = {
                    "timeout": self.poll_timeout,
                    "allowed_updates": ["message", "callback_query"],
                }
                if self._offset is not None:
                    payload["offset"] = self._offset
                updates = self._tg("getUpdates", payload, timeout=self.poll_timeout + 15)
                for upd in updates or []:
                    self._offset = upd["update_id"] + 1
                    cb = upd.get("callback_query")
                    if cb:
                        try:
                            self.handle_callback(cb)
                        except Exception as exc:
                            print(f"[bot] cb err: {mask_secrets(exc, self.token)}", flush=True)
                        continue
                    msg = upd.get("message") or {}
                    chat = msg.get("chat") or {}
                    cid = chat.get("id")
                    if cid is None:
                        continue
                    file_id, caption, mgid, _is_doc = extract_media_from_message(msg)
                    text = msg.get("text") or ""
                    if not text and not file_id:
                        continue
                    if cid not in self.allowed_chats:
                        print(f"[bot] ignored unauthorized chat_id={cid}", flush=True)
                        continue
                    try:
                        if file_id:
                            cap = caption
                            if cap.startswith("/cari"):
                                cap = cap[len("/cari"):].strip()
                            elif cap.startswith("/"):
                                continue
                            if mgid:
                                self._enqueue_media_group(cid, mgid, file_id, cap)
                            else:
                                t = threading.Thread(
                                    target=self._handle_community_search,
                                    args=(cid, [file_id], cap),
                                    daemon=True,
                                )
                                t.start()
                        else:
                            self.handle_command(cid, text, message_id=msg.get("message_id"))
                    except Exception as exc:
                        print(f"[bot] cmd err: {mask_secrets(exc, self.token)}", flush=True)
                        self.send(cid, f"Error memproses perintah: <code>{esc(type(exc).__name__)}: {esc(exc)}</code>")
            except KeyboardInterrupt:
                break
            except Exception as exc:
                print(f"[bot] poll err: {mask_secrets(exc, self.token)}", flush=True)
                time.sleep(5)
        self._stop_event.set()


def cmd_get_chat_id(token):
    if not token:
        print("ERROR: TELEGRAM_BOT_TOKEN kosong di /root/suba-bot/.env", file=sys.stderr)
        return 1
    url = f"https://api.telegram.org/bot{token}/getUpdates"
    resp = requests.get(url, params={"timeout": 5}, timeout=15)
    data = resp.json()
    if not data.get("ok"):
        print(f"ERROR: {mask_secrets(data.get('description'), token)}", file=sys.stderr)
        return 1
    results = data.get("result") or []
    if not results:
        print("Belum ada pesan masuk. Kirim /start atau halo ke bot kamu di Telegram, lalu jalankan ulang perintah ini.")
        return 0
    seen = set()
    for upd in results:
        msg = upd.get("message") or upd.get("edited_message") or {}
        chat = msg.get("chat") or {}
        cid = chat.get("id")
        if cid is None or cid in seen:
            continue
        seen.add(cid)
        user = msg.get("from") or {}
        uname = user.get("username") or "-"
        fname = user.get("first_name") or "-"
        txt = (msg.get("text") or "").replace("\n", " ")[:60]
        print(f"chat_id={cid} | name={fname} | username=@{uname} | text={txt}")
    return 0


def cmd_self_test():
    fake_tok = "123456:ABCDEFGHijklmnopqrstuvwxyz_1234567890"
    masked = mask_secrets(f"Bearer abcdefghijklmnop AIzaSyABCDEFGHIJKLMNOPQRSTUV hf_abcdefghijklmno bot{fake_tok}", fake_tok)
    assert "abcdefghijklmnop" not in masked
    assert "AIzaSy" not in masked
    assert "hf_abcdefghijklmno" not in masked
    assert "ABCDEFGHijklmnopqrstuvwxyz" not in masked
    print("mask_secrets: OK")

    bot = SubaTelegramBot("dummy", [1])
    print("--- status_html ---")
    print(bot.build_status_html())
    print("--- health_html ---")
    print(build_health_html())
    return 0


def main():
    env = load_env()
    if "--self-test" in sys.argv:
        return cmd_self_test()
    token = env.get("TELEGRAM_BOT_TOKEN", "").strip()
    if "--get-chat-id" in sys.argv:
        return cmd_get_chat_id(token)

    chat_raw = env.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_raw:
        print("ERROR: TELEGRAM_BOT_TOKEN dan TELEGRAM_CHAT_ID wajib diisi di /root/suba-bot/.env", file=sys.stderr)
        return 1
    try:
        allowed = [int(x.strip()) for x in chat_raw.split(",") if x.strip()]
    except ValueError:
        print("ERROR: TELEGRAM_CHAT_ID harus berupa angka (pisah koma jika lebih dari 1).", file=sys.stderr)
        return 1
    if not allowed:
        print("ERROR: TELEGRAM_CHAT_ID kosong.", file=sys.stderr)
        return 1

    lock_fd = open(LOCK_FILE, "w")
    if fcntl is not None:
        try:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("ERROR: suba-bot sudah berjalan (lock aktif di /tmp/suba-bot.lock).", file=sys.stderr)
            return 1
    lock_fd.write(str(os.getpid()) + "\n")
    lock_fd.flush()

    poll_timeout = env.get("POLL_TIMEOUT", "25")
    watch_interval = env.get("WATCH_INTERVAL", "15")
    auto_refresh_interval = env.get("AUTO_REFRESH_INTERVAL", "30")
    stuck_alert_sec = env.get("STUCK_ALERT_SEC", str(STUCK_ALERT_SEC))
    bot = SubaTelegramBot(
        token,
        allowed,
        poll_timeout=poll_timeout,
        watch_interval=watch_interval,
        auto_refresh_interval=auto_refresh_interval,
        stuck_alert_sec=stuck_alert_sec,
    )
    bot.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
