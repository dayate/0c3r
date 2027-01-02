from collections import deque
import argparse
import configparser
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(REPO_DIR, "notebook", "src")
SHARED_DIR = os.path.join(SRC_DIR, "shared")

API_SECRET_KEYS = (
    ("GEMINI_API_KEY", "GEMINI_API_KEYS")
    + tuple(f"GEMINI_API_KEY_{i}" for i in range(1, 11))
    + ("CF_ACCOUNT_ID", "CF_API_TOKEN", "TIPROUTER_API_KEY", "HF_TOKEN")
)

DEFAULT_SESSION = "suba-batch"
DEFAULT_GPU = "T4"
DEFAULT_BRANCH = "main"
DEFAULT_REPO_URL = "https://github.com/dayate/0c3r.git"
DEFAULT_RCLONE_REMOTE = "gdrive"
DEFAULT_RCLONE_SUBPATH = "duanju"
DEFAULT_REMOTE_SECRETS = "/content/.suba_secrets.env"
DEFAULT_REMOTE_RCLONE = "/tmp/.suba_rclone.conf"
DEFAULT_MOUNT_POINT = "/content/drive/MyDrive/duanju"


def _strip_quotes(val):
    v = str(val or "").strip()
    if len(v) >= 2 and ((v[0] == v[-1] == '"') or (v[0] == v[-1] == "'")):
        return v[1:-1]
    return v


def load_env_file(path):
    """Parse KEY=VALUE pairs from an env file without mutating os.environ."""
    data = {}
    if not path or not os.path.isfile(path):
        return data
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            key = k.strip()
            val = _strip_quotes(v)
            if key and val:
                data[key] = val
    return data


def load_merged_env(env_file=".env.colab", *, no_env_file=False):
    """Load .env.colab and overlay non-empty local shell environment overrides."""
    skip_file = bool(no_env_file) or not env_file or os.environ.get("SUBA_NO_ENV_FILE") == "1"
    merged = {}
    if not skip_file:
        path = env_file if os.path.isabs(env_file) else os.path.join(REPO_DIR, env_file)
        merged = load_env_file(path)
    for k, v in os.environ.items():
        if str(v or "").strip():
            merged[k] = str(v).strip()
    return merged


def extract_api_secrets(env_map):
    """Return only Suba pipeline API secret keys with non-empty values."""
    out = {}
    for k in API_SECRET_KEYS:
        v = str((env_map or {}).get(k) or "").strip()
        if v:
            out[k] = v
    return out


def find_rclone_config(env_map=None, *, isolated_home=None):
    """Locate local rclone.conf from env override, isolated_home, or OS standard config directories."""
    env_map = env_map or {}
    cands = []
    for key in ("RCLONE_CONFIG_PATH", "RCLONE_CONFIG"):
        val = str(env_map.get(key) or os.environ.get(key) or "").strip()
        if val:
            cands.append(os.path.expanduser(val))
    iso = str(isolated_home or env_map.get("SUBA_ISOLATED_HOME") or os.environ.get("SUBA_ISOLATED_HOME") or "").strip()
    if iso:
        cands.append(os.path.join(iso, "rclone.conf"))
        cands.append(os.path.join(iso, ".config", "rclone", "rclone.conf"))
        for p in cands:
            if p and os.path.isfile(p):
                return p
        return ""
    appdata = os.environ.get("APPDATA")
    if appdata:
        cands.append(os.path.join(appdata, "rclone", "rclone.conf"))
    cands.append(os.path.join(os.path.expanduser("~"), ".config", "rclone", "rclone.conf"))
    for p in cands:
        if p and os.path.isfile(p):
            return p
    return ""


def check_rclone_remote_exists(conf_path, remote_name):
    """Return True if [<remote_name>] section exists in rclone.conf."""
    if not conf_path or not os.path.isfile(conf_path) or not remote_name:
        return False
    want = f"[{str(remote_name).strip()}]"
    try:
        with open(conf_path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.strip() == want:
                    return True
    except OSError:
        return False
    return False


def extract_rclone_oauth_creds(conf_path, remote_name):
    """Extract Google Drive OAuth2 credentials from a local rclone.conf section."""
    if not conf_path or not os.path.isfile(conf_path):
        raise FileNotFoundError(f"rclone.conf tidak ditemukan: {conf_path}")
    cp = configparser.ConfigParser()
    cp.read(conf_path, encoding="utf-8")
    sec_name = str(remote_name).strip()
    if sec_name not in cp:
        raise RuntimeError(f"Remote [{sec_name}] tidak ditemukan di {conf_path}")
    sec = cp[sec_name]
    tok_raw = sec.get("token", "")
    tok = json.loads(tok_raw) if tok_raw else {}
    creds = {
        "GDRIVE_CLIENT_ID": str(sec.get("client_id", "")).strip(),
        "GDRIVE_CLIENT_SECRET": str(sec.get("client_secret", "")).strip(),
        "GDRIVE_REFRESH_TOKEN": str(tok.get("refresh_token", "")).strip(),
    }
    missing = [k for k, v in creds.items() if not v]
    if missing:
        raise RuntimeError(
            f"OAuth credentials di remote [{sec_name}] belum lengkap ({', '.join(missing)}). "
            f"Jalankan ulang: rclone config reconnect {sec_name}:"
        )
    return creds


def resolve_drive_mode(requested_mode, rclone_conf, remote_name):
    """Resolve effective Drive backend ('rclone' or 'drivemount')."""
    mode = str(requested_mode or "auto").strip().lower()
    has_rc = check_rclone_remote_exists(rclone_conf, remote_name)
    if mode == "rclone":
        if not has_rc:
            raise RuntimeError(
                f"Mode Drive 'rclone' diminta, tapi remote [{remote_name}] tidak ditemukan di "
                f"{rclone_conf or 'rclone.conf'}. Jalankan: python colab_batch.py setup-rclone"
            )
        return "rclone"
    if mode == "drivemount":
        return "drivemount"
    if mode == "auto":
        return "rclone" if has_rc else "drivemount"
    raise ValueError(f"drive-mode tidak valid: {mode}")


def find_colab_executable():
    """Find installed google-colab-cli executable."""
    found = shutil.which("colab")
    if found:
        return found
    for cand in (
        os.path.join(os.path.expanduser("~"), ".local", "bin", "colab.exe"),
        os.path.join(os.path.expanduser("~"), ".local", "bin", "colab"),
    ):
        if os.path.isfile(cand):
            return cand
    raise RuntimeError(
        "colab CLI tidak ditemukan. Install dengan: uv tool install google-colab-cli"
    )


_PROG_PAYLOAD_RE = re.compile(
    r"^\s*(\[[^\]]+\]|\S+)\s+\S+\s+(\d+)%\s+(\d+)/(\d+)(?:\s*\|\s*(.*))?$"
)
_SERIES_HEADER_RE = re.compile(r"^\[(\d+/\d+)\]\s+Series:\s*(.+)$")
_KALIBRASI_TITLE_RE = re.compile(r"^\[kalibrasi\]\s+Judul:\s*([^|]+?)\s*\|")
_LIVE_STAGE_RE = re.compile(r"^\s*->\s*stage:\s*(\S+)\s*$")


def _try_import_rich():
    """Lazily import rich components; return None if unavailable or disabled."""
    if os.environ.get("SUBA_NO_RICH") == "1":
        return None
    try:
        from rich import box
        from rich.console import Console
        from rich.markup import escape as rich_escape
        from rich.panel import Panel
        from rich.progress import (
            BarColumn,
            Progress,
            SpinnerColumn,
            TaskProgressColumn,
            TextColumn,
        )
        from rich.table import Table
    except Exception:
        return None
    return {
        "box": box,
        "Console": Console,
        "escape": rich_escape,
        "Panel": Panel,
        "Progress": Progress,
        "SpinnerColumn": SpinnerColumn,
        "TextColumn": TextColumn,
        "BarColumn": BarColumn,
        "TaskProgressColumn": TaskProgressColumn,
        "Table": Table,
    }


def _open_log_handle(log_file):
    """Open log file path in append UTF-8 mode (0600 on new file) or return (handle, owned)."""
    if not log_file:
        return None, False
    if hasattr(log_file, "write"):
        return log_file, False
    path = str(log_file)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    is_new = not os.path.exists(path)
    fh = open(path, "a", encoding="utf-8", errors="replace")
    if is_new:
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    return fh, True


class _CliStreamRenderer:
    """Render remote @@SUBA_PROG@@ ticks as a live single-line TTY/Rich bar and mirror clean text to log_file."""

    PROG_PREFIX = "@@SUBA_PROG@@"
    PROG_CLEAR = "@@SUBA_PROG_CLEAR@@"

    def __init__(
        self,
        stream=None,
        is_tty=None,
        verbose=False,
        use_rich=None,
        log_file=None,
        log_milestone_interval_s=15.0,
    ):
        self.stream = sys.stdout if stream is None else stream
        if is_tty is None:
            try:
                is_tty = bool(self.stream.isatty())
            except Exception:
                is_tty = False
        self.is_tty = bool(is_tty)
        self.verbose = bool(verbose)
        self._live_len = 0
        self._drop_next_blank = False
        self._log_milestone_iv = float(log_milestone_interval_s or 15.0)
        self._log_fh, self._owns_log_fh = _open_log_handle(log_file)
        self._cur_series_idx = None
        self._cur_series_name = None
        self._prog_log_state = {}

        self._rich = None
        self._console = None
        self._progress = None
        self._task_id = None
        self._task_desc = None

        want_rich = (
            bool(use_rich)
            if use_rich is not None
            else (stream is None and self.is_tty and not self.verbose)
        )
        if want_rich:
            rich_mod = _try_import_rich()
            if rich_mod is not None:
                self._rich = rich_mod
                self._console = rich_mod["Console"](
                    file=self.stream,
                    highlight=False,
                    soft_wrap=True,
                )

    def _is_colab_update_banner(self, line):
        s = line.strip()
        if (
            "A new version of Colab CLI is available" in s
            or "Run 'colab update' to update" in s
            or "enable_update_check" in s
            or "uv tool upgrade google-colab-cli" in s
            or "pip install --upgrade google-colab-cli" in s
        ):
            self._drop_next_blank = True
            return True
        if self._drop_next_blank and not s:
            self._drop_next_blank = False
            return True
        self._drop_next_blank = False
        return False

    def _write_log(self, line):
        if self._log_fh is None:
            return
        try:
            self._log_fh.write(str(line).rstrip("\r\n") + "\n")
            self._log_fh.flush()
        except OSError:
            pass

    def _track_series(self, line):
        s = line.strip()
        m_ser = _SERIES_HEADER_RE.match(s)
        if m_ser:
            self._cur_series_idx = m_ser.group(1)
            self._cur_series_name = m_ser.group(2).strip()
            return
        m_kal = _KALIBRASI_TITLE_RE.match(s)
        if m_kal and self._cur_series_idx:
            self._cur_series_name = m_kal.group(1).strip()

    def _maybe_log_stage(self, line):
        if self._log_fh is None:
            return
        m_stg = _LIVE_STAGE_RE.match(line)
        if not m_stg:
            return
        stg = m_stg.group(1)
        idx = self._cur_series_idx or "1/1"
        name = self._cur_series_name or ""
        self._write_log(f"[cli] [{idx}] {name} | stage={stg}")

    def _maybe_log_progress(self, desc, cur, tot, pct, detail, done=False):
        if self._log_fh is None:
            return
        now = time.monotonic()
        st = self._prog_log_state.setdefault(desc, {"t": 0.0, "n": -1, "milestone": -1})
        if not done and cur == st["n"]:
            return
        if not done:
            ms = pct // 25
            if ms <= st["milestone"] and (now - st["t"]) < self._log_milestone_iv:
                return
            st["milestone"] = max(st["milestone"], ms)
        st["t"] = now
        st["n"] = cur
        msg = f"[cli] {desc} {cur}/{tot} ({pct}%)"
        if detail and not done:
            msg += f" | {detail}"
        self._write_log(msg)

    def _rich_style_line(self, line):
        s = line.strip()
        if not s:
            return ""
        esc_line = self._rich["escape"](line)
        if set(s) == {"="} and len(s) >= 10:
            return f"[dim]{esc_line}[/dim]"
        if _SERIES_HEADER_RE.match(s):
            return f"[bold cyan]{esc_line}[/bold cyan]"
        if _LIVE_STAGE_RE.match(line) or "| stage=" in s:
            return f"[bold magenta]{esc_line}[/bold magenta]"
        if any(k in s for k in ("ERROR", "Traceback", "RuntimeError", "FAILED", "gagal:")):
            return f"[bold red]{esc_line}[/bold red]"
        if "PERINGATAN" in s or "WARN" in s:
            return f"[yellow]{esc_line}[/yellow]"
        if "[drive]" in s:
            return f"[cyan]{esc_line}[/cyan]"
        if "selesai:" in s or "[cli] Batch selesai." in s or "[merge-" in s:
            return f"[green]{esc_line}[/green]"
        if s.startswith(("[colab", "[cli-setup]", "[cli-secrets]", "[cli] Suba Batch CLI", "[cli] Stages:")):
            return f"[blue]{esc_line}[/blue]"
        return esc_line

    def _stop_rich_progress(self):
        if self._progress is not None:
            try:
                self._progress.stop()
            except Exception:
                pass
            self._progress = None
            self._task_id = None
            self._task_desc = None

    def _update_rich_progress(self, desc, cur, tot, pct, detail):
        r = self._rich
        if self._progress is None:
            self._progress = r["Progress"](
                r["SpinnerColumn"](style="cyan"),
                r["TextColumn"]("[bold cyan]{task.description:<10}[/bold cyan]"),
                r["BarColumn"](bar_width=24, complete_style="green", finished_style="bold green"),
                r["TaskProgressColumn"](),
                r["TextColumn"]("{task.completed}/{task.total}"),
                r["TextColumn"]("[dim]{task.fields[detail]}[/dim]"),
                console=self._console,
                transient=True,
                refresh_per_second=8,
            )
            self._progress.start()
        if self._task_id is None or self._task_desc != desc:
            if self._task_id is not None:
                self._progress.remove_task(self._task_id)
            self._task_id = self._progress.add_task(desc, total=max(1, tot), completed=cur, detail=detail)
            self._task_desc = desc
        else:
            self._progress.update(self._task_id, total=max(1, tot), completed=cur, detail=detail)

    def clear_live(self):
        if self._rich is not None:
            self._stop_rich_progress()
            return
        if self.is_tty and self._live_len > 0:
            self.stream.write("\r" + (" " * self._live_len) + "\r")
            self.stream.flush()
            self._live_len = 0

    def feed_line(self, raw_line):
        line = str(raw_line).rstrip("\r\n")
        if line.startswith(self.PROG_PREFIX):
            payload = line[len(self.PROG_PREFIX):]
            m = _PROG_PAYLOAD_RE.match(payload)
            if m:
                desc = m.group(1).strip()
                pct = int(m.group(2))
                cur = int(m.group(3))
                tot = int(m.group(4))
                detail = (m.group(5) or "").strip()
                self._maybe_log_progress(desc, cur, tot, pct, detail, done=(tot > 0 and cur >= tot))
                if self._rich is not None:
                    self._update_rich_progress(desc, cur, tot, pct, detail)
                    return
            if self.is_tty:
                try:
                    cols = shutil.get_terminal_size((100, 24)).columns
                except Exception:
                    cols = 100
                max_w = max(40, int(cols) - 1)
                if len(payload) > max_w:
                    payload = payload[: max_w - 3] + "..."
                pad = " " * max(0, self._live_len - len(payload))
                self.stream.write("\r" + payload + pad)
                self.stream.flush()
                self._live_len = len(payload)
            return
        if line.strip() == self.PROG_CLEAR:
            self.clear_live()
            return
        if not self.verbose and self._is_colab_update_banner(line):
            return
        self._track_series(line)
        self._maybe_log_stage(line)
        self._write_log(line)
        self.clear_live()
        if self._rich is not None:
            styled = self._rich_style_line(line)
            if styled:
                self._console.print(styled, markup=True)
            else:
                self._console.print("")
            return
        self.stream.write(line + "\n")
        self.stream.flush()

    def finish(self):
        self.clear_live()
        if self._owns_log_fh and self._log_fh is not None:
            try:
                self._log_fh.close()
            except OSError:
                pass
            self._log_fh = None


_AUTH_EXPIRED_MSG = (
    "Token OAuth colab-cli kedaluwarsa/belum login — kirim /auth colab di bot Telegram "
    "atau jalankan /root/suba-0c3r/.venv/bin/colab sessions di Altare."
)


def _is_colab_auth_prompt(text):
    low = str(text or "").lower()
    return ("to authorize colab-cli" in low) or ("enter the authorization code" in low)


def _is_fatal_colab_hang(text):
    low = str(text or "").lower()
    return any(tok in low for tok in (
        "runtimeerror: connection was lost",
        "runtimeerror: kernel dead before",
        "runtimeerror: kernel restarting before",
        "runtimeerror: kernel disconnected before",
    ))


class ColabCli:
    """Thin wrapper around the google-colab-cli executable."""

    def __init__(
        self,
        exe=None,
        verbose=False,
        use_rich=None,
        log_file=None,
        hang_grace_sec=5.0,
        isolated_home=None,
        extra_env=None,
    ):
        self.exe = exe or find_colab_executable()
        self.verbose = bool(verbose)
        self.use_rich = use_rich
        self.log_file = log_file
        self.hang_grace_sec = max(0.05, float(hang_grace_sec))
        self.isolated_home = str(isolated_home).strip() if isolated_home else None
        self.extra_env = dict(extra_env or {})

    def _run(self, args, input_text=None, capture=False, check=True, timeout=None):
        cmd = [self.exe] + list(args)
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8:replace"
        if self.isolated_home:
            cfg_home = os.path.join(self.isolated_home, ".config")
            data_home = os.path.join(self.isolated_home, ".local", "share")
            cache_home = os.path.join(self.isolated_home, ".cache")
            for d in (self.isolated_home, cfg_home, data_home, cache_home):
                os.makedirs(d, exist_ok=True)
            env["HOME"] = self.isolated_home
            env["XDG_CONFIG_HOME"] = cfg_home
            env["XDG_DATA_HOME"] = data_home
            env["XDG_CACHE_HOME"] = cache_home
            env["PYTHON_KEYRING_BACKEND"] = "keyrings.alt.file.PlaintextKeyring"
        else:
            env.setdefault("PYTHON_KEYRING_BACKEND", "keyrings.alt.file.PlaintextKeyring")
        for k, v in self.extra_env.items():
            if v is not None:
                env[str(k)] = str(v)
        if capture:
            try:
                run_kw = dict(
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    capture_output=True,
                    env=env,
                    timeout=timeout,
                )
                if input_text is None:
                    run_kw["stdin"] = subprocess.DEVNULL
                else:
                    run_kw["input"] = input_text
                res = subprocess.run(cmd, **run_kw)
            except subprocess.TimeoutExpired:
                if check:
                    raise RuntimeError(f"Perintah `{' '.join(cmd)}` timeout ({timeout}s)")
                return subprocess.CompletedProcess(cmd, 124, stdout="", stderr=f"timeout ({timeout}s)")
            combined = (res.stdout or "") + "\n" + (res.stderr or "")
            if check and _is_colab_auth_prompt(combined):
                raise RuntimeError(_AUTH_EXPIRED_MSG)
            if check and res.returncode != 0:
                err = (res.stderr or res.stdout or "").strip()
                raise RuntimeError(f"Perintah `{' '.join(cmd)}` gagal: {err}")
            return res

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE if input_text is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        if input_text is not None and proc.stdin is not None:
            try:
                proc.stdin.write(input_text)
                proc.stdin.close()
            except OSError:
                pass
        renderer = _CliStreamRenderer(
            verbose=self.verbose,
            use_rich=self.use_rich,
            log_file=self.log_file,
        )
        tail = deque(maxlen=25)
        killed_after_fatal = False
        hang_timer = None

        def _kill_if_hung():
            nonlocal killed_after_fatal
            if proc.poll() is not None:
                return
            killed_after_fatal = True
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except OSError:
                    pass
            except OSError:
                pass

        try:
            if proc.stdout is not None:
                for raw_line in proc.stdout:
                    tail.append(raw_line.rstrip("\r\n"))
                    renderer.feed_line(raw_line)
                    if hang_timer is None and _is_fatal_colab_hang(raw_line):
                        hang_timer = threading.Timer(self.hang_grace_sec, _kill_if_hung)
                        hang_timer.daemon = True
                        hang_timer.start()
            rc = proc.wait()
        finally:
            if hang_timer is not None:
                hang_timer.cancel()
            renderer.finish()
        if check and (rc != 0 or killed_after_fatal):
            joined = "\n".join(tail)
            if _is_colab_auth_prompt(joined):
                raise RuntimeError(_AUTH_EXPIRED_MSG)
            err = joined.strip() or f"exit code {rc}"
            raise RuntimeError(f"Perintah `{' '.join(cmd)}` gagal: {err}")
        return subprocess.CompletedProcess(cmd, rc)

    def sessions_output(self):
        return self._run(["sessions"], capture=True, check=False, timeout=30)

    def session_exists(self, session_name):
        res = self.sessions_output()
        txt = (res.stdout or "") + "\n" + (res.stderr or "")
        if _is_colab_auth_prompt(txt):
            raise RuntimeError(_AUTH_EXPIRED_MSG)
        return bool(re.search(rf"(?<![\w-]){re.escape(session_name)}(?![\w-])", txt))

    def ensure_session(self, session_name, gpu="T4", high_mem=False):
        if self.session_exists(session_name):
            print(f"[colab-cli] Reuse sesi aktif: {session_name}", flush=True)
            return False
        args = ["new", "-s", session_name]
        if gpu and str(gpu).upper() != "CPU":
            args.extend(["--gpu", str(gpu).upper()])
        if high_mem:
            args.append("--high-mem")
        print(f"[colab-cli] Membuat sesi baru: {session_name} (GPU={gpu})", flush=True)
        self._run(args)
        return True

    @staticmethod
    def _is_transient_err(msg):
        low = str(msg or "").lower()
        return any(tok in low for tok in (
            "read timed out", "readtimeout", "connectionerror",
            "connection reset", "connection was lost", "remote disconnected", "sslerror",
            "502", "503", "504",
        ))

    def upload(self, session_name, local_path, remote_path, retries=3):
        last_err = None
        for attempt in range(1, max(1, int(retries)) + 1):
            try:
                return self._run(["upload", "-s", session_name, local_path, remote_path])
            except RuntimeError as exc:
                last_err = exc
                if _is_colab_auth_prompt(exc) or "kedaluwarsa" in str(exc).lower() or attempt >= retries:
                    raise
                time.sleep(2.0 * attempt)
        raise last_err

    def exec_code(self, session_name, code, timeout=0, capture=False, retries=3):
        last_err = None
        for attempt in range(1, max(1, int(retries)) + 1):
            try:
                return self._run(
                    ["exec", "-s", session_name, "--timeout", str(timeout)],
                    input_text=code,
                    capture=capture,
                )
            except RuntimeError as exc:
                last_err = exc
                if (
                    _is_colab_auth_prompt(exc)
                    or "kedaluwarsa" in str(exc).lower()
                    or attempt >= retries
                    or (not capture and not self._is_transient_err(exc))
                ):
                    raise
                delay = 0.05 if self.hang_grace_sec < 1.0 else (3.0 * attempt)
                print(
                    f"[colab-cli] Koneksi kernel terputus (percobaan {attempt}/{retries}), "
                    f"mencoba ulang dalam {delay:.0f}s...",
                    flush=True,
                )
                time.sleep(delay)
        raise last_err

    def drivemount(self, session_name, path="/content/drive"):
        chk = self.exec_code(
            session_name,
            "import os; print('MOUNTED' if os.path.isdir('/content/drive/MyDrive') else 'NOT_MOUNTED')",
            timeout=30,
            capture=True,
        )
        if "MOUNTED" in (chk.stdout or ""):
            print("[colab-cli] Google Drive sudah ter-mount di sesi ini.", flush=True)
            return
        print(f"[colab-cli] Menjalankan colab drivemount ke {path}...", flush=True)
        self._run(["drivemount", "-s", session_name, path])

    def status(self, session_name):
        self._run(["sessions"], check=False, timeout=30)
        self._run(["status", "-s", session_name], check=False, timeout=30)

    def stop(self, session_name):
        print(f"[colab-cli] Menghentikan sesi: {session_name}", flush=True)
        self._run(["stop", "-s", session_name], check=False, timeout=30)


def _discover_local_series(duanju_root):
    if SRC_DIR not in sys.path:
        sys.path.insert(0, SRC_DIR)
    if SHARED_DIR not in sys.path:
        sys.path.insert(0, SHARED_DIR)
    from series_sync import discover_series
    in_root = os.path.join(duanju_root, "input")
    out_root = os.path.join(duanju_root, "output")
    if not os.path.isdir(in_root):
        raise RuntimeError(f"Folder input tidak ditemukan di {in_root}")
    return discover_series(in_root, out_root, kaggle_mode=False)


def _discover_remote_series_via_drive_api(rclone_conf, remote_name, subpath):
    """Discover series directly from Google Drive API v3 (for Linux/headless hosts)."""
    if SRC_DIR not in sys.path:
        sys.path.insert(0, SRC_DIR)
    if SHARED_DIR not in sys.path:
        sys.path.insert(0, SHARED_DIR)
    import colab_cli_runner
    from shared.gdrive_api import GDriveClient

    creds = extract_rclone_oauth_creds(rclone_conf, remote_name)
    client = GDriveClient(
        creds["GDRIVE_CLIENT_ID"],
        creds["GDRIVE_CLIENT_SECRET"],
        creds["GDRIVE_REFRESH_TOKEN"],
    )
    sub = str(subpath or DEFAULT_RCLONE_SUBPATH).strip("/")
    base_id = client.resolve_path(sub, create=False)
    if not base_id:
        raise RuntimeError(f"Folder Google Drive '{sub}' tidak ditemukan pada remote [{remote_name}].")
    raw_entries = colab_cli_runner._drive_discover_remote_series(client, base_id)
    return [
        {
            "key": e["name"],
            "name": e["name"],
            "status": e["in_status"],
            "total_eps": "-",
            "ocr_done": "-",
            "tr_done": "-",
            "render_done": "-",
            "merged_srt": None,
            "merged_video": None,
            "conflict": False,
            "remote": True,
        }
        for e in raw_entries
    ]


def print_series_table(duanju_root, env_map=None, rclone_remote=None, rclone_subpath=None):
    in_root = os.path.join(duanju_root, "input") if duanju_root else ""
    if in_root and os.path.isdir(in_root):
        entries = _discover_local_series(duanju_root)
        source_label = duanju_root
    else:
        env = env_map or {}
        remote = rclone_remote or env.get("RCLONE_REMOTE") or DEFAULT_RCLONE_REMOTE
        subpath = rclone_subpath or env.get("RCLONE_DRIVE_SUBPATH") or DEFAULT_RCLONE_SUBPATH
        rclone_conf = find_rclone_config(env)
        if not (rclone_conf and check_rclone_remote_exists(rclone_conf, remote)):
            raise RuntimeError(
                f"Folder input lokal tidak ditemukan di {in_root or duanju_root} dan remote [{remote}] "
                "belum terkonfigurasi. Jalankan `python colab_batch.py setup-rclone` atau atur --duanju-root."
            )
        entries = _discover_remote_series_via_drive_api(rclone_conf, remote, subpath)
        source_label = f"Google Drive ({remote}:{subpath})"
    if not entries:
        print(f"[list] Tidak ada series terdeteksi di {source_label}")
        return entries

    use_rich_tbl = bool(sys.stdout.isatty())
    rich_mod = _try_import_rich() if use_rich_tbl else None
    if rich_mod is not None:
        esc = rich_mod["escape"]
        tbl = rich_mod["Table"](
            title=f"Series di {source_label} ({len(entries)} total)",
            box=rich_mod["box"].ROUNDED,
            header_style="bold cyan",
            title_style="bold white",
        )
        tbl.add_column("#", justify="right", style="dim", no_wrap=True)
        tbl.add_column("Status", no_wrap=True)
        tbl.add_column("Series")
        tbl.add_column("Ep", justify="right")
        tbl.add_column("OCR", justify="right")
        tbl.add_column("TR", justify="right")
        tbl.add_column("Render", justify="right")
        tbl.add_column("SRT", justify="center")
        tbl.add_column("Video", justify="center")
        status_styles = {
            "ON-PROGRESS": "bold yellow",
            "WAITING": "cyan",
            "DONE": "green",
        }
        for idx, e in enumerate(entries, 1):
            st_raw = str(e["status"])
            st_style = status_styles.get(st_raw, "white")
            conf = " [bold red][KONFLIK][/bold red]" if e.get("conflict") else ""
            srt_lbl = "-" if e.get("merged_srt") is None else ("[green]Ya[/green]" if e["merged_srt"] else "-")
            vid_lbl = "-" if e.get("merged_video") is None else ("[green]Ya[/green]" if e["merged_video"] else "-")
            tbl.add_row(
                str(idx),
                f"[{st_style}]{esc(st_raw)}[/{st_style}]",
                f"{esc(e['name'])}{conf}",
                str(e["total_eps"]),
                str(e["ocr_done"]),
                str(e["tr_done"]),
                str(e["render_done"]),
                srt_lbl,
                vid_lbl,
            )
        rich_mod["Console"]().print(tbl)
        return entries

    print(f"\nSeries di {source_label} ({len(entries)} total):")
    headers = ("#", "Status", "Series", "Ep", "OCR", "TR", "Render", "SRT", "Video")
    rows = []
    for idx, e in enumerate(entries, 1):
        conf = " [KONFLIK]" if e.get("conflict") else ""
        srt_lbl = "-" if e.get("merged_srt") is None else ("Ya" if e["merged_srt"] else "-")
        vid_lbl = "-" if e.get("merged_video") is None else ("Ya" if e["merged_video"] else "-")
        rows.append((
            str(idx),
            str(e["status"]),
            f"{e['name']}{conf}",
            str(e["total_eps"]),
            str(e["ocr_done"]),
            str(e["tr_done"]),
            str(e["render_done"]),
            srt_lbl,
            vid_lbl,
        ))
    widths = [max([len(headers[i])] + [len(r[i]) for r in rows]) for i in range(len(headers))]
    right_cols = {0, 3, 4, 5, 6}
    fmt_row = lambda cols: " | ".join(
        cols[i].rjust(widths[i]) if i in right_cols else cols[i].ljust(widths[i])
        for i in range(len(headers))
    )
    print(fmt_row(headers))
    print("-+-".join("-" * w for w in widths))
    for r in rows:
        print(fmt_row(r))
    return entries


def pick_series_interactive(duanju_root, env_map=None, rclone_remote=None, rclone_subpath=None):
    entries = print_series_table(
        duanju_root,
        env_map=env_map,
        rclone_remote=rclone_remote,
        rclone_subpath=rclone_subpath,
    )
    valid = [e for e in entries if not e.get("conflict")]
    if not valid:
        raise RuntimeError("Tidak ada series valid yang bisa dipilih.")
    raw = input("\nPilih nomor series (mis. 1,3 | 'active' | 'waiting' | 'all') [active]: ").strip()
    if not raw or raw.lower() == "active":
        return "ALL_ACTIVE"
    if raw.lower() == "waiting":
        return "ALL_WAITING"
    if raw.lower() == "all":
        return "ALL"
    chosen = []
    for tok in re.split(r"[\s,]+", raw):
        if not tok:
            continue
        idx = int(tok) - 1
        if 0 <= idx < len(entries) and not entries[idx].get("conflict"):
            chosen.append(entries[idx]["key"])
    if not chosen:
        raise RuntimeError("Pilihan series kosong atau tidak valid.")
    return chosen


def _write_temp_secrets_file(secrets_dict, dir_path=None):
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix="suba_sec_", suffix=".env", dir=dir_path or None)
    try:
        os.chmod(tmp_path, 0o600)
    except OSError:
        pass
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for k, v in secrets_dict.items():
            if k == "GEMINI_API_KEYS":
                parts = []
                seen = set()
                for item in re.split(r"[,;\r\n\s]+", str(v or "")):
                    tok = item.strip()
                    if tok and tok not in seen:
                        seen.add(tok)
                        parts.append(tok)
                safe_v = ",".join(parts)
            else:
                safe_v = str(v).replace("\n", "").replace("\r", "")
            f.write(f"{k}={safe_v}\n")
    return tmp_path


def _build_bootstrap_code(branch, drive_mode, rclone_remote, rclone_subpath, enable_asr=True, verbose=False):
    lines = [
        "import os, subprocess, sys",
        "os.environ['SUBA_CLI_MODE'] = '1'",
        "os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'",
        "os.environ['PYTHONWARNINGS'] = 'ignore::SyntaxWarning'",
        f"os.environ['SUBA_VERBOSE'] = {'1' if verbose else '0'!r}",
        f"REPO_DIR = '/content/Suba'",
        f"BRANCH = {branch!r}",
        f"if os.path.isdir(os.path.join(REPO_DIR, '.git')):",
        f"    subprocess.run(['git', '-C', REPO_DIR, 'fetch', '-q', '--depth', '1', 'origin', BRANCH], check=True)",
        f"    subprocess.run(['git', '-C', REPO_DIR, 'reset', '-q', '--hard', 'FETCH_HEAD'], check=True)",
        f"else:",
        f"    subprocess.run(['git', 'clone', '-q', '--depth', '1', '--branch', BRANCH, {DEFAULT_REPO_URL!r}, REPO_DIR], check=True)",
        "src_dir = os.path.join(REPO_DIR, 'notebook', 'src')",
        "if src_dir not in sys.path: sys.path.insert(0, src_dir)",
        "import colab_cli_runner",
        f"_ = colab_cli_runner.ensure_runtime_deps(repo_dir=REPO_DIR, branch=BRANCH, enable_asr={bool(enable_asr)!r})",
    ]
    return "\n".join(lines) + "\n"


def _build_remote_run_code(cfg):
    cfg_json = json.dumps(cfg, ensure_ascii=True)
    return (
        "import json, sys\n"
        "src_dir = '/content/Suba/notebook/src'\n"
        "if src_dir not in sys.path: sys.path.insert(0, src_dir)\n"
        "import colab_cli_runner\n"
        f"_cfg = json.loads({cfg_json!r})\n"
        "_res = colab_cli_runner.run_remote_batch(_cfg)\n"
        "_errs = [r for r in (_res.get('series') or []) if r.get('status') == 'ERROR']\n"
        "if _errs:\n"
        "    raise SystemExit(1)\n"
    )


def cmd_run(args, cli=None):
    no_env_file = bool(getattr(args, "no_env_file", False) or os.environ.get("SUBA_NO_ENV_FILE") == "1")
    isolated_home = str(getattr(args, "isolated_home", None) or os.environ.get("SUBA_ISOLATED_HOME") or "").strip() or None
    if getattr(args, "community_preset", False):
        args.hardsub = False
        args.softsub_codec = "srt"
        args.no_asr = False
        args.output_720p = False
        args.blur_mode = "none"
        args.provider = "auto"
        args.per_episode_mkv = False
        args.keep = False

    env_map = load_merged_env(args.env_file, no_env_file=no_env_file)
    secrets = extract_api_secrets(env_map)

    session = args.session or env_map.get("COLAB_SESSION") or DEFAULT_SESSION
    gpu = args.gpu or env_map.get("COLAB_GPU") or DEFAULT_GPU
    branch = args.branch or env_map.get("SUBA_BRANCH") or DEFAULT_BRANCH
    rclone_remote = args.rclone_remote or env_map.get("RCLONE_REMOTE") or DEFAULT_RCLONE_REMOTE
    rclone_subpath = args.rclone_subpath or env_map.get("RCLONE_DRIVE_SUBPATH") or DEFAULT_RCLONE_SUBPATH
    drive_id = str(getattr(args, "drive_id", None) or env_map.get("GDRIVE_DRIVE_ID") or "").strip() or None
    community_preset = bool(getattr(args, "community_preset", False))
    structured_telemetry = bool(getattr(args, "structured_telemetry", False))
    duanju_local = args.duanju_root or env_map.get("LOCAL_DUANJU_ROOT") or r"G:\My Drive\duanju"

    rclone_conf = find_rclone_config(env_map, isolated_home=isolated_home)
    drive_mode = resolve_drive_mode(args.drive_mode, rclone_conf, rclone_remote)

    if drive_mode == "rclone" and not args.dry_run:
        secrets.update(extract_rclone_oauth_creds(rclone_conf, rclone_remote))

    if args.pick:
        selection = pick_series_interactive(
            duanju_local,
            env_map=env_map,
            rclone_remote=rclone_remote,
            rclone_subpath=rclone_subpath,
        )
    elif args.series:
        if len(args.series) == 1 and args.series[0].strip().upper() in ("ALL_ACTIVE", "ALL_WAITING", "ALL"):
            selection = args.series[0].strip().upper()
        else:
            selection = list(args.series)
    else:
        selection = "ALL_ACTIVE"

    stages = [s.strip() for s in args.stages.split(",") if s.strip()] if args.stages else None

    if not any(k.startswith("GEMINI_") or k.startswith("CF_") for k in secrets):
        print(
            "[colab-cli] PERINGATAN: tidak ada GEMINI_API_KEY* atau CF_API_TOKEN di .env.colab / env shell.",
            file=sys.stderr,
            flush=True,
        )

    plan_summary = {
        "session": session,
        "gpu": gpu,
        "high_mem": bool(args.high_mem),
        "keep": bool(args.keep),
        "drive_mode": drive_mode,
        "drive_id": drive_id,
        "rclone_remote": f"{rclone_remote}:{rclone_subpath}" if drive_mode == "rclone" else None,
        "branch": branch,
        "selection": selection,
        "order": args.order,
        "stages": stages or ["calibrate", "ocr", "translate", "render", "merge_srt", "merge_vid"],
        "auto_retry": not args.no_retry,
        "clean_local": not args.no_clean_local,
        "enable_asr": not args.no_asr,
        "provider": args.provider,
        "blur_mode": args.blur_mode,
        "output_720p": bool(args.output_720p),
        "output_format": "hardsub" if args.hardsub else "softsub",
        "softsub_codec": args.softsub_codec,
        "hardsub_source": args.hardsub_source,
        "keep_per_episode_mkv": bool(args.per_episode_mkv),
        "community_preset": community_preset,
        "structured_telemetry": structured_telemetry,
        "verbose": bool(args.verbose),
        "secret_keys_loaded": sorted(secrets.keys()),
    }
    if args.dry_run:
        print(json.dumps(plan_summary, ensure_ascii=False, indent=2), flush=True)
        return 0

    log_file = args.log_file or os.environ.get("SUBA_LOG_FILE") or None
    use_rich = False if (args.no_rich or args.verbose) else None
    rich_mod = _try_import_rich() if (sys.stdout.isatty() and use_rich is not False) else None
    t_start = time.monotonic()

    if rich_mod is not None:
        esc = rich_mod["escape"]
        sel_txt = selection if isinstance(selection, str) else ", ".join(selection)
        info_lines = [
            f"[bold]Session:[/bold]   [cyan]{esc(session)}[/cyan]  •  [bold]GPU:[/bold] [green]{esc(gpu)}[/green]  •  [bold]Branch:[/bold] {esc(branch)}",
            f"[bold]Drive:[/bold]     {esc(plan_summary['rclone_remote'] or drive_mode)}  •  [bold]ASR:[/bold] {'ON' if plan_summary['enable_asr'] else 'OFF'}  •  [bold]Provider:[/bold] {esc(args.provider)}",
            f"[bold]Selection:[/bold] {esc(sel_txt)}",
        ]
        if log_file:
            info_lines.append(f"[bold]Log File:[/bold]  [dim]{esc(log_file)}[/dim]")
        rich_mod["Console"]().print(
            rich_mod["Panel"](
                "\n".join(info_lines),
                title="[bold cyan]Suba Colab Batch[/bold cyan]",
                border_style="cyan",
                box=rich_mod["box"].ROUNDED,
            )
        )

    cli = cli or ColabCli(
        verbose=bool(args.verbose),
        use_rich=use_rich,
        log_file=log_file,
        isolated_home=isolated_home,
    )
    cli.ensure_session(session, gpu=gpu, high_mem=bool(args.high_mem))

    live_progress = bool(sys.stdout.isatty() and not args.verbose)
    remote_cfg = {
        "selection": selection,
        "order": args.order,
        "stages": stages,
        "auto_retry": not args.no_retry,
        "clean_local": not args.no_clean_local,
        "include_done": isinstance(selection, list) or selection == "ALL",
        "TRANSLATE_PROVIDER": args.provider,
        "BLUR_MODE": args.blur_mode,
        "OUTPUT_720P": bool(args.output_720p),
        "OUTPUT_FORMAT": "hardsub" if args.hardsub else "softsub",
        "SOFTSUB_CODEC": args.softsub_codec,
        "HARDSUB_SOURCE": args.hardsub_source,
        "KEEP_PER_EPISODE_MKV": bool(args.per_episode_mkv),
        "MAX_EPISODES": int(args.max_episodes),
        "ENABLE_FUNASR_VERIFY": not args.no_asr,
        "community_preset": community_preset,
        "structured_telemetry": structured_telemetry,
        "verbose": bool(args.verbose),
        "live_progress": live_progress,
        "secrets_path": DEFAULT_REMOTE_SECRETS,
        "drive_mode": drive_mode,
        "drive_id": drive_id,
        "rclone_remote": rclone_remote,
        "rclone_subpath": rclone_subpath,
    }

    try:
        tmp_sec = _write_temp_secrets_file(secrets, dir_path=isolated_home)
        try:
            cli.upload(session, tmp_sec, DEFAULT_REMOTE_SECRETS)
        finally:
            try:
                os.remove(tmp_sec)
            except OSError:
                pass

        cli.exec_code(
            session,
            _build_bootstrap_code(
                branch,
                drive_mode,
                rclone_remote,
                rclone_subpath,
                enable_asr=(not args.no_asr),
                verbose=bool(args.verbose),
            ),
            timeout=0,
        )
        if drive_mode == "drivemount":
            cli.drivemount(session, "/content/drive")

        cli.exec_code(session, _build_remote_run_code(remote_cfg), timeout=0)
    except KeyboardInterrupt:
        print("\n[colab-cli] Dihentikan oleh pengguna (Ctrl+C) — membersihkan sesi...", flush=True)
        return 130
    finally:
        if not args.keep:
            cli.stop(session)
        else:
            print(f"[colab-cli] Sesi '{session}' dipertahankan (--keep). Jalankan `python colab_batch.py stop` saat selesai.", flush=True)
        if rich_mod is not None:
            elapsed = max(0, int(time.monotonic() - t_start))
            mm, ss = divmod(elapsed, 60)
            hh, mm = divmod(mm, 60)
            dur_txt = f"{hh}j {mm}m {ss}d" if hh else f"{mm}m {ss}d"
            lines_fin = [f"[bold]Durasi:[/bold] {dur_txt}"]
            if log_file:
                lines_fin.append(f"[bold]Log:[/bold]    [dim]{rich_mod['escape'](log_file)}[/dim]")
            rich_mod["Console"]().print(
                rich_mod["Panel"](
                    "\n".join(lines_fin),
                    title="[bold green]Ringkasan Run[/bold green]",
                    border_style="green",
                    box=rich_mod["box"].ROUNDED,
                )
            )
    return 0


def cmd_setup_rclone(args):
    env_map = load_merged_env(args.env_file)
    remote = args.rclone_remote or env_map.get("RCLONE_REMOTE") or DEFAULT_RCLONE_REMOTE
    conf = find_rclone_config(env_map)
    has_rc = check_rclone_remote_exists(conf, remote)
    rclone_bin = shutil.which("rclone")

    print(f"rclone binary : {rclone_bin or 'TIDAK ADA'}")
    print(f"rclone config : {conf or 'TIDAK ADA'}")
    print(f"remote [{remote}] : {'SUDAH ADA' if has_rc else 'BELUM ADA'}")

    if has_rc:
        print("\n[setup-rclone] Siap dipakai! Tidak perlu login Google Drive ulang di colab_batch.py.")
        return 0
    if rclone_bin and args.run:
        subprocess.run([rclone_bin, "config", "create", remote, "drive"], check=True)
        return 0

    print("\nLangkah setup 1x seumur hidup:")
    if not rclone_bin:
        if os.name == "nt":
            print("  1. Install rclone di Windows: winget install Rclone.Rclone")
        else:
            print("  1. Install rclone di Linux:   sudo apt update && sudo apt install -y rclone")
    print(
        "  2. Buat OAuth Client ID pribadi (Desktop app) di Google Cloud Console\n"
        "     (enable Google Drive API, set Publishing status -> In production)."
    )
    print(
        f'  3. Login Google Drive 1x:    rclone config create {remote} drive '
        'client_id "<CLIENT_ID>" client_secret "<CLIENT_SECRET>" scope drive'
    )
    print("  4. Salin .env.colab.example -> .env.colab dan isi API key Gemini/Cloudflare.")
    return 0


def build_parser():
    p = argparse.ArgumentParser(
        prog="colab_batch.py",
        description="Suba Batch Mode via Google Colab CLI (otomatis GPU T4 + rclone/Drive + secret injection)",
    )
    sub = p.add_subparsers(dest="command")

    def _add_common_env(sp):
        sp.add_argument("--env-file", default=".env.colab", help="Path file env lokal (default: .env.colab)")
        sp.add_argument("--no-env-file", action="store_true", help="Jangan membaca file .env.colab dari disk (mode terisolasi)")
        sp.add_argument("--isolated-home", default=None, help="Direktori HOME/XDG/keyring terisolasi per job")
        sp.add_argument("-s", "--session", "--session-name", dest="session", default=None, help=f"Nama sesi Colab (default: {DEFAULT_SESSION})")

    p_run = sub.add_parser("run", help="Jalankan Suba Batch Mode di GPU T4 Colab")
    _add_common_env(p_run)
    p_run.add_argument("--series", nargs="+", default=None, help="Daftar series, 'ALL_ACTIVE', 'ALL_WAITING', atau 'ALL'")
    p_run.add_argument("--pick", action="store_true", help="Pilih series secara interaktif di terminal sebelum sewa GPU")
    p_run.add_argument("--order", choices=("series_first", "stage_first"), default="series_first")
    p_run.add_argument("--stages", default=None, help="Subset stage dipisah koma (mis. ocr,translate,render)")
    p_run.add_argument("--no-retry", action="store_true", help="Matikan auto-retry 1x sebelum merge")
    p_run.add_argument("--no-clean-local", action="store_true", help="Jangan hapus cache lokal setelah render")
    p_run.add_argument("--no-asr", action="store_true", help="Matikan FunASR paraformer-zh (mode OCR murni)")
    p_run.add_argument("--provider", choices=("auto", "gemini", "cloudflare"), default="auto")
    p_run.add_argument("--blur-mode", choices=("none", "static", "dynamic"), default="none")
    p_run.add_argument("--720p", dest="output_720p", action="store_true", help="Downscale output ke 720p")
    p_run.add_argument("--hardsub", action="store_true", help="Bakar subtitle ke MP4 hardsub (default: softsub MKV multi-track)")
    p_run.add_argument("--softsub-codec", choices=("srt", "ass"), default="srt", help="Format track subtitle di dalam MKV softsub: srt (default) atau ass")
    p_run.add_argument("--hardsub-source", choices=("ocr", "hybrid", "asr"), default="ocr", help="Track sumber untuk mode --hardsub (default: ocr)")
    p_run.add_argument("--per-episode-mkv", action="store_true", help="Simpan juga file MKV softsub per episode")
    p_run.add_argument("--max-episodes", type=int, default=200)
    p_run.add_argument("--gpu", default=None, help=f"Tipe GPU Colab (default: {DEFAULT_GPU})")
    p_run.add_argument("--high-mem", action="store_true", help="Minta shape high-RAM (Colab Pro/Pro+)")
    p_run.add_argument("--keep", action="store_true", help="Pertahankan sesi VM setelah selesai (tidak auto-stop)")
    p_run.add_argument("--drive-mode", choices=("auto", "rclone", "drivemount"), default="auto")
    p_run.add_argument("--drive-id", default=None, help="ID Google Workspace Shared Drive opsional")
    p_run.add_argument("--rclone-remote", default=None, help=f"Nama remote rclone (default: {DEFAULT_RCLONE_REMOTE})")
    p_run.add_argument("--rclone-subpath", default=None, help=f"Subfolder Drive untuk di-mount (default: {DEFAULT_RCLONE_SUBPATH})")
    p_run.add_argument("--community-preset", action="store_true", help="Kunci preset standar komunitas (softsub SRT, FunASR ON, 1080p, auto-stop)")
    p_run.add_argument("--structured-telemetry", action="store_true", help="Emit baris JSON [suba-telemetry] untuk progress terpadu")
    p_run.add_argument("--duanju-root", default=None, help="Path duanju lokal untuk --pick")
    p_run.add_argument("--branch", default=None, help=f"Branch repo GitHub (default: {DEFAULT_BRANCH})")
    p_run.add_argument("-v", "--verbose", action="store_true", help="Tampilkan log penuh tanpa filter atau live progress bar")
    p_run.add_argument("--log-file", default=None, help="Tulis log teks bersih ke file ini (fallback env SUBA_LOG_FILE)")
    p_run.add_argument("--no-rich", action="store_true", help="Matikan tampilan Rich progress bar & panel")
    p_run.add_argument("--dry-run", action="store_true", help="Validasi config, Drive mode, dan secrets tanpa menyewa VM")

    p_list = sub.add_parser("list", help="Lihat daftar & progres series (lokal atau Drive API) tanpa menyewa GPU")
    _add_common_env(p_list)
    p_list.add_argument("--duanju-root", default=None, help="Path folder duanju lokal")
    p_list.add_argument("--rclone-remote", default=None, help=f"Nama remote rclone (default: {DEFAULT_RCLONE_REMOTE})")
    p_list.add_argument("--rclone-subpath", default=None, help=f"Subfolder Drive (default: {DEFAULT_RCLONE_SUBPATH})")

    p_stat = sub.add_parser("status", help="Cek status sesi Colab CLI")
    _add_common_env(p_stat)

    p_stop = sub.add_parser("stop", help="Flush Drive dan matikan sesi Colab T4")
    _add_common_env(p_stop)

    p_rc = sub.add_parser("setup-rclone", help="Cek/setup 1x rclone Drive agar bebas popup izin mount")
    _add_common_env(p_rc)
    p_rc.add_argument("--rclone-remote", default=None)
    p_rc.add_argument("--run", action="store_true", help="Jalankan `rclone config create` langsung jika rclone ada")
    return p


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    if args.command == "run":
        return cmd_run(args)
    if args.command == "list":
        env_map = load_merged_env(args.env_file)
        duanju_local = args.duanju_root or env_map.get("LOCAL_DUANJU_ROOT") or r"G:\My Drive\duanju"
        print_series_table(
            duanju_local,
            env_map=env_map,
            rclone_remote=args.rclone_remote,
            rclone_subpath=args.rclone_subpath,
        )
        return 0
    if args.command == "status":
        no_env_file = bool(getattr(args, "no_env_file", False) or os.environ.get("SUBA_NO_ENV_FILE") == "1")
        isolated_home = str(getattr(args, "isolated_home", None) or os.environ.get("SUBA_ISOLATED_HOME") or "").strip() or None
        env_map = load_merged_env(args.env_file, no_env_file=no_env_file)
        session = args.session or env_map.get("COLAB_SESSION") or DEFAULT_SESSION
        ColabCli(isolated_home=isolated_home).status(session)
        return 0
    if args.command == "stop":
        no_env_file = bool(getattr(args, "no_env_file", False) or os.environ.get("SUBA_NO_ENV_FILE") == "1")
        isolated_home = str(getattr(args, "isolated_home", None) or os.environ.get("SUBA_ISOLATED_HOME") or "").strip() or None
        env_map = load_merged_env(args.env_file, no_env_file=no_env_file)
        session = args.session or env_map.get("COLAB_SESSION") or DEFAULT_SESSION
        ColabCli(isolated_home=isolated_home).stop(session)
        return 0
    if args.command == "setup-rclone":
        return cmd_setup_rclone(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
