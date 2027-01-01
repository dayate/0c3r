"""Pure-Python Google Drive API v3 client for headless Colab CLI sync."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import re
import sys
import threading
import time
import uuid

import requests

DRIVE_FILES_URL = "https://www.googleapis.com/drive/v3/files"
DRIVE_UPLOAD_URL = "https://www.googleapis.com/upload/drive/v3/files"
OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"
FOLDER_MIME = "application/vnd.google-apps.folder"
SHORTCUT_MIME = "application/vnd.google-apps.shortcut"
_FILE_FIELDS = "id,name,mimeType,size,md5Checksum,properties,shortcutDetails(targetId,targetMimeType)"
_SERIES_ID_PREFIX_RE = re.compile(r"^(\d{15,})_")


def extract_series_id(name):
    m = _SERIES_ID_PREFIX_RE.match(str(name or "").strip())
    return m.group(1) if m else ""
SIMPLE_UPLOAD_LIMIT = 5 * 1024 * 1024
RESUMABLE_CHUNK_SIZE = 8 * 1024 * 1024
PARALLEL_UPLOAD_LIMIT = 50 * 1024 * 1024
_RETRYABLE_STATUS = frozenset((429, 500, 502, 503, 504))


def _normalize_drive_item(item):
    if item.get("mimeType") == SHORTCUT_MIME:
        sd = item.get("shortcutDetails") or {}
        target_id = sd.get("targetId")
        if target_id:
            norm = dict(item)
            norm["shortcut_id"] = item["id"]
            norm["id"] = target_id
            if sd.get("targetMimeType"):
                norm["mimeType"] = sd["targetMimeType"]
            return norm
    return item


def _escape_q(val):
    return str(val).replace("\\", "\\\\").replace("'", "\\'")


def _file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class GDriveClient:
    """Thread-safe Google Drive API v3 client using OAuth2 refresh token."""

    def __init__(self, client_id, client_secret, refresh_token, session=None, max_workers=6, drive_id=None):
        self.client_id = client_id
        self.client_secret = client_secret
        self.refresh_token = refresh_token
        self.drive_id = str(drive_id or "").strip() or None
        self.max_workers = max(1, int(max_workers or 6))
        if session is not None:
            self._session = session
        else:
            sess = requests.Session()
            adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            self._session = sess
        self._lock = threading.Lock()
        self._access_token = None
        self._token_expiry = 0.0
        self._md5_cache = {}

    def _cached_md5(self, local_path):
        abs_p = os.path.abspath(local_path)
        st = os.stat(abs_p)
        sig = (st.st_size, st.st_mtime_ns)
        with self._lock:
            cached = self._md5_cache.get(abs_p)
            if cached and cached[0] == sig:
                return cached[1]
        digest = _file_md5(abs_p)
        with self._lock:
            self._md5_cache[abs_p] = (sig, digest)
        return digest

    def _get_token(self, force=False):
        with self._lock:
            now = time.monotonic()
            if not force and self._access_token and now < self._token_expiry:
                return self._access_token
            resp = self._session.post(
                OAUTH_TOKEN_URL,
                data={
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                    "refresh_token": self.refresh_token,
                    "grant_type": "refresh_token",
                },
                timeout=30,
            )
            resp.raise_for_status()
            payload = resp.json()
            self._access_token = payload["access_token"]
            expires_in = float(payload.get("expires_in") or 3600)
            self._token_expiry = time.monotonic() + max(60.0, expires_in - 60.0)
            return self._access_token

    def _req(self, method, url, retries=4, **kwargs):
        refreshed_401 = False
        timeout = kwargs.pop("timeout", 60)
        for attempt in range(retries + 1):
            token = self._get_token(force=False)
            headers = dict(kwargs.pop("headers", None) or {})
            headers["Authorization"] = f"Bearer {token}"
            try:
                resp = self._session.request(method, url, headers=headers, timeout=timeout, **kwargs)
            except requests.RequestException:
                if attempt >= retries:
                    raise
                time.sleep(min(8, 2 ** attempt))
                continue
            if resp.status_code == 401 and not refreshed_401:
                refreshed_401 = True
                self._get_token(force=True)
                continue
            is_rate_limit_403 = (
                resp.status_code == 403
                and "ratelimitexceeded" in (getattr(resp, "text", "") or "").lower()
            )
            if (resp.status_code in _RETRYABLE_STATUS or is_rate_limit_403) and attempt < retries:
                time.sleep(min(8, 2 ** attempt))
                continue
            return resp
        return resp

    def _scope_params(self, drive_id=None):
        params = {
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
        }
        eff = (str(drive_id).strip() if drive_id is not None else "") or self.drive_id
        if eff:
            params["corpora"] = "drive"
            params["driveId"] = eff
        return params

    def list_children(self, parent_id, folders_only=False, drive_id=None):
        q = f"'{_escape_q(parent_id)}' in parents and trashed = false"
        if folders_only:
            q += f" and (mimeType = '{FOLDER_MIME}' or mimeType = '{SHORTCUT_MIME}')"
        items = []
        page_token = None
        scope = self._scope_params(drive_id)
        while True:
            params = {
                "q": q,
                "fields": f"nextPageToken,files({_FILE_FIELDS})",
                "pageSize": 1000,
                **scope,
            }
            if page_token:
                params["pageToken"] = page_token
            resp = self._req("GET", DRIVE_FILES_URL, params=params)
            resp.raise_for_status()
            data = resp.json()
            for raw in data.get("files") or []:
                norm = _normalize_drive_item(raw)
                if not folders_only or norm.get("mimeType") == FOLDER_MIME:
                    items.append(norm)
            page_token = data.get("nextPageToken")
            if not page_token:
                break
        return items

    def find_child(self, parent_id, name, folders_only=False, drive_id=None):
        q = f"'{_escape_q(parent_id)}' in parents and name = '{_escape_q(name)}' and trashed = false"
        if folders_only:
            q += f" and (mimeType = '{FOLDER_MIME}' or mimeType = '{SHORTCUT_MIME}')"
        resp = self._req(
            "GET",
            DRIVE_FILES_URL,
            params={
                "q": q,
                "fields": f"files({_FILE_FIELDS})",
                "pageSize": 10,
                **self._scope_params(drive_id),
            },
        )
        resp.raise_for_status()
        for raw in resp.json().get("files") or []:
            norm = _normalize_drive_item(raw)
            if not folders_only or norm.get("mimeType") == FOLDER_MIME:
                return norm
        return None

    def set_properties(self, file_id, properties):
        clean = {str(k): str(v) for k, v in (properties or {}).items() if k and v is not None}
        if not clean:
            return {"id": file_id}
        resp = self._req(
            "PATCH",
            f"{DRIVE_FILES_URL}/{file_id}",
            params={"fields": _FILE_FIELDS, "supportsAllDrives": "true"},
            json={"properties": clean},
        )
        resp.raise_for_status()
        return resp.json()

    def trash_file(self, file_id):
        resp = self._req(
            "PATCH",
            f"{DRIVE_FILES_URL}/{file_id}",
            params={"fields": "id,trashed", "supportsAllDrives": "true"},
            json={"trashed": True},
        )
        resp.raise_for_status()
        return resp.json()

    def ensure_folder(self, parent_id, name, properties=None, drive_id=None):
        clean_props = (
            {str(k): str(v) for k, v in properties.items() if k and v is not None}
            if properties
            else {}
        )
        sid = str(clean_props.get("hgdl_series_id") or "").strip()
        existing = self.find_child(parent_id, name, folders_only=True, drive_id=drive_id)
        if not existing and sid:
            for cand in self.list_children(parent_id, folders_only=True, drive_id=drive_id):
                cprops = cand.get("properties") if isinstance(cand.get("properties"), dict) else {}
                if str(cprops.get("hgdl_series_id") or "").strip() == sid or extract_series_id(cand.get("name")) == sid:
                    existing = cand
                    break
        if existing:
            if clean_props:
                ex_props = existing.get("properties") if isinstance(existing.get("properties"), dict) else {}
                missing = {k: v for k, v in clean_props.items() if ex_props.get(k) != v}
                if missing:
                    try:
                        self.set_properties(existing["id"], missing)
                    except Exception:
                        pass
            return existing["id"]
        payload = {"name": name, "mimeType": FOLDER_MIME, "parents": [parent_id]}
        if clean_props:
            payload["properties"] = clean_props
        resp = self._req(
            "POST",
            DRIVE_FILES_URL,
            params={"fields": _FILE_FIELDS, "supportsAllDrives": "true"},
            json=payload,
        )
        resp.raise_for_status()
        return resp.json()["id"]

    def merge_folder_into(self, src_folder_id, dst_folder_id, trash_source=True):
        """Recursively merge src_folder_id contents into dst_folder_id and trash source."""
        stats = {"moved": 0, "merged_dirs": 0, "trashed": 0}
        if not src_folder_id or not dst_folder_id or src_folder_id == dst_folder_id:
            return stats
        src_items = self.list_children(src_folder_id, folders_only=False)
        dst_items = self.list_children(dst_folder_id, folders_only=False)
        dst_by_name = {}
        for d in dst_items:
            dst_by_name.setdefault(str(d.get("name") or ""), d)
        for s in src_items:
            sname = str(s.get("name") or "")
            sid = str(s.get("id") or "")
            if not sid:
                continue
            s_is_dir = s.get("mimeType") == FOLDER_MIME
            existing = dst_by_name.get(sname)
            if existing is None:
                resp = self._req(
                    "PATCH",
                    f"{DRIVE_FILES_URL}/{sid}",
                    params={
                        "addParents": dst_folder_id,
                        "removeParents": src_folder_id,
                        "fields": "id,name",
                        "supportsAllDrives": "true",
                    },
                    json={},
                )
                resp.raise_for_status()
                stats["moved"] += 1
                continue
            d_is_dir = existing.get("mimeType") == FOLDER_MIME
            if s_is_dir and d_is_dir:
                sub = self.merge_folder_into(sid, existing["id"], trash_source=True)
                for k, v in sub.items():
                    stats[k] = stats.get(k, 0) + v
                stats["merged_dirs"] += 1
            elif not s_is_dir and not d_is_dir:
                s_md5 = str(s.get("md5Checksum") or "").lower()
                d_md5 = str(existing.get("md5Checksum") or "").lower()
                if s_md5 and s_md5 == d_md5:
                    self.trash_file(sid)
                    stats["trashed"] += 1
                else:
                    # Keep newer source file when replacing output artifact with same name
                    self.trash_file(existing["id"])
                    resp = self._req(
                        "PATCH",
                        f"{DRIVE_FILES_URL}/{sid}",
                        params={
                            "addParents": dst_folder_id,
                            "removeParents": src_folder_id,
                            "fields": "id,name",
                            "supportsAllDrives": "true",
                        },
                        json={},
                    )
                    resp.raise_for_status()
                    stats["trashed"] += 1
                    stats["moved"] += 1
        if trash_source:
            self.trash_file(src_folder_id)
            stats["trashed"] += 1
        return stats

    def resolve_path(self, subpath, create=False, drive_id=None):
        eff = (str(drive_id).strip() if drive_id is not None else "") or self.drive_id
        cur_id = eff or "root"
        parts = [p for p in str(subpath or "").strip("/").split("/") if p]
        for part in parts:
            if create:
                cur_id = self.ensure_folder(cur_id, part, drive_id=eff)
            else:
                child = self.find_child(cur_id, part, folders_only=True, drive_id=eff)
                if not child:
                    return None
                cur_id = child["id"]
        return cur_id

    def move_rename_folder(self, folder_id, old_parent_id, new_parent_id, new_name, properties=None):
        clean_props = (
            {str(k): str(v) for k, v in properties.items() if k and v is not None}
            if properties
            else {}
        )
        sid = str(clean_props.get("hgdl_series_id") or "").strip()
        # Anti-duplicate guard: if destination parent already has a folder with the same name or series_id, merge into it
        if new_parent_id:
            target = None
            for cand in self.list_children(new_parent_id, folders_only=True):
                if str(cand.get("id") or "") == str(folder_id):
                    continue
                cname = str(cand.get("name") or "")
                cprops = cand.get("properties") if isinstance(cand.get("properties"), dict) else {}
                csid = str(cprops.get("hgdl_series_id") or extract_series_id(cname)).strip()
                if cname.strip().lower() == str(new_name or "").strip().lower() or (sid and csid == sid):
                    target = cand
                    break
            if target is not None:
                self.merge_folder_into(folder_id, target["id"], trash_source=True)
                patch_body = {"name": new_name}
                if clean_props:
                    patch_body["properties"] = clean_props
                resp = self._req(
                    "PATCH",
                    f"{DRIVE_FILES_URL}/{target['id']}",
                    params={"fields": _FILE_FIELDS, "supportsAllDrives": "true"},
                    json=patch_body,
                )
                resp.raise_for_status()
                out = resp.json()
                out["merged_from"] = folder_id
                return out

        params = {"fields": _FILE_FIELDS, "supportsAllDrives": "true"}
        if old_parent_id and new_parent_id and old_parent_id != new_parent_id:
            params["addParents"] = new_parent_id
            params["removeParents"] = old_parent_id
        body = {"name": new_name}
        if clean_props:
            body["properties"] = clean_props
        resp = self._req(
            "PATCH",
            f"{DRIVE_FILES_URL}/{folder_id}",
            params=params,
            json=body,
        )
        resp.raise_for_status()
        return resp.json()

    def download_file(self, file_id, local_path, expected_size=None, expected_md5=None):
        if os.path.isfile(local_path):
            if expected_md5 and self._cached_md5(local_path) == expected_md5:
                return False
            if not expected_md5 and expected_size is not None and os.path.getsize(local_path) == int(expected_size):
                return False
        os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
        part_path = f"{local_path}.{os.getpid()}.part"
        resp = self._req(
            "GET",
            f"{DRIVE_FILES_URL}/{file_id}",
            params={"alt": "media", "supportsAllDrives": "true"},
            stream=True,
            timeout=120,
        )
        resp.raise_for_status()
        try:
            with open(part_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
            os.replace(part_path, local_path)
        finally:
            if os.path.exists(part_path):
                try:
                    os.remove(part_path)
                except OSError:
                    pass
        return True

    def download_tree(self, folder_id, local_dir, skip_dirs=None):
        os.makedirs(local_dir, exist_ok=True)
        skip_set = set(skip_dirs or ()) | {"__pycache__", "chunks"}
        tasks = []

        def _walk(fid, cur_dir):
            os.makedirs(cur_dir, exist_ok=True)
            for item in self.list_children(fid):
                dst = os.path.join(cur_dir, item["name"])
                if item.get("mimeType") == FOLDER_MIME:
                    if item["name"] in skip_set:
                        continue
                    _walk(item["id"], dst)
                else:
                    tasks.append((item["id"], dst, item.get("size"), item.get("md5Checksum")))

        _walk(folder_id, local_dir)
        if not tasks:
            return 0
        downloaded = 0
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futs = [pool.submit(self.download_file, fid, dst, sz, md5) for fid, dst, sz, md5 in tasks]
            for fut in futs:
                if fut.result():
                    downloaded += 1
        return downloaded

    def upload_file(self, local_path, parent_id, remote_name=None, existing_file=None):
        name = remote_name or os.path.basename(local_path)
        local_md5 = self._cached_md5(local_path)
        if existing_file is None:
            existing_file = self.find_child(parent_id, name, folders_only=False)
        if existing_file and existing_file.get("md5Checksum") == local_md5:
            return existing_file["id"]

        size = os.path.getsize(local_path)
        if size <= SIMPLE_UPLOAD_LIMIT:
            with open(local_path, "rb") as f:
                raw = f.read()
            if existing_file:
                resp = self._req(
                    "PATCH",
                    f"{DRIVE_UPLOAD_URL}/{existing_file['id']}",
                    params={"uploadType": "media", "fields": "id,md5Checksum", "supportsAllDrives": "true"},
                    headers={"Content-Type": "application/octet-stream"},
                    data=raw,
                    timeout=120,
                )
            else:
                boundary = f"suba_{uuid.uuid4().hex}"
                meta = json.dumps({"name": name, "parents": [parent_id]}).encode("utf-8")
                body = (
                    f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n".encode("utf-8")
                    + meta
                    + f"\r\n--{boundary}\r\nContent-Type: application/octet-stream\r\n\r\n".encode("utf-8")
                    + raw
                    + f"\r\n--{boundary}--\r\n".encode("utf-8")
                )
                resp = self._req(
                    "POST",
                    DRIVE_UPLOAD_URL,
                    params={"uploadType": "multipart", "fields": "id,md5Checksum", "supportsAllDrives": "true"},
                    headers={"Content-Type": f"multipart/related; boundary={boundary}"},
                    data=body,
                    timeout=120,
                )
            resp.raise_for_status()
            return resp.json()["id"]

        # Resumable upload for files > 5 MB
        init_method = "PATCH" if existing_file else "POST"
        init_url = f"{DRIVE_UPLOAD_URL}/{existing_file['id']}" if existing_file else DRIVE_UPLOAD_URL
        init_body = {"name": name} if existing_file else {"name": name, "parents": [parent_id]}
        init_resp = self._req(
            init_method,
            init_url,
            params={"uploadType": "resumable", "fields": "id,md5Checksum", "supportsAllDrives": "true"},
            headers={"X-Upload-Content-Length": str(size), "X-Upload-Content-Type": "application/octet-stream"},
            json=init_body,
            timeout=60,
        )
        init_resp.raise_for_status()
        session_uri = init_resp.headers["Location"]

        with open(local_path, "rb") as f:
            offset = 0
            last_log = time.monotonic()
            total_mb = size / (1024.0 * 1024.0)
            while offset < size:
                chunk = f.read(RESUMABLE_CHUNK_SIZE)
                end = offset + len(chunk) - 1
                headers = {
                    "Content-Length": str(len(chunk)),
                    "Content-Range": f"bytes {offset}-{end}/{size}",
                    "Content-Type": "application/octet-stream",
                }
                for attempt in range(5):
                    try:
                        put_resp = self._session.put(session_uri, headers=headers, data=chunk, timeout=180)
                    except requests.RequestException:
                        if attempt >= 4:
                            raise
                        time.sleep(min(8, 2 ** attempt))
                        continue
                    if put_resp.status_code in _RETRYABLE_STATUS and attempt < 4:
                        time.sleep(min(8, 2 ** attempt))
                        continue
                    break
                done_bytes = end + 1
                now = time.monotonic()
                done_mb = done_bytes / (1024.0 * 1024.0)
                pct = int(round(100.0 * done_bytes / size))
                live_mode = os.environ.get("SUBA_LIVE_PROGRESS") == "1"
                if live_mode and done_bytes < size and (now - last_log) >= 1.0:
                    stream = sys.stdout._stream if getattr(sys.stdout, "_suba_debug_tee", False) else sys.stdout
                    stream.write(f"@@SUBA_PROG@@  [drive] upload {name}: {pct:3d}% ({done_mb:.1f}/{total_mb:.1f} MB)\n")
                    stream.flush()
                    last_log = now
                elif done_bytes >= size:
                    if live_mode:
                        stream = sys.stdout._stream if getattr(sys.stdout, "_suba_debug_tee", False) else sys.stdout
                        stream.write("@@SUBA_PROG_CLEAR@@\n")
                        stream.flush()
                    print(f"  [drive] upload {name}: 100% ({total_mb:.1f} MB)", flush=True)
                    last_log = now
                elif not live_mode and (now - last_log) >= 15.0:
                    print(f"  [drive] upload {name}: {pct}% ({done_mb:.1f}/{total_mb:.1f} MB)", flush=True)
                    last_log = now
                if done_bytes < size and put_resp.status_code == 308:
                    offset = done_bytes
                    continue
                if put_resp.status_code in (200, 201):
                    return put_resp.json()["id"]
                put_resp.raise_for_status()
                offset = done_bytes
        return existing_file["id"] if existing_file else ""

    def upload_tree(self, local_dir, parent_id, skip_dirs=None, skip_suffixes=(".tmp", ".part", ".wav", ".pyc")):
        if not os.path.isdir(local_dir):
            return 0
        skip_dir_set = set(skip_dirs or ()) | {"__pycache__", "chunks"}
        skip_suf = tuple(s.lower() for s in (skip_suffixes or ()))
        small_tasks = []
        large_tasks = []

        def _walk(cur_dir, fid):
            existing_by_name = {item["name"]: item for item in self.list_children(fid)}
            for entry in sorted(os.scandir(cur_dir), key=lambda e: e.name):
                if entry.is_dir():
                    if entry.name in skip_dir_set:
                        continue
                    ex = existing_by_name.get(entry.name)
                    if ex and ex.get("mimeType") == FOLDER_MIME:
                        sub_id = ex["id"]
                    else:
                        sub_id = self.ensure_folder(fid, entry.name)
                    _walk(entry.path, sub_id)
                elif entry.is_file():
                    if skip_suf and entry.name.lower().endswith(skip_suf):
                        continue
                    ex = existing_by_name.get(entry.name)
                    sz = entry.stat().st_size
                    if ex and ex.get("md5Checksum") == self._cached_md5(entry.path):
                        continue
                    item = (entry.path, fid, entry.name, ex)
                    if sz > PARALLEL_UPLOAD_LIMIT:
                        large_tasks.append(item)
                    else:
                        small_tasks.append(item)

        _walk(local_dir, parent_id)
        uploaded = 0
        if small_tasks:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                futs = [pool.submit(self.upload_file, p, fid, nm, ex) for p, fid, nm, ex in small_tasks]
                for fut in futs:
                    fut.result()
                    uploaded += 1
        for p, fid, nm, ex in large_tasks:
            self.upload_file(p, fid, nm, ex)
            uploaded += 1
        return uploaded
