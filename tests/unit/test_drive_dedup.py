"""Unit tests for Suba Drive safe move/merge anti-duplicate and hgdl_series_id propagation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "notebook" / "src"
for p in (str(ROOT), str(SRC), str(SRC / "shared")):
    if p not in sys.path:
        sys.path.insert(0, p)

import colab_cli_runner  # noqa: E402
from shared import gdrive_api  # noqa: E402


class _FakeResp:
    def __init__(self, data: dict):
        self._data = data

    def json(self):
        return self._data

    def raise_for_status(self):
        pass


class _FakeDriveClient(gdrive_api.GDriveClient):
    def __init__(self):
        self.next_id = 1
        self.nodes = {
            "root": {"id": "root", "name": "root", "mimeType": gdrive_api.FOLDER_MIME, "parent": None, "trashed": False, "properties": {}}
        }

    def add_folder(self, parent_id, name, properties=None):
        fid = f"d{self.next_id}"
        self.next_id += 1
        self.nodes[fid] = {
            "id": fid,
            "name": name,
            "mimeType": gdrive_api.FOLDER_MIME,
            "parent": parent_id,
            "trashed": False,
            "properties": dict(properties or {}),
        }
        return fid

    def add_file(self, parent_id, name, md5="m1"):
        fid = f"f{self.next_id}"
        self.next_id += 1
        self.nodes[fid] = {
            "id": fid,
            "name": name,
            "mimeType": "application/octet-stream",
            "parent": parent_id,
            "md5Checksum": md5,
            "trashed": False,
            "properties": {},
        }
        return fid

    def list_children(self, parent_id, folders_only=False):
        out = []
        for n in self.nodes.values():
            if n["trashed"] or n["parent"] != parent_id:
                continue
            if folders_only and n["mimeType"] != gdrive_api.FOLDER_MIME:
                continue
            out.append(dict(n))
        return out

    def find_child(self, parent_id, name, folders_only=False):
        for n in self.list_children(parent_id, folders_only=folders_only):
            if n["name"] == name:
                return n
        return None

    def _req(self, method, url, params=None, json=None, data=None, stream=False, timeout=60):
        params = params or {}
        body = json or {}
        if method == "POST":
            fid = self.add_folder(body["parents"][0], body["name"], body.get("properties"))
            return _FakeResp(dict(self.nodes[fid]))
        if method == "PATCH":
            fid = url.rsplit("/", 1)[-1]
            node = self.nodes[fid]
            if body.get("trashed"):
                node["trashed"] = True
            if "name" in body:
                node["name"] = body["name"]
            if "properties" in body:
                node["properties"].update(body["properties"])
            if params.get("addParents"):
                node["parent"] = params["addParents"]
            return _FakeResp(dict(node))
        raise AssertionError(f"Unexpected call {method} {url}")


class TestSubaDriveDedup(unittest.TestCase):
    def test_ensure_folder_reuses_by_series_id(self):
        gd = _FakeDriveClient()
        waiting = gd.add_folder("root", "WAITING")
        existing = gd.add_folder(waiting, "Drama Lama", properties={"hgdl_series_id": "7721247827073960984"})
        got = gd.ensure_folder(waiting, "7721247827073960984_旧标题", properties={"hgdl_series_id": "7721247827073960984"})
        self.assertEqual(got, existing)

    def test_move_rename_folder_merges_on_name_and_series_id_collision(self):
        gd = _FakeDriveClient()
        on_prog = gd.add_folder("root", "ON-PROGRESS")
        done = gd.add_folder("root", "DONE")

        # Existing DONE folder with same series_id but old Chinese name
        existing_done = gd.add_folder(done, "旧标题", properties={"hgdl_series_id": "7721247827073960984"})
        old_file = gd.add_file(existing_done, "merged.mkv", md5="old")
        keep_file = gd.add_file(existing_done, "extra.srt", md5="keep")

        # Source ON-PROGRESS folder moving to DONE with Indonesian name
        src = gd.add_folder(on_prog, "Judul Baru", properties={"hgdl_series_id": "7721247827073960984"})
        new_file = gd.add_file(src, "merged.mkv", md5="new")

        res = gd.move_rename_folder(
            src,
            on_prog,
            done,
            "Judul Baru",
            properties={"hgdl_series_id": "7721247827073960984", "hgdl_kind": "output"},
        )
        self.assertEqual(res["id"], existing_done)
        self.assertEqual(res["merged_from"], src)
        self.assertTrue(gd.nodes[src]["trashed"])
        self.assertTrue(gd.nodes[old_file]["trashed"])
        self.assertFalse(gd.nodes[new_file]["trashed"])
        self.assertFalse(gd.nodes[keep_file]["trashed"])
        self.assertEqual(gd.nodes[new_file]["parent"], existing_done)
        self.assertEqual(gd.nodes[existing_done]["name"], "Judul Baru")

    def test_discover_deduplicates_same_series_id(self):
        gd = _FakeDriveClient()
        base = gd.add_folder("root", "duanju")
        inp = gd.add_folder(base, "input")
        on_prog = gd.add_folder(inp, "ON-PROGRESS")
        waiting = gd.add_folder(inp, "WAITING")
        gd.add_folder(on_prog, "Judul Aktif", properties={"hgdl_series_id": "7723551643421117464"})
        gd.add_folder(waiting, "7723551643421117464_旧名", properties={"hgdl_series_id": "7723551643421117464"})

        entries = colab_cli_runner._drive_discover_remote_series(gd, base)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["in_status"], "ON-PROGRESS")
        self.assertEqual(entries[0]["series_id"], "7723551643421117464")


if __name__ == "__main__":
    unittest.main()
