"""Unit tests for Suba Telegram bot community poster search integration."""

from __future__ import annotations

import importlib.util
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

BOT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "telegram_bot.py"
spec = importlib.util.spec_from_file_location("suba_telegram_bot", BOT_PATH)
bot_mod = importlib.util.module_from_spec(spec)
sys.modules["suba_telegram_bot"] = bot_mod
spec.loader.exec_module(bot_mod)


class TestTelegramCommunitySearch(unittest.TestCase):
    def _make_bot(self):
        b = bot_mod.SubaTelegramBot("123:FAKE_TOKEN", [111])
        b.send = MagicMock(return_value=99)
        b.edit = MagicMock()
        b.answer_cb = MagicMock()
        return b

    def test_extract_media_from_message(self) -> None:
        fid, cap, mgid, is_doc = bot_mod.extract_media_from_message({
            "photo": [{"file_id": "small"}, {"file_id": "large"}],
            "caption": "Judul Indo",
            "media_group_id": "grp1",
        })
        self.assertEqual((fid, cap, mgid, is_doc), ("large", "Judul Indo", "grp1", False))

        fid2, cap2, mgid2, is_doc2 = bot_mod.extract_media_from_message({
            "document": {"file_id": "doc1", "mime_type": "image/png"},
            "caption": "/cari tes",
        })
        self.assertEqual((fid2, cap2, mgid2, is_doc2), ("doc1", "/cari tes", None, True))

    def test_html_and_callback_length(self) -> None:
        data = {
            "cached": True,
            "visualReranked": True,
            "elapsedMs": 1200,
            "extracted": {"hanziTitles": ["闪婚"], "actors": ["张旋"]},
            "candidates": [
                {
                    "id": "7721634370137623576",
                    "title": "Suami Nikah Kilat",
                    "titleOrig": "闪婚老公动了心",
                    "episodeCount": 80,
                    "actors": ["张旋"],
                    "matchScore": 92.4,
                    "matchLevel": "Tinggi",
                    "reasons": ["Judul Hanzi cocok persis"],
                    "vaultStatus": "drive_done",
                    "vaultStatusLabel": "Sudah di Drive DONE",
                }
            ],
        }
        html_txt = bot_mod.build_community_search_html(data)
        self.assertIn("Suami Nikah Kilat", html_txt)
        self.assertIn("Sudah di Drive DONE", html_txt)

        kb = bot_mod.kb_community_results("abcd1234", data["candidates"], "https://vault.putraunyil.biz.id")
        self.assertIsNotNone(kb)
        row = kb["inline_keyboard"][0]
        self.assertEqual(row[0]["url"], "https://vault.putraunyil.biz.id/?detail=7721634370137623576")
        self.assertLessEqual(len(row[1]["callback_data"].encode("utf-8")), 64)

    def test_confirm_and_download_flow(self) -> None:
        bot = self._make_bot()
        cand = {
            "id": "12345",
            "title": "Drama Uji",
            "titleOrig": "测试剧",
            "episodeCount": 60,
            "vaultStatus": "none",
        }
        tok = bot._store_community_result([cand])
        bot._vault_api = MagicMock(side_effect=[
            (200, {"subaAutoRun": False}),
            (202, {"queued": True}),
        ])

        bot.handle_callback({
            "id": "cb1",
            "data": f"cb:cs:ask:{tok}:0",
            "message": {"chat": {"id": 111}, "message_id": 10},
        })
        self.assertIn("Konfirmasi Download", bot.send.call_args[0][1])

        bot.handle_callback({
            "id": "cb2",
            "data": f"cb:cs:go:{tok}:0",
            "message": {"chat": {"id": 111}, "message_id": 11},
        })
        bot._vault_api.assert_any_call(
            "POST",
            "/api/download",
            {"seriesId": "12345", "quality": "1080p", "sendToSuba": True, "autoRunSuba": False},
            timeout=20,
        )
        self.assertIn("Berhasil masuk antrean", bot.edit.call_args[0][2])

    def test_already_in_drive_prevents_double_queue(self) -> None:
        bot = self._make_bot()
        cand = {
            "id": "555",
            "title": "Sudah Ada",
            "vaultStatus": "drive_done",
            "vaultStatusLabel": "Sudah di Drive DONE",
        }
        tok = bot._store_community_result([cand])
        bot.handle_callback({
            "id": "cb3",
            "data": f"cb:cs:ask:{tok}:0",
            "message": {"chat": {"id": 111}, "message_id": 12},
        })
        self.assertIn("Tidak diantrekan ulang", bot.send.call_args[0][1])

    def test_media_group_debounce_caps_at_2(self) -> None:
        bot = self._make_bot()
        captured = []
        bot._handle_community_search = lambda cid, fids, cap: captured.append((cid, fids, cap))
        bot._enqueue_media_group(111, "mg1", "f1", "Cap 1")
        bot._enqueue_media_group(111, "mg1", "f2", "Cap 2")
        bot._enqueue_media_group(111, "mg1", "f3", "Cap 3")
        time.sleep(1.85)
        self.assertEqual(captured, [(111, ["f1", "f2"], "Cap 1")])


if __name__ == "__main__":
    unittest.main()
