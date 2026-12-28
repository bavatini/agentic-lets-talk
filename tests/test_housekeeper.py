import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch

from src.agent.ingestion import (
    Housekeeper,
    ManualUploadStore,
    parse_housekeeper_request,
)
from src.agent.ingestion.ocr import ExtractedDatasetDocument
from src.agent.rag.pipeline import RAGPipeline
from src.api import chat_history


def _make_doc(record_key: str, title: str, category: str = "finance") -> ExtractedDatasetDocument:
    return ExtractedDatasetDocument(
        record_key=record_key,
        title=title,
        category=category,
        effective_date="2025-01-01",
        summary=f"Summary for {title}",
        sections=[{"heading": "Overview", "content": f"Body for {title}"}],
        qa_pairs=[],
    )


class HousekeeperParserTests(unittest.TestCase):
    def test_confirm_and_cancel_en_vi(self):
        self.assertEqual(
            parse_housekeeper_request("Confirm housekeeper abcd1234"),
            {"action": "confirm", "token": "abcd1234", "language": "en"},
        )
        self.assertEqual(
            parse_housekeeper_request("Cancel cleanup 0123abcd"),
            {"action": "cancel", "token": "0123abcd", "language": "en"},
        )
        self.assertEqual(
            parse_housekeeper_request("Xác nhận dọn dẹp deadbeef"),
            {"action": "confirm", "token": "deadbeef", "language": "vi"},
        )
        self.assertEqual(
            parse_housekeeper_request("Hủy dọn dẹp cafe1234"),
            {"action": "cancel", "token": "cafe1234", "language": "vi"},
        )

    def test_audit_and_clean_en(self):
        req = parse_housekeeper_request("Housekeeper audit")
        self.assertIsNotNone(req)
        self.assertEqual(req["action"], "audit")
        self.assertEqual(req["scope"], "all")

        req = parse_housekeeper_request("Clean oldest 3 records in png-finance-2025")
        self.assertIsNotNone(req)
        self.assertEqual(req["action"], "clean")
        self.assertEqual(req["scope"], "records")
        self.assertEqual(req["limit"], 3)
        self.assertEqual(req["category"], "png-finance-2025")
        self.assertFalse(req["singular"])

        req = parse_housekeeper_request("Delete the oldest record")
        self.assertIsNotNone(req)
        self.assertEqual(req["action"], "clean")
        self.assertEqual(req["scope"], "records")
        self.assertEqual(req["limit"], 1)
        self.assertTrue(req["singular"])

        req = parse_housekeeper_request("Clean chats older than 7 days")
        self.assertIsNotNone(req)
        self.assertEqual(req["action"], "clean")
        self.assertEqual(req["scope"], "chats")
        self.assertEqual(req["older_than_hours"], 7 * 24.0)
        self.assertIsNone(req["limit"])

        req = parse_housekeeper_request("Prune query logs older than 2 weeks")
        self.assertEqual(req["scope"], "logs")
        self.assertEqual(req["older_than_hours"], 14 * 24.0)

        req = parse_housekeeper_request("Clean logs older than 12 hours")
        self.assertEqual(req["older_than_hours"], 12.0)

        req = parse_housekeeper_request("Clean records older than 2 months")
        self.assertEqual(req["older_than_hours"], 60 * 24.0)

        req = parse_housekeeper_request("Clean records older than 1 year")
        self.assertEqual(req["older_than_hours"], 365 * 24.0)

        req = parse_housekeeper_request("Remove logs before 2026-01-15")
        self.assertEqual(req["scope"], "logs")
        self.assertEqual(req["before"], "2026-01-15")

        req = parse_housekeeper_request("Clean logs keep latest 100")
        self.assertEqual(req["scope"], "logs")
        self.assertEqual(req["keep_latest"], 100)
        self.assertIsNone(req["limit"])

        req = parse_housekeeper_request("Clean orphan uploads")
        self.assertEqual(req["action"], "clean")
        self.assertEqual(req["scope"], "orphans")

        req = parse_housekeeper_request("Clean TTS cache older than 3 days")
        self.assertEqual(req["action"], "clean")
        self.assertEqual(req["scope"], "cache")
        self.assertEqual(req["older_than_hours"], 72.0)

        req = parse_housekeeper_request("Compact storage")
        self.assertEqual(req["action"], "compact")

    def test_audit_and_clean_vi(self):
        req = parse_housekeeper_request("Kiểm tra 5 bản ghi cũ nhất")
        self.assertIsNotNone(req)
        self.assertEqual(req["action"], "audit")
        self.assertEqual(req["scope"], "records")
        self.assertEqual(req["limit"], 5)
        self.assertEqual(req["language"], "vi")

        req = parse_housekeeper_request("Xóa 2 bản ghi cũ nhất trong danh mục png-finance-2025")
        self.assertIsNotNone(req)
        self.assertEqual(req["action"], "clean")
        self.assertEqual(req["scope"], "records")
        self.assertEqual(req["limit"], 2)
        self.assertEqual(req["category"], "png-finance-2025")
        self.assertEqual(req["language"], "vi")

        req = parse_housekeeper_request("Xóa bản ghi cũ nhất")
        self.assertEqual(req["action"], "clean")
        self.assertEqual(req["scope"], "records")
        self.assertEqual(req["limit"], 1)
        self.assertTrue(req["singular"])

        req = parse_housekeeper_request("Dọn nhật ký cũ hơn 30 ngày")
        self.assertEqual(req["action"], "clean")
        self.assertEqual(req["scope"], "logs")
        self.assertEqual(req["older_than_hours"], 30 * 24.0)

        req = parse_housekeeper_request("Dọn lịch sử trò chuyện giữ lại 5 cuộc mới nhất")
        self.assertEqual(req["scope"], "chats")
        self.assertEqual(req["keep_latest"], 5)

        req = parse_housekeeper_request("Dọn tệp mồ côi")
        self.assertEqual(req["action"], "clean")
        self.assertEqual(req["scope"], "orphans")

    def test_conversation_delete_and_vietnamese_variants(self):
        for prompt, lang in (
            ("Xóa cuộc trò chuyện này", "vi"),
            ("Xóa cuộc trò truyện này", "vi"),
            ("Xóa hội thoại này", "vi"),
            ("Delete this conversation", "en"),
            ("Delete this chat", "en"),
            ("Please clear my current conversation", "en"),
        ):
            req = parse_housekeeper_request(prompt)
            self.assertIsNotNone(req, f"Failed to parse: {prompt}")
            self.assertEqual(req["action"], "clean")
            self.assertEqual(req["scope"], "current_chat")
            self.assertEqual(req["language"], lang)

        for prompt, expected_limit in (
            ("Xóa 2 lịch sử trò truyện cũ nhất", 2),
            ("Xóa 2 lịch sử trò chuyện cũ nhất", 2),
            ("Xóa cuộc trò chuyện cũ nhất", 1),
            ("Delete oldest 2 conversations", 2),
        ):
            req = parse_housekeeper_request(prompt)
            self.assertIsNotNone(req, f"Failed to parse: {prompt}")
            self.assertEqual(req["action"], "clean")
            self.assertEqual(req["scope"], "chats")
            self.assertEqual(req["limit"], expected_limit)

        for prompt in (
            "What did we discuss in this conversation?",
            "Tóm tắt cuộc trò chuyện này",
        ):
            self.assertIsNone(parse_housekeeper_request(prompt), f"False positive: {prompt}")

    def test_delete_conversation_by_title_parser(self):
        cases = [
            ("Delete conversation North Star", "en", "North Star", False),
            ("Delete chat about login", "en", "login", False),
            ("Delete all conversations PNG", "en", "PNG", True),
            ("Xóa cuộc trò chuyện PNG", "vi", "PNG", False),
            ("Xóa cuộc trò chuyện về báo cáo tài chính", "vi", "báo cáo tài chính", False),
            ('Xóa hội thoại "North Star"', "vi", "North Star", False),
            ("Xóa tất cả cuộc trò chuyện PNG", "vi", "PNG", True),
        ]
        for prompt, lang, query, match_all in cases:
            req = parse_housekeeper_request(prompt)
            self.assertIsNotNone(req, f"Failed to parse: {prompt}")
            self.assertEqual(req["action"], "clean")
            self.assertEqual(req["scope"], "chat_by_title")
            self.assertEqual(req["language"], lang)
            self.assertEqual(req["title_query"], query)
            self.assertEqual(req["match_all"], match_all)

        req_id_en = parse_housekeeper_request("Delete conversation id:abc12345-def6")
        self.assertEqual(req_id_en["scope"], "chat_by_id")
        self.assertEqual(req_id_en["chat_id"], "abc12345-def6")
        req_id_vi = parse_housekeeper_request("Xóa cuộc trò chuyện id:abc12345-def6")
        self.assertEqual(req_id_vi["scope"], "chat_by_id")
        self.assertEqual(req_id_vi["chat_id"], "abc12345-def6")

        # Ensure oldest/age/current/question forms do NOT mis-parse as chat_by_title
        for prompt, expected_scope in (
            ("Delete oldest 2 conversations", "chats"),
            ("Xóa 2 lịch sử trò truyện cũ nhất", "chats"),
            ("Xóa cuộc trò chuyện này", "current_chat"),
            ("Delete chats older than 7 days", "chats"),
        ):
            req = parse_housekeeper_request(prompt)
            self.assertIsNotNone(req)
            self.assertEqual(req["scope"], expected_scope)
        self.assertIsNone(parse_housekeeper_request("What is this conversation about?"))

    def test_ignores_normal_and_financial_audit_questions(self):
        for prompt in (
            "What did the audit report say about PNG?",
            "Kiểm toán báo cáo tài chính 2025",
            "Báo cáo kiểm toán hợp nhất 2025",
            "Open PNG_Baocaotaichinh_2025",
            "Mở tài liệu PNG_Baocaotaichinh_2025",
            "How do I delete my account?",
            "Explain the data retention policy",
            "Why are old records kept?",
            "Tell me about the oldest product feature",
            "How many pending dataset uploads are there?",
            "Hello there",
            "Audit financial statements for 2025",
        ):
            self.assertIsNone(parse_housekeeper_request(prompt), f"False positive for: {prompt}")


class HousekeeperExecutionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.data_dir = self.root / "data"
        self.dataset_dir = self.data_dir / "dataset"
        self.faq_file = self.dataset_dir / "faq" / "product" / "overview.txt"
        self.faq_file.parent.mkdir(parents=True, exist_ok=True)
        self.faq_file.write_text("# Overview\n\nProtected FAQ content.\n", encoding="utf-8")
        self.system_file = self.dataset_dir / "system" / "policies.json"
        self.system_file.parent.mkdir(parents=True, exist_ok=True)
        self.system_file.write_text("{}", encoding="utf-8")

        self.upload_dir = self.data_dir / "uploads"
        self.upload_db = self.data_dir / "manual_uploads.sqlite3"
        self.audit_file = self.data_dir / "upload_audit.jsonl"
        self.prompts_dir = self.data_dir / "prompts"
        self.chat_db = self.data_dir / "chat_history.sqlite3"
        self.cache_dir = self.data_dir / "tts_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.query_log = self.data_dir / "query_log.jsonl"

        self.store = ManualUploadStore(
            database_path=self.upload_db,
            upload_dir=self.upload_dir,
            dataset_dir=self.dataset_dir,
            audit_file=self.audit_file,
            prompts_dir=self.prompts_dir,
        )
        self.knowledge_refreshed = 0

        def _on_refresh():
            self.knowledge_refreshed += 1

        self.housekeeper = Housekeeper(
            upload_store=self.store,
            chat_db_path=self.chat_db,
            data_dir=self.data_dir,
            tts_cache_dir=self.cache_dir,
            log_files={"query_log": self.query_log},
            on_knowledge_changed=_on_refresh,
            confirmation_ttl_seconds=600,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def _create_and_approve(self, filename: str, record_key: str, category: str, approved_at: str):
        imp = self.store.create_import(
            filename,
            f"bytes-{record_key}".encode("utf-8"),
            _make_doc(record_key, f"Title {record_key}", category),
            media_type="application/pdf",
        )
        self.store.review(imp["id"], "approve", "tester", "")
        with closing(sqlite3.connect(self.upload_db)) as conn, conn:
            conn.execute(
                "UPDATE approved_dataset_records SET approved_at = ? WHERE record_key = ?",
                (approved_at, record_key),
            )
            conn.execute(
                "UPDATE dataset_imports SET created_at = ?, reviewed_at = ? WHERE id = ?",
                (approved_at, approved_at, imp["id"]),
            )
        return imp["id"]

    def test_clean_oldest_approved_records_and_category_filter(self):
        self._create_and_approve("old_fin.pdf", "REC-1", "finance", "2026-01-01T00:00:00+00:00")
        self._create_and_approve("old_hr.pdf", "REC-2", "hr", "2026-01-02T00:00:00+00:00")
        self._create_and_approve("new_fin.pdf", "REC-3", "finance", "2026-12-01T00:00:00+00:00")

        # Audit only hr category
        audit_hr = self.housekeeper.audit(scope="records", category="hr")
        self.assertEqual(audit_hr["matched_count"], 1)
        self.assertEqual(audit_hr["candidates"][0]["record_key"], "REC-2")

        # Dry run must not delete anything
        dry = self.housekeeper.clean(scope="records", limit=1, dry_run=True)
        self.assertFalse(dry["executed"])
        self.assertEqual(dry["matched_count"], 1)
        self.assertEqual(len(self.store.list_approved_records_ordered()), 3)
        self.assertEqual(self.knowledge_refreshed, 0)

        # Real clean removes oldest record (REC-1), its .txt, upload artifact, and refreshes knowledge
        res = self.housekeeper.clean(scope="records", limit=1, dry_run=False, reason="test")
        self.assertTrue(res["executed"])
        self.assertEqual(res["deleted_count"], 1)
        self.assertEqual(self.knowledge_refreshed, 1)
        remaining = [r["record_key"] for r in self.store.list_approved_records_ordered()]
        self.assertEqual(remaining, ["REC-2", "REC-3"])
        self.assertFalse((self.dataset_dir / "records" / "finance" / "old_fin.txt").exists())
        self.assertTrue((self.dataset_dir / "records" / "finance" / "new_fin.txt").exists())
        # Protected built-in files remain untouched
        self.assertTrue(self.faq_file.exists())
        self.assertTrue(self.system_file.exists())
        # Audit event recorded
        events = [e["event"] for e in self.store.list_audit_events(20)]
        self.assertIn("housekeeper_cleaned_record", events)

    def test_clean_pending_rejected_superseded_and_orphans(self):
        # Approved active record (must survive orphan cleanup)
        self._create_and_approve("active.pdf", "ACT-1", "finance", "2026-06-01T00:00:00+00:00")
        # Pending import
        pending = self.store.create_import(
            "pend.pdf", b"pending-bytes", _make_doc("PEND-1", "Pending", "finance"), "application/pdf"
        )
        # Rejected import
        rejected = self.store.create_import(
            "rej.pdf", b"rejected-bytes", _make_doc("REJ-1", "Rejected", "finance"), "application/pdf"
        )
        self.store.review(rejected["id"], "reject", "tester", "bad scan")
        # Orphan file directly under uploads dir
        orphan = self.upload_dir / "orphan-dir" / "stray.pdf"
        orphan.parent.mkdir(parents=True, exist_ok=True)
        orphan.write_bytes(b"orphan-content")

        orphans = self.store.list_orphan_upload_files()
        self.assertEqual(len(orphans), 1)
        self.assertIn("stray.pdf", orphans[0]["relative_path"])

        res_orph = self.housekeeper.clean(scope="orphans", dry_run=False)
        self.assertEqual(res_orph["deleted_count"], 1)
        self.assertFalse(orphan.exists())
        # Active record upload untouched
        self.assertEqual(len(self.store.list_approved_records_ordered()), 1)
        self.assertIsNotNone(self.store.list_approved_records_ordered()[0]["upload_path"])

        res_rej = self.housekeeper.clean(scope="rejected_imports", dry_run=False)
        self.assertEqual(res_rej["deleted_count"], 1)
        self.assertIsNone(self.store.get_import(rejected["id"]))

        res_pend = self.housekeeper.clean(scope="pending_imports", dry_run=False)
        self.assertEqual(res_pend["deleted_count"], 1)
        self.assertIsNone(self.store.get_import(pending["id"]))

    def test_clean_unrelated_record_does_not_delete_unapproved_orphans(self):
        self._create_and_approve("old_rec.pdf", "REC-OLD", "finance", "2026-01-01T00:00:00+00:00")
        orphan = self.upload_dir / "keep-me" / "orphan.bin"
        orphan.parent.mkdir(parents=True, exist_ok=True)
        orphan.write_bytes(b"do-not-delete")

        res = self.housekeeper.clean(scope="records", limit=1, dry_run=False, compact=True)
        self.assertEqual(res["deleted_count"], 1)
        self.assertTrue(orphan.exists())

    def test_clean_chats_protects_active_recent_chat(self):
        with patch.object(chat_history, "DATABASE_PATH", self.chat_db):
            chat_history.initialize()
            old_id = chat_history.create_chat(
                [{"role": "user", "content": "Old question"}, {"role": "assistant", "content": "Old answer"}]
            )
            recent_id = chat_history.create_chat(
                [{"role": "user", "content": "Active question"}]
            )
        old_ts = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
        with closing(sqlite3.connect(self.chat_db)) as conn, conn:
            conn.execute(
                "UPDATE chats SET created_at = ?, updated_at = ? WHERE id = ?",
                (old_ts, old_ts, old_id),
            )

        audit = self.housekeeper.audit(scope="chats", protect_recent_chat_seconds=60)
        self.assertEqual(audit["matched_count"], 1)
        self.assertEqual(audit["skipped_active_chats"], 1)
        self.assertEqual(audit["candidates"][0]["chat_id"], old_id)

        res = self.housekeeper.clean(scope="chats", limit=5, dry_run=False)
        self.assertEqual(res["deleted_count"], 1)
        remaining = chat_history.list_chats_oldest(database_path=self.chat_db)
        self.assertEqual([c["id"] for c in remaining], [recent_id])
        # Messages of deleted chat cascaded
        with closing(sqlite3.connect(self.chat_db)) as conn:
            msg_count = conn.execute(
                "SELECT COUNT(*) FROM messages WHERE chat_id = ?", (old_id,)
            ).fetchone()[0]
        self.assertEqual(msg_count, 0)

    def test_clean_logs_atomic_preserves_newer_and_untimestamped(self):
        old_line = json.dumps({"ts": "2026-01-01T00:00:00+00:00", "question": "old q"})
        new_line = json.dumps({"ts": "2026-12-20T00:00:00+00:00", "question": "new q"})
        no_ts_line = json.dumps({"question": "legacy without timestamp"})
        bad_json_line = "not valid json"
        self.query_log.write_text(
            "\n".join([old_line, no_ts_line, bad_json_line, new_line]) + "\n",
            encoding="utf-8",
        )

        res = self.housekeeper.clean(
            scope="logs",
            older_than_hours=30 * 24.0,
            dry_run=False,
            now=datetime(2026, 12, 28, tzinfo=timezone.utc),
        )
        self.assertEqual(res["deleted_count"], 1)
        lines = self.query_log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines, [no_ts_line, bad_json_line, new_line])

    def test_clean_tts_cache_oldest_first(self):
        f_old = self.cache_dir / "old.mp3"
        f_new = self.cache_dir / "new.mp3"
        f_old.write_bytes(b"old-audio")
        f_new.write_bytes(b"new-audio")
        now_ts = datetime.now(timezone.utc).timestamp()
        os.utime(f_old, (now_ts - 86400 * 5, now_ts - 86400 * 5))
        os.utime(f_new, (now_ts - 60, now_ts - 60))

        res = self.housekeeper.clean(scope="cache", limit=1, dry_run=False)
        self.assertEqual(res["deleted_count"], 1)
        self.assertFalse(f_old.exists())
        self.assertTrue(f_new.exists())

    def test_chat_two_step_preview_confirm_replay_and_cancel(self):
        self._create_and_approve("first.pdf", "R-1", "finance", "2026-01-01T00:00:00+00:00")
        self._create_and_approve("second.pdf", "R-2", "finance", "2026-01-02T00:00:00+00:00")

        # Unbounded plural request refuses to stage a full wipe
        unbounded = self.housekeeper.handle_query("Clean oldest records")
        self.assertIsNotNone(unbounded)
        self.assertTrue(unbounded["ok"])
        self.assertIn("Safety Check", unbounded["answer"])
        self.assertGreaterEqual(len(unbounded["clarification_options"]), 3)
        self.assertEqual(len(self.store.list_approved_records_ordered()), 2)

        # Bounded clean returns preview + Confirm/Cancel without deleting
        preview = self.housekeeper.handle_query("Clean oldest 1 record")
        self.assertIsNotNone(preview)
        self.assertIn("Dry-Run Preview", preview["answer"])
        self.assertEqual(len(preview["clarification_options"]), 2)
        confirm_q = preview["clarification_options"][0]["question"]
        cancel_q = preview["clarification_options"][1]["question"]
        self.assertEqual(len(self.store.list_approved_records_ordered()), 2)

        # Cancel leaves everything untouched
        cancelled = self.housekeeper.handle_query(cancel_q)
        self.assertTrue(cancelled["ok"])
        self.assertIn("Cancelled", cancelled["answer"])
        self.assertEqual(len(self.store.list_approved_records_ordered()), 2)

        # Replay of cancelled token fails safely
        replay_after_cancel = self.housekeeper.handle_query(confirm_q)
        self.assertFalse(replay_after_cancel["ok"])

        # Fresh preview + confirm deletes ONLY pinned R-1
        preview2 = self.housekeeper.handle_query("Clean oldest 1 record")
        confirm_q2 = preview2["clarification_options"][0]["question"]
        done = self.housekeeper.handle_query(confirm_q2)
        self.assertTrue(done["ok"])
        self.assertIn("Complete", done["answer"])
        self.assertEqual([r["record_key"] for r in self.store.list_approved_records_ordered()], ["R-2"])
        self.assertEqual(self.knowledge_refreshed, 1)

        # Replay of used token fails safely
        replay = self.housekeeper.handle_query(confirm_q2)
        self.assertFalse(replay["ok"])
        self.assertEqual(len(self.store.list_approved_records_ordered()), 1)

    def test_expired_confirmation_token_rejected(self):
        self._create_and_approve("exp.pdf", "R-EXP", "finance", "2026-01-01T00:00:00+00:00")
        preview = self.housekeeper.handle_query("Clean oldest 1 record")
        confirm_q = preview["clarification_options"][0]["question"]
        token = confirm_q.split()[-1]
        with self.housekeeper._lock:
            self.housekeeper._pending_plans[token]["expires_at"] = (
                datetime.now(timezone.utc) - timedelta(seconds=1)
            )
        resp = self.housekeeper.handle_query(confirm_q)
        self.assertFalse(resp["ok"])
        self.assertEqual(len(self.store.list_approved_records_ordered()), 1)

    def test_delete_current_conversation_and_oldest_other_chats(self):
        with patch.object(chat_history, "DATABASE_PATH", self.chat_db):
            chat_history.initialize()
            c1 = chat_history.create_chat(
                [{"role": "user", "content": "Oldest chat"}, {"role": "assistant", "content": "A1"}]
            )
            c2 = chat_history.create_chat(
                [{"role": "user", "content": "Second oldest chat"}, {"role": "assistant", "content": "A2"}]
            )
            active_id = chat_history.create_chat(
                [{"role": "user", "content": "Current active chat"}]
            )
        t1 = (datetime.now(timezone.utc) - timedelta(days=5)).isoformat()
        t2 = (datetime.now(timezone.utc) - timedelta(days=3)).isoformat()
        with closing(sqlite3.connect(self.chat_db)) as conn, conn:
            conn.execute("UPDATE chats SET created_at = ?, updated_at = ? WHERE id = ?", (t1, t1, c1))
            conn.execute("UPDATE chats SET created_at = ?, updated_at = ? WHERE id = ?", (t2, t2, c2))

        # Unbounded chat clean returns chat-specific options (not record options)
        unbounded = self.housekeeper.handle_query("Xóa lịch sử trò chuyện", active_chat_id=active_id)
        self.assertTrue(any("cuộc trò chuyện" in opt["label"] for opt in unbounded["clarification_options"]))

        # Delete 2 oldest other chats (spelling variant "trò truyện") keeps active_id safe
        preview_old = self.housekeeper.handle_query(
            "Xóa 2 lịch sử trò truyện cũ nhất", active_chat_id=active_id
        )
        self.assertIn("Xem trước dọn dẹp", preview_old["answer"])
        self.assertEqual(len(preview_old["clarification_options"]), 2)
        confirm_old = preview_old["clarification_options"][0]["question"]
        done_old = self.housekeeper.handle_query(confirm_old, active_chat_id=active_id)
        self.assertTrue(done_old["ok"])
        self.assertEqual(set(done_old["deleted_chat_ids"]), {c1, c2})
        self.assertEqual(
            [c["id"] for c in chat_history.list_chats_oldest(database_path=self.chat_db)],
            [active_id],
        )

        # Delete current active conversation via preview + confirm
        preview_cur = self.housekeeper.handle_query(
            "Xóa cuộc trò chuyện này", active_chat_id=active_id
        )
        self.assertIn("Xem trước xóa cuộc trò chuyện", preview_cur["answer"])
        self.assertEqual(len(preview_cur["clarification_options"]), 2)
        confirm_cur = preview_cur["clarification_options"][0]["question"]
        done_cur = self.housekeeper.handle_query(confirm_cur, active_chat_id=active_id)
        self.assertTrue(done_cur["ok"])
        self.assertEqual(done_cur["deleted_chat_ids"], [active_id])
        self.assertEqual(
            done_cur["deleted_chats"],
            [{"id": active_id, "title": "Current active chat"}],
        )
        self.assertEqual(chat_history.list_chats_oldest(database_path=self.chat_db), [])
        with closing(sqlite3.connect(self.chat_db)) as conn:
            msg_count = conn.execute(
                "SELECT COUNT(*) FROM messages WHERE chat_id = ?", (active_id,)
            ).fetchone()[0]
        self.assertEqual(msg_count, 0)

        # Missing active_chat_id handled gracefully
        missing = self.housekeeper.handle_query("Delete this conversation", active_chat_id=None)
        self.assertFalse(missing["ok"])

    def test_delete_conversation_by_partial_title_disambiguation_and_folding(self):
        with patch.object(chat_history, "DATABASE_PATH", self.chat_db):
            chat_history.initialize()
            c_ns = chat_history.create_chat(
                [{"role": "user", "content": "Tell me details of North Star Group"}]
            )
            c_png1 = chat_history.create_chat(
                [{"role": "user", "content": "Tổng hợp báo cáo tài chính công ty PNG"}]
            )
            c_png2 = chat_history.create_chat(
                [{"role": "user", "content": "Phân tích bảng số liệu PNG 2025"}]
            )

        # Single match with space-collapsed query
        preview_ns = self.housekeeper.handle_query("Delete conversation northstar")
        self.assertTrue(preview_ns["ok"])
        self.assertIn("Delete Conversation Preview", preview_ns["answer"])
        self.assertEqual(len(preview_ns["clarification_options"]), 2)
        done_ns = self.housekeeper.handle_query(preview_ns["clarification_options"][0]["question"])
        self.assertTrue(done_ns["ok"])
        self.assertEqual(
            done_ns["deleted_chats"],
            [{"id": c_ns, "title": "Tell me details of North Star Group"}],
        )

        # Vietnamese diacritic-insensitive single match
        preview_bc = self.housekeeper.handle_query("Xóa cuộc trò chuyện bao cao")
        self.assertTrue(preview_bc["ok"])
        self.assertIn("Tổng hợp báo cáo tài chính", preview_bc["answer"])

        # Multiple matches -> disambiguation options (id:<chat_id> + delete all)
        disambig = self.housekeeper.handle_query("Xóa cuộc trò chuyện PNG")
        self.assertTrue(disambig["ok"])
        self.assertIn("Tìm thấy **2**", disambig["answer"])
        self.assertEqual(len(disambig["clarification_options"]), 3)
        pick_q = disambig["clarification_options"][0]["question"]
        self.assertIn("id:", pick_q)
        delete_all_q = disambig["clarification_options"][-1]["question"]
        self.assertIn("Xóa tất cả cuộc trò chuyện", delete_all_q)

        # Picking one disambiguation option opens preview -> confirm deletes only that one
        one_preview = self.housekeeper.handle_query(pick_q)
        self.assertIn("Xem trước xóa cuộc trò chuyện", one_preview["answer"])
        one_done = self.housekeeper.handle_query(one_preview["clarification_options"][0]["question"])
        self.assertTrue(one_done["ok"])
        self.assertEqual(len(one_done["deleted_chat_ids"]), 1)
        remaining = chat_history.list_chats_oldest(database_path=self.chat_db)
        self.assertEqual(len(remaining), 1)
        self.assertIn(remaining[0]["id"], {c_png1, c_png2})

        # Delete all remaining matching conversations
        all_preview = self.housekeeper.handle_query("Xóa tất cả cuộc trò chuyện PNG")
        self.assertIn("Xem trước xóa cuộc trò chuyện", all_preview["answer"])
        all_done = self.housekeeper.handle_query(all_preview["clarification_options"][0]["question"])
        self.assertTrue(all_done["ok"])
        self.assertEqual(chat_history.list_chats_oldest(database_path=self.chat_db), [])

        # Zero matches returns helpful message + audit button
        none_resp = self.housekeeper.handle_query("Delete conversation nonexistent-xyz")
        self.assertFalse(none_resp["ok"])
        self.assertEqual(len(none_resp["clarification_options"]), 1)

    def test_pipeline_query_routes_to_housekeeper_and_refreshes(self):
        self._create_and_approve("pipe_old.pdf", "P-1", "finance", "2026-01-01T00:00:00+00:00")
        with patch.object(chat_history, "DATABASE_PATH", self.chat_db):
            chat_history.initialize()
            active_id = chat_history.create_chat([{"role": "user", "content": "Hello"}])
        pipeline = object.__new__(RAGPipeline)
        pipeline.dataset_sql = Mock()
        pipeline.dataset_sql.answer.return_value = None
        pipeline.upload_store = self.store
        pipeline.housekeeper = self.housekeeper
        pipeline.refresh_knowledge = Mock()

        with patch("src.agent.rag.pipeline.apply_approved_policy_cases"), \
             patch("src.agent.rag.pipeline.apply_approved_edge_cases"), \
             patch("src.agent.rag.pipeline.guard_input", return_value=None), \
             patch("src.agent.rag.pipeline.parse_learn_it_command", return_value=None):
            preview = pipeline.query("Clean oldest 1 record")
            self.assertTrue(preview["fast_path"])
            self.assertEqual(preview["sources"], ["housekeeper"])
            confirm_q = preview["clarification_options"][0]["question"]
            done = pipeline.query(confirm_q)
            self.assertTrue(done["ok"])
            self.assertEqual(self.knowledge_refreshed, 1)

            chat_preview = pipeline.query("Xóa cuộc trò chuyện này", chat_id=active_id)
            self.assertTrue(chat_preview["fast_path"])
            self.assertEqual(chat_preview["sources"], ["housekeeper"])
            chat_done = pipeline.query(
                chat_preview["clarification_options"][0]["question"], chat_id=active_id
            )
            self.assertTrue(chat_done["ok"])
            self.assertEqual(chat_done["deleted_chat_ids"], [active_id])


if __name__ == "__main__":
    unittest.main()
