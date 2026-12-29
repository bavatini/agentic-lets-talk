import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from src.agent.rag.pipeline import SPECIALIST_GUIDANCE, build_system_prompt
from src.api import chat_history
from src.api import conn as api_conn
from src.frontend.components import specialist


class SpecialistSelectorTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "history.sqlite3"
        self.path_patch = patch.object(chat_history, "DATABASE_PATH", self.db_path)
        self.path_patch.start()
        self.logger_patch = patch(
            "src.agent.issue_logging.get_issue_logger", return_value=Mock()
        )
        self.logger_patch.start()
        self.addCleanup(self.temp_dir.cleanup)
        self.addCleanup(self.path_patch.stop)
        self.addCleanup(self.logger_patch.stop)
        self.app_path = str(
            Path(__file__).resolve().parents[1] / "src" / "frontend" / "index.py"
        )

    def test_list_specialists_orders_enabled_first_and_disables_rest(self):
        self.assertEqual(
            specialist.list_specialists(),
            [
                {"id": "general", "label": "General Assistant", "enabled": True},
                {"id": "finance", "label": "Finance Assistant", "enabled": True},
                {"id": "project", "label": "Project Assistant", "enabled": False},
                {"id": "product", "label": "Product Assistant", "enabled": False},
                {"id": "marketing", "label": "Marketing Assistant", "enabled": False},
            ],
        )
        self.assertIsNone(specialist.get_specialist_by_id("project"))
        self.assertIsNone(specialist.get_specialist_by_id("product"))
        self.assertIsNone(specialist.get_specialist_by_id("marketing"))
        self.assertEqual(
            specialist.get_specialist_by_id("finance")["label"],
            "Finance Assistant",
        )

    def test_legacy_chat_history_migration_and_per_specialist_filtering(self):
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(
                """CREATE TABLE chats (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )"""
            )
            conn.execute(
                "INSERT INTO chats (id, title, created_at, updated_at) "
                "VALUES ('legacy-1', 'Legacy chat', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00')"
            )
            conn.commit()
        finally:
            conn.close()

        chat_history.initialize()
        fin_id = chat_history.create_chat(
            [{"role": "user", "content": "Finance question"}],
            specialist_id="finance",
        )
        general_chats = chat_history.list_chats("general")
        finance_chats = chat_history.list_chats("finance")
        self.assertEqual([c["id"] for c in general_chats], ["legacy-1"])
        self.assertEqual([c["id"] for c in finance_chats], [fin_id])
        self.assertEqual(chat_history.get_chat_specialist("legacy-1"), "general")
        self.assertEqual(chat_history.get_chat_specialist(fin_id), "finance")

    def test_build_system_prompt_includes_functional_guidance(self):
        base = "You are the assistant for {product_name}."
        self.assertEqual(
            build_system_prompt(base, "Let's Talk", None),
            "You are the assistant for Let's Talk.",
        )
        self.assertEqual(
            build_system_prompt(base, "Let's Talk", "General Assistant"),
            "You are the assistant for Let's Talk.",
        )
        for label in (
            "Project Assistant",
            "Product Assistant",
            "Finance Assistant",
            "Marketing Assistant",
        ):
            tailored = build_system_prompt(base, "Let's Talk", label)
            self.assertIn(f"ACTIVE SPECIALIST ROLE: {label}.", tailored)
            self.assertIn(SPECIALIST_GUIDANCE[label.casefold()], tailored)
            self.assertIn("Answer ONLY from the provided context", tailored)

    def test_api_query_forwards_specialist(self):
        engine = Mock()
        engine.model = "test-model"
        engine.query.return_value = {
            "answer": "Grounded answer",
            "sources": [],
            "ok": True,
            "confidence": 0.9,
        }
        with patch.object(api_conn, "get_engine", return_value=engine), \
             patch.object(api_conn, "log_query"), \
             patch.object(api_conn, "queue_for_review"):
            client = TestClient(api_conn.app)
            result = client.post(
                "/query",
                json={
                    "question": "Revenue trend?",
                    "category": None,
                    "specialist": "Finance Assistant",
                },
            )
        self.assertEqual(result.status_code, 200)
        engine.query.assert_called_once_with(
            "Revenue trend?",
            category=None,
            specialist="Finance Assistant",
            chat_id=None,
        )

    def test_app_specialist_menu_isolates_history_and_disables_inactive(self):
        general_resp = requests.Response()
        general_resp.status_code = 200
        general_resp._content = json.dumps(
            {
                "answer": "General answer",
                "sources": ["general_doc"],
                "confidence": 0.9,
                "latency_ms": 10,
                "ok": True,
            }
        ).encode()

        finance_resp = requests.Response()
        finance_resp.status_code = 200
        finance_resp._content = json.dumps(
            {
                "answer": "Finance answer",
                "sources": ["finance_doc"],
                "confidence": 0.9,
                "latency_ms": 12,
                "ok": True,
            }
        ).encode()

        app = AppTest.from_file(self.app_path).run()
        self.assertEqual(app.session_state.selected_specialist_id, "general")
        self.assertEqual(app.session_state.selected_specialist_label, "General Assistant")

        with patch("src.frontend.components.converse.requests.post", return_value=general_resp) as post:
            app.chat_input[0].set_value("General question").run()
        general_payload = post.call_args.kwargs["json"]
        self.assertEqual(general_payload["question"], "General question")
        self.assertIsNone(general_payload["category"])
        self.assertNotIn("specialist", general_payload)
        self.assertTrue(general_payload.get("chat_id"))
        history_btns = [b for b in app.button if b.key.startswith("history_")]
        self.assertEqual(len(history_btns), 1)
        self.assertTrue(history_btns[0].disabled)

        app.button(key="toggle_specialist_menu").click().run()
        self.assertTrue(app.session_state.specialist_menu_open)
        expected = [
            ("specialist_opt_general", "General Assistant", False),
            ("specialist_opt_finance", "Finance Assistant", False),
            ("specialist_opt_project", "Project Assistant", True),
            ("specialist_opt_product", "Product Assistant", True),
            ("specialist_opt_marketing", "Marketing Assistant", True),
        ]
        for key, label, is_disabled in expected:
            btn = app.button(key=key)
            self.assertEqual(btn.label, label)
            self.assertEqual(btn.disabled, is_disabled)

        app.button(key="specialist_opt_finance").click().run()
        self.assertFalse(app.session_state.specialist_menu_open)
        self.assertEqual(app.session_state.selected_specialist_id, "finance")
        self.assertEqual(app.session_state.selected_specialist_label, "Finance Assistant")
        self.assertEqual(app.session_state.messages, [])
        self.assertIsNone(app.session_state.current_chat_id)
        self.assertEqual(len([b for b in app.button if b.key.startswith("history_")]), 0)

        with patch("src.frontend.components.converse.requests.post", return_value=finance_resp) as post:
            app.chat_input[0].set_value("What is revenue?").run()
        self.assertFalse(app.exception)
        finance_payload = post.call_args.kwargs["json"]
        self.assertEqual(finance_payload["question"], "What is revenue?")
        self.assertIsNone(finance_payload["category"])
        self.assertEqual(finance_payload["specialist"], "Finance Assistant")
        self.assertTrue(finance_payload.get("chat_id"))
        finance_btns = [b for b in app.button if b.key.startswith("history_")]
        self.assertEqual(len(finance_btns), 1)
        self.assertTrue(finance_btns[0].disabled)

        app.button(key="toggle_specialist_menu").click().run()
        app.button(key="specialist_opt_general").click().run()
        self.assertEqual(app.session_state.selected_specialist_id, "general")
        general_btns = [b for b in app.button if b.key.startswith("history_")]
        self.assertEqual(len(general_btns), 1)
        self.assertFalse(general_btns[0].disabled)
        general_labels = [b.label for b in general_btns]
        self.assertTrue(any("General question" in lbl for lbl in general_labels))
        self.assertFalse(any("What is revenue?" in lbl for lbl in general_labels))
        general_btns[0].click().run()
        reopened_btns = [b for b in app.button if b.key.startswith("history_")]
        self.assertTrue(reopened_btns[0].disabled)

    def test_render_app_renders_specialist_selector_after_chat(self):
        from src.frontend import app as frontend_app

        call_order: list[str] = []
        with patch.object(frontend_app, "configure_page", side_effect=lambda: call_order.append("configure_page")), \
             patch.object(frontend_app, "initialize_state", side_effect=lambda: call_order.append("initialize_state")), \
             patch.object(frontend_app, "render_sidebar", side_effect=lambda: call_order.append("render_sidebar")), \
             patch.object(frontend_app, "render_upload_surfaces", side_effect=lambda: call_order.append("render_upload_surfaces")), \
             patch.object(frontend_app, "render_chat", side_effect=lambda: call_order.append("render_chat")), \
             patch.object(frontend_app, "render_browser_bridge", side_effect=lambda: call_order.append("render_browser_bridge")), \
             patch.object(frontend_app, "render_specialist_selector", side_effect=lambda: call_order.append("render_specialist_selector")):
            frontend_app.render_app()

        self.assertLess(call_order.index("render_chat"), call_order.index("render_specialist_selector"))
        self.assertLess(call_order.index("render_browser_bridge"), call_order.index("render_specialist_selector"))


if __name__ == "__main__":
    unittest.main()
