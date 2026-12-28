import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from streamlit.testing.v1 import AppTest

from src.api import chat_history


class ChatTitleEditTests(unittest.TestCase):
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

    def test_update_chat_title_normalizes_truncates_and_preserves_updated_at(self):
        chat_history.initialize()
        chat_id = chat_history.create_chat(
            [{"role": "user", "content": "Original question"}]
        )
        before = chat_history.get_chat(chat_id)
        self.assertIsNotNone(before)

        updated = chat_history.update_chat_title(chat_id, "  Renamed   conversation  ")
        self.assertEqual(updated, "Renamed conversation")
        after = chat_history.get_chat(chat_id)
        self.assertEqual(after["title"], "Renamed conversation")
        self.assertEqual(after["updated_at"], before["updated_at"])

        long_title = "A" * (chat_history.MAX_CHAT_TITLE_LENGTH + 25)
        truncated = chat_history.update_chat_title(chat_id, long_title)
        self.assertEqual(len(truncated), chat_history.MAX_CHAT_TITLE_LENGTH)
        self.assertEqual(chat_history.get_chat(chat_id)["title"], truncated)

        self.assertIsNone(chat_history.update_chat_title(chat_id, "   \n\t  "))
        self.assertEqual(chat_history.get_chat(chat_id)["title"], truncated)

        self.assertIsNone(chat_history.update_chat_title("missing-id", "Valid title"))

    def test_sidebar_inline_edit_save_cancel_and_validation(self):
        chat_history.initialize()
        inactive_id = chat_history.create_chat(
            [{"role": "user", "content": "First conversation"}]
        )
        active_id = chat_history.create_chat(
            [{"role": "user", "content": "Active conversation"}]
        )
        inactive_before = chat_history.get_chat(inactive_id)
        active_before = chat_history.get_chat(active_id)

        app = AppTest.from_file(self.app_path, default_timeout=10)
        app.query_params["chat_id"] = active_id
        app.run()
        self.assertFalse(app.exception)

        # Rename inactive conversation and save.
        app.button(key=f"edit_title_{inactive_id}").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(
            app.text_input(key=f"rename_input_{inactive_id}").value,
            "First conversation",
        )
        app.text_input(key=f"rename_input_{inactive_id}").set_value(
            "  Updated   First  "
        )
        app.button(key=f"save_title_{inactive_id}").click().run()
        self.assertFalse(app.exception)
        inactive_after = chat_history.get_chat(inactive_id)
        self.assertEqual(inactive_after["title"], "Updated First")
        self.assertEqual(inactive_after["updated_at"], inactive_before["updated_at"])
        self.assertIn("Updated First", app.button(key=f"history_{inactive_id}").label)

        # Active conversation can also be edited even though history button is disabled; test Cancel.
        self.assertTrue(app.button(key=f"history_{active_id}").disabled)
        app.button(key=f"edit_title_{active_id}").click().run()
        self.assertFalse(app.exception)
        app.text_input(key=f"rename_input_{active_id}").set_value("Discarded title")
        app.button(key=f"cancel_title_{active_id}").click().run()
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state.editing_chat_id)
        self.assertEqual(chat_history.get_chat(active_id)["title"], active_before["title"])

        # Whitespace-only save keeps edit mode open and shows validation error.
        app.button(key=f"edit_title_{active_id}").click().run()
        app.text_input(key=f"rename_input_{active_id}").set_value("   ")
        app.button(key=f"save_title_{active_id}").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state.editing_chat_id, active_id)
        self.assertEqual(app.session_state.editing_chat_error, "Title cannot be empty.")
        self.assertEqual(chat_history.get_chat(active_id)["title"], active_before["title"])
        self.assertTrue(
            any("Title cannot be empty." in m.value for m in app.markdown)
        )


if __name__ == "__main__":
    unittest.main()
