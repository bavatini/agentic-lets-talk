import os
import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from src.api import chat_history
from src.agent import issue_logging, settings


ROOT = Path(__file__).resolve().parents[1]


class ProjectStructureTests(unittest.TestCase):
    def test_imports_keep_project_data_paths(self):
        self.assertEqual(settings.BASE_DIR, ROOT)
        self.assertEqual(settings.PROMPTS_DIR, ROOT / "data" / "prompts")
        self.assertEqual(chat_history.DATABASE_PATH, ROOT / "data" / "chat_history.sqlite3")
        self.assertEqual(issue_logging.ISSUE_LOG_PATH, ROOT / "issue.log")

    def test_api_query_log_is_under_data(self):
        from src.api.conn import LOG_FILE

        self.assertEqual(LOG_FILE, ROOT / "data" / "query_log.jsonl")

    def test_port_defaults_and_overrides(self):
        managed_keys = {
            "API_HOST",
            "FRONTEND_HOST",
            "API_PORT",
            "STREAMLIT_PORT",
            "API_URL",
            "FRONTEND_URL",
        }
        clean_env = {k: v for k, v in os.environ.items() if k not in managed_keys}
        with patch.dict("os.environ", clean_env, clear=True):
            self.assertEqual(settings.get_api_host(), "bavatini-api")
            self.assertEqual(settings.get_frontend_host(), "bavatini-lets-talk")
            self.assertEqual(settings.get_api_port(), 8001)
            self.assertEqual(settings.get_streamlit_port(), 8501)
            self.assertEqual(settings.get_api_url(), "http://bavatini-api:8001")
            self.assertEqual(settings.get_frontend_url(), "http://bavatini-lets-talk:8501")

        with patch.dict(
            "os.environ",
            {
                "API_HOST": "custom-api",
                "FRONTEND_HOST": "custom-ui",
                "API_PORT": "8090",
                "STREAMLIT_PORT": "8509",
            },
            clear=False,
        ):
            self.assertEqual(settings.get_api_host(), "custom-api")
            self.assertEqual(settings.get_frontend_host(), "custom-ui")
            self.assertEqual(settings.get_api_port(), 8090)
            self.assertEqual(settings.get_streamlit_port(), 8509)
            self.assertEqual(settings.get_api_url(), "http://custom-api:8090")
            self.assertEqual(settings.get_frontend_url(), "http://custom-ui:8509")

        with patch.dict(
            "os.environ",
            {
                "API_URL": "http://api.example:9000/",
                "FRONTEND_URL": "http://ui.example:9500/",
            },
            clear=False,
        ):
            self.assertEqual(settings.get_api_url(), "http://api.example:9000")
            self.assertEqual(settings.get_frontend_url(), "http://ui.example:9500")

        for bad_port in ("abc", "70000", "0"):
            with patch.dict("os.environ", {"API_PORT": bad_port}, clear=False):
                with self.assertRaises(ValueError):
                    settings.get_api_port()

    def _run_main_with_env(self, overrides: dict[str, str]):
        managed_keys = {
            "API_HOST",
            "FRONTEND_HOST",
            "API_PORT",
            "STREAMLIT_PORT",
            "API_URL",
            "FRONTEND_URL",
        }
        env = {k: v for k, v in os.environ.items() if k not in managed_keys}
        env.update(
            {
                "LLM_API_BASE_URL": "http://example.test",
                "LLM_MODEL": "test",
                **overrides,
            }
        )
        fake_proc = Mock(pid=12345)
        fake_proc.poll.return_value = None
        with patch.dict("os.environ", env, clear=True), \
             patch("dotenv.load_dotenv"), \
             patch("src.agent.issue_logging.get_issue_logger", return_value=Mock()), \
             patch("socket.create_connection", side_effect=OSError("not listening")), \
             patch("subprocess.Popen", return_value=fake_proc) as popen, \
             patch("subprocess.run", return_value=Mock(returncode=0)), \
             patch("urllib.request.urlopen") as urlopen, \
             patch("time.sleep", side_effect=[None, KeyboardInterrupt]), \
             patch("webbrowser.open") as browser, \
             patch("builtins.print"):
            runpy.run_path(str(ROOT / "main.py"), run_name="__main__")
        return popen, urlopen, browser

    def test_main_starts_api_and_frontend(self):
        popen, urlopen, browser = self._run_main_with_env({})

        self.assertEqual(popen.call_count, 2)
        api_cmd = popen.call_args_list[0].args[0]
        ui_cmd = popen.call_args_list[1].args[0]
        self.assertEqual(api_cmd[:4], [
            sys.executable, "-m", "uvicorn", "src.api.conn:app",
        ])
        self.assertEqual(api_cmd[api_cmd.index("--port") : api_cmd.index("--port") + 2], [
            "--port", "8001",
        ])
        self.assertEqual(ui_cmd[:5], [
            sys.executable, "-m", "streamlit", "run",
            str(ROOT / "src" / "frontend" / "index.py"),
        ])
        self.assertEqual(
            ui_cmd[ui_cmd.index("--server.port") : ui_cmd.index("--server.port") + 2],
            ["--server.port", "8501"],
        )
        self.assertEqual(
            ui_cmd[
                ui_cmd.index("--browser.serverAddress") : ui_cmd.index("--browser.serverAddress") + 2
            ],
            ["--browser.serverAddress", "bavatini-lets-talk"],
        )
        urlopen.assert_called_once_with("http://bavatini-api:8001/health", timeout=2)
        browser.assert_called_once_with("http://bavatini-lets-talk:8501")

    def test_main_respects_port_env_overrides(self):
        popen, urlopen, browser = self._run_main_with_env(
            {
                "API_HOST": "custom-api",
                "FRONTEND_HOST": "custom-ui",
                "API_PORT": "8090",
                "STREAMLIT_PORT": "8509",
            }
        )

        api_cmd = popen.call_args_list[0].args[0]
        ui_cmd = popen.call_args_list[1].args[0]
        self.assertEqual(api_cmd[api_cmd.index("--port") : api_cmd.index("--port") + 2], [
            "--port", "8090",
        ])
        self.assertEqual(
            ui_cmd[ui_cmd.index("--server.port") : ui_cmd.index("--server.port") + 2],
            ["--server.port", "8509"],
        )
        self.assertEqual(
            ui_cmd[
                ui_cmd.index("--browser.serverAddress") : ui_cmd.index("--browser.serverAddress") + 2
            ],
            ["--browser.serverAddress", "custom-ui"],
        )
        urlopen.assert_called_once_with("http://custom-api:8090/health", timeout=2)
        browser.assert_called_once_with("http://custom-ui:8509")


if __name__ == "__main__":
    unittest.main()
