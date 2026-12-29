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
            "MAX_UPLOAD_MB",
            "FRONTEND_MAX_UPLOAD_MB",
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
                "MAX_UPLOAD_MB": "80",
                "FRONTEND_MAX_UPLOAD_MB": "300",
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

    def test_max_upload_mb_defaults_and_overrides(self):
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"MAX_UPLOAD_MB", "FRONTEND_MAX_UPLOAD_MB"}
        }
        with patch.dict("os.environ", clean_env, clear=True):
            self.assertEqual(settings.get_max_upload_mb(), 50)
            self.assertEqual(settings.get_frontend_max_upload_mb(), 200)
        with patch.dict(
            "os.environ",
            {"MAX_UPLOAD_MB": "80", "FRONTEND_MAX_UPLOAD_MB": "300"},
            clear=False,
        ):
            self.assertEqual(settings.get_max_upload_mb(), 80)
            self.assertEqual(settings.get_frontend_max_upload_mb(), 300)
        for bad_limit in ("0", "201", "abc"):
            with patch.dict("os.environ", {"MAX_UPLOAD_MB": bad_limit}, clear=False):
                with self.assertRaises(ValueError):
                    settings.get_max_upload_mb()
        for bad_fe_limit in ("0", "1001", "abc"):
            with patch.dict(
                "os.environ", {"FRONTEND_MAX_UPLOAD_MB": bad_fe_limit}, clear=False
            ):
                with self.assertRaises(ValueError):
                    settings.get_frontend_max_upload_mb()

    def _run_main_with_env(self, overrides: dict[str, str]):
        managed_keys = {
            "API_HOST",
            "FRONTEND_HOST",
            "API_PORT",
            "STREAMLIT_PORT",
            "API_URL",
            "FRONTEND_URL",
            "MAX_UPLOAD_MB",
            "FRONTEND_MAX_UPLOAD_MB",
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
                ui_cmd.index("--server.maxUploadSize") : ui_cmd.index("--server.maxUploadSize") + 2
            ],
            ["--server.maxUploadSize", "200"],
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
                "MAX_UPLOAD_MB": "80",
                "FRONTEND_MAX_UPLOAD_MB": "300",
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
                ui_cmd.index("--server.maxUploadSize") : ui_cmd.index("--server.maxUploadSize") + 2
            ],
            ["--server.maxUploadSize", "300"],
        )
        self.assertEqual(
            ui_cmd[
                ui_cmd.index("--browser.serverAddress") : ui_cmd.index("--browser.serverAddress") + 2
            ],
            ["--browser.serverAddress", "custom-ui"],
        )
        urlopen.assert_called_once_with("http://custom-api:8090/health", timeout=2)
        browser.assert_called_once_with("http://custom-ui:8509")

    def test_six_component_packages_alias_legacy_agent_modules(self):
        import src.agent.evaluation.runner as legacy_eval
        import src.agent.feedback.review as legacy_feedback
        import src.agent.gateway.client as legacy_gateway
        import src.agent.gateway.input_guard as legacy_guard
        import src.agent.gateway.policy_learning as legacy_policy_learn
        import src.agent.ingestion.housekeeper as legacy_hk
        import src.agent.ingestion.ocr as legacy_ocr
        import src.agent.ingestion.sql_tool as legacy_sql
        import src.agent.ingestion.store as legacy_store
        import src.agent.issue_logging as legacy_log
        import src.agent.models.llm as legacy_llm
        import src.agent.models.semantic as legacy_semantic
        import src.agent.observability.queries as legacy_obs
        import src.agent.rag.documents as legacy_docs
        import src.agent.rag.edge_cases as legacy_edge
        import src.agent.rag.edge_learning as legacy_edge_learn
        import src.agent.rag.generation as legacy_gen
        import src.agent.rag.indexer as legacy_idx
        import src.agent.rag.pipeline as legacy_pipe
        import src.agent.rag.prompts as legacy_prompts
        import src.agent.rag.retriever as legacy_ret
        import src.agent.rag_engine as legacy_engine
        import src.agent.settings as legacy_settings
        from src.core import gateway, issue_logging as core_log, llm, semantic, settings as core_settings
        from src.documents import ocr, prompt_learner, sql_tool, store
        from src.guardrails import edge_cases, edge_learning, input_guard, policy_learning
        from src.housekeeper import service as hk_service
        from src.rag import (
            documents as rag_docs,
            engine as rag_engine,
            evaluation as rag_eval,
            feedback as rag_feedback,
            generation as rag_gen,
            indexer as rag_idx,
            observability as rag_obs,
            pipeline as rag_pipe,
            retriever as rag_ret,
        )

        self.assertIs(legacy_settings, core_settings)
        self.assertIs(legacy_log, core_log)
        self.assertIs(legacy_llm, llm)
        self.assertIs(legacy_semantic, semantic)
        self.assertIs(legacy_gateway, gateway)
        self.assertIs(legacy_guard, input_guard)
        self.assertIs(legacy_edge, edge_cases)
        self.assertIs(legacy_policy_learn, policy_learning)
        self.assertIs(legacy_edge_learn, edge_learning)
        self.assertIs(legacy_ocr, ocr)
        self.assertIs(legacy_store, store)
        self.assertIs(legacy_sql, sql_tool)
        self.assertIs(legacy_prompts, prompt_learner)
        self.assertIs(legacy_hk, hk_service)
        self.assertIs(legacy_docs, rag_docs)
        self.assertIs(legacy_idx, rag_idx)
        self.assertIs(legacy_ret, rag_ret)
        self.assertIs(legacy_gen, rag_gen)
        self.assertIs(legacy_pipe, rag_pipe)
        self.assertIs(legacy_engine, rag_engine)
        self.assertIs(legacy_feedback, rag_feedback)
        self.assertIs(legacy_obs, rag_obs)
        self.assertIs(legacy_eval, rag_eval)


if __name__ == "__main__":
    unittest.main()
