import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from edge_tts.exceptions import NoAudioReceived
from fastapi.testclient import TestClient

from src.api.tts_service import LocalTTSProvider


class TTSCacheTests(unittest.TestCase):
    def test_cache_path_is_in_project_data_from_another_working_directory(self):
        project_dir = Path(__file__).resolve().parents[1]
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(project_dir)
        with tempfile.TemporaryDirectory() as working_dir:
            result = subprocess.run(
                [sys.executable, "-c", "from src.api.tts_service import CACHE_DIR; print(CACHE_DIR)"],
                cwd=working_dir,
                env=environment,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertEqual(Path(result.stdout.strip()), project_dir / "data" / "tts_cache")
            self.assertFalse((Path(working_dir) / "tts_cache").exists())


class TTSAPITests(unittest.TestCase):
    def setUp(self):
        from src.api.conn import app

        self.cache_temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.cache_temp.cleanup)
        self.cache_dir = Path(self.cache_temp.name)
        patcher = patch("src.api.tts_service.CACHE_DIR", self.cache_dir)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = TestClient(app)

    def test_synthesizes_cleaned_text_with_selected_voice_and_speed(self):
        async def audio(*args):
            yield b"first"
            yield b"second"

        provider = Mock()
        provider.media_type.return_value = "audio/mpeg"
        provider.stream.side_effect = audio
        with patch("src.api.conn.get_tts_provider", return_value=provider):
            response = self.client.post(
                "/tts",
                json={"text": "**Hello** [world](https://example.com)", "voice": "vi-VN-HoaiMyNeural", "speed": 1.25},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "audio/mpeg")
        self.assertEqual(response.content, b"firstsecond")
        provider.stream.assert_called_once_with("Hello world", "vi-VN-HoaiMyNeural", 1.25)

    def test_tts_endpoint_cleans_multi_bullet_markdown(self):
        async def audio(*args):
            yield b"audio"

        markdown = (
            "* **Tài chính:**\n"
            "  * Doanh thu tăng 15%;\n"
            "  * Lợi nhuận tăng 10%;\n"
            "- **Vận hành:**\n"
            "  • Mở rộng 2 kho hàng\n"
            "  • Giảm thời gian giao hàng"
        )
        provider = Mock()
        provider.media_type.return_value = "audio/mpeg"
        provider.stream.side_effect = audio
        with patch("src.api.conn.get_tts_provider", return_value=provider):
            response = self.client.post("/tts", json={"text": markdown})

        self.assertEqual(response.status_code, 200)
        provider.stream.assert_called_once_with(
            "Tài chính: Doanh thu tăng 15%. Lợi nhuận tăng 10%. Vận hành: Mở rộng 2 kho hàng. Giảm thời gian giao hàng",
            "vi-VN-HoaiMyNeural",
            0.9,
        )

    def test_rejects_empty_text_and_invalid_speed(self):
        for payload in (
            {"text": "  "},
            {"text": "***"},
            {"text": "Hello", "speed": 0.4},
            {"text": "Hello", "speed": 2.1},
        ):
            with self.subTest(payload=payload):
                self.assertEqual(self.client.post("/tts", json=payload).status_code, 422)

    def test_uses_default_voice_and_speed(self):
        async def audio(*args):
            yield b"audio"

        provider = Mock()
        provider.media_type.return_value = "audio/mpeg"
        provider.stream.side_effect = audio
        with patch("src.api.conn.get_tts_provider", return_value=provider):
            response = self.client.post("/tts", json={"text": "Hello"})
        self.assertEqual(response.status_code, 200)
        provider.stream.assert_called_once_with("Hello", "en-US-AriaNeural", 0.9)

    def test_auto_selects_vietnamese_voice_and_keeps_english_default(self):
        async def audio(*args):
            yield b"audio"

        for text in (
            "Xin chào! Mình là trợ lý thông minh luôn sẵn sàng hỗ trợ.",
            "Xin chào!",
            "Doanh thu tăng 15%.",
            "Không có gì! Tôi có thể giúp gì thêm cho bạn?",
        ):
            provider = Mock()
            provider.media_type.return_value = "audio/mpeg"
            provider.stream.side_effect = audio
            with self.subTest(text=text), patch(
                "src.api.conn.get_tts_provider", return_value=provider
            ):
                response = self.client.post("/tts", json={"text": text})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers.get("x-tts-voice"), "vi-VN-HoaiMyNeural")
            provider.stream.assert_called_once_with(text, "vi-VN-HoaiMyNeural", 0.9)

        for english_text in (
            "Here is a résumé from the café.",
            "The uploaded document titled Báo cáo lists quarterly numbers for every single regional office.",
        ):
            provider = Mock()
            provider.media_type.return_value = "audio/mpeg"
            provider.stream.side_effect = audio
            with self.subTest(text=english_text), patch(
                "src.api.conn.get_tts_provider", return_value=provider
            ):
                response = self.client.post("/tts", json={"text": english_text})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers.get("x-tts-voice"), "en-US-AriaNeural")
            provider.stream.assert_called_once_with(
                english_text, "en-US-AriaNeural", 0.9
            )

    def test_explicit_voice_and_env_override_for_vietnamese_tts(self):
        async def audio(*args):
            yield b"audio"

        provider = Mock()
        provider.media_type.return_value = "audio/mpeg"
        provider.stream.side_effect = audio
        with patch("src.api.conn.get_tts_provider", return_value=provider):
            response = self.client.post(
                "/tts",
                json={"text": "Xin chào bạn!", "voice": "en-US-GuyNeural"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers.get("x-tts-voice"), "en-US-GuyNeural")
        provider.stream.assert_called_once_with("Xin chào bạn!", "en-US-GuyNeural", 0.9)

        provider2 = Mock()
        provider2.media_type.return_value = "audio/mpeg"
        provider2.stream.side_effect = audio
        with patch.dict(os.environ, {"TTS_VI_VOICE": "vi-VN-NamMinhNeural"}), patch(
            "src.api.conn.get_tts_provider", return_value=provider2
        ):
            response2 = self.client.post("/tts", json={"text": "Tạm biệt bạn nhé!"})
        self.assertEqual(response2.status_code, 200)
        self.assertEqual(response2.headers.get("x-tts-voice"), "vi-VN-NamMinhNeural")
        provider2.stream.assert_called_once_with(
            "Tạm biệt bạn nhé!", "vi-VN-NamMinhNeural", 0.9
        )

    def test_reports_provider_failure_before_streaming(self):
        async def failed_audio(*args):
            raise NoAudioReceived("provider failure")
            yield b""

        provider = Mock()
        provider.stream.side_effect = failed_audio
        with patch("src.api.conn.get_tts_provider", return_value=provider):
            response = self.client.post("/tts", json={"text": "Hello"})
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json()["detail"], "The TTS service is unavailable.")

    def test_reports_unimplemented_local_backend(self):
        with patch("src.api.conn.get_tts_provider", return_value=LocalTTSProvider()):
            response = self.client.post("/tts", json={"text": "Hello"})
        self.assertEqual(response.status_code, 503)

    def test_reports_empty_audio(self):
        async def empty_audio(*args):
            if False:
                yield b""

        provider = Mock()
        provider.stream.side_effect = empty_audio
        with patch("src.api.conn.get_tts_provider", return_value=provider):
            response = self.client.post("/tts", json={"text": "Hello"})
        self.assertEqual(response.status_code, 502)

    def test_caches_completed_audio_and_serves_repeat_from_disk(self):
        async def audio(*args):
            yield b"first-"
            yield b"second"

        provider = Mock()
        provider.media_type.return_value = "audio/mpeg"
        provider.stream.side_effect = audio
        with patch("src.api.conn.get_tts_provider", return_value=provider):
            first = self.client.post("/tts", json={"text": "Cache this line"})
            second = self.client.post("/tts", json={"text": "Cache this line"})

        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.headers.get("x-tts-cache"), "MISS")
        self.assertEqual(first.content, b"first-second")
        self.assertEqual(second.status_code, 200)
        self.assertEqual(second.headers.get("x-tts-cache"), "HIT")
        self.assertEqual(second.content, b"first-second")
        self.assertEqual(provider.stream.call_count, 1)
        cached_files = list(self.cache_dir.glob("*.mp3"))
        self.assertEqual(len(cached_files), 1)
        self.assertEqual(cached_files[0].read_bytes(), b"first-second")

    def test_does_not_cache_mid_stream_failure(self):
        async def broken_audio(*args):
            yield b"partial"
            raise NoAudioReceived("mid-stream failure")

        provider = Mock()
        provider.media_type.return_value = "audio/mpeg"
        provider.stream.side_effect = broken_audio
        with patch("src.api.conn.get_tts_provider", return_value=provider):
            with self.assertRaises(NoAudioReceived):
                self.client.post("/tts", json={"text": "Broken stream"})

        self.assertEqual(list(self.cache_dir.glob("*.mp3")), [])
        self.assertEqual(list(self.cache_dir.glob("*.tmp")), [])

    def test_prunes_least_recently_used_entries_when_over_limit(self):
        import time
        from src.api.tts_service import save_cache_bytes, touch_cache_entry

        p1 = self.cache_dir / "one.mp3"
        p2 = self.cache_dir / "two.mp3"
        p3 = self.cache_dir / "three.mp3"
        self.assertTrue(save_cache_bytes(p1, b"1" * 10, max_bytes=100, max_files=2))
        time.sleep(0.02)
        self.assertTrue(save_cache_bytes(p2, b"2" * 10, max_bytes=100, max_files=2))
        time.sleep(0.02)
        touch_cache_entry(p1)
        time.sleep(0.02)
        self.assertTrue(save_cache_bytes(p3, b"3" * 10, max_bytes=100, max_files=2))
        self.assertTrue(p1.exists())
        self.assertFalse(p2.exists())
        self.assertTrue(p3.exists())

        p4 = self.cache_dir / "four.mp3"
        time.sleep(0.02)
        self.assertTrue(save_cache_bytes(p4, b"4" * 15, max_bytes=20, max_files=10))
        self.assertFalse(p1.exists())
        self.assertFalse(p3.exists())
        self.assertTrue(p4.exists())

        p_huge = self.cache_dir / "huge.mp3"
        self.assertFalse(save_cache_bytes(p_huge, b"x" * 25, max_bytes=20, max_files=10))
        self.assertFalse(p_huge.exists())


class ChatTTSHelperTests(unittest.TestCase):
    def test_split_answer_and_sources_extracts_sources_and_cleans_speech(self):
        from src.frontend.components.converse import split_answer_and_sources
        from src.frontend.components.ui import API_URL

        source_links = {
            "DOCUMENT 01": {
                "filename": "doc01.pdf",
                "record_key": "DOCUMENT 01",
                "url": "/datasets/imports/imp-01/file",
            }
        }
        answer = (
            "Price is $10 today.\n"
            "- **Operations**: Wants capacity.\n\n"
            "Source: [DOCUMENT 01 | Overview], legacy_note"
        )
        body_md, source_items, speakable = split_answer_and_sources(answer, source_links)

        self.assertNotIn("Source:", body_md)
        self.assertIn(r"\$10", body_md)
        self.assertEqual(
            source_items,
            [
                {
                    "label": "DOCUMENT 01",
                    "url": f"{API_URL}/datasets/imports/imp-01/file",
                },
                {"label": "legacy_note", "url": ""},
            ],
        )
        self.assertEqual(speakable, "Price is $10 today. Operations: Wants capacity.")
        self.assertNotIn("Source:", speakable)

    def test_split_answer_and_sources_handles_answer_without_source(self):
        from src.frontend.components.converse import split_answer_and_sources

        body_md, source_items, speakable = split_answer_and_sources(
            "Simple answer without citations."
        )
        self.assertEqual(body_md, "Simple answer without citations.")
        self.assertEqual(source_items, [])
        self.assertEqual(speakable, "Simple answer without citations.")

    def test_prepare_tts_text_cleans_markdown_and_truncates(self):
        from src.frontend.components.converse import prepare_tts_text

        raw = (
            "Intro [Docs](https://example.com) and `code`.\n"
            "```python\nprint('hi')\n```\n"
            "- First item\n"
            "+ Second item"
        )
        self.assertEqual(
            prepare_tts_text(raw),
            "Intro Docs and code. Code block omitted. First item. Second item",
        )

        long_text = ("Sentence one. " * 400).strip()
        truncated = prepare_tts_text(long_text, max_length=5000)
        self.assertLessEqual(len(truncated), 5000)
        self.assertTrue(truncated.endswith("."))

    def test_prepare_tts_text_excludes_transition_and_assumption_framing(self):
        from src.frontend.components.converse import prepare_tts_text

        northstar = (
            "Key points to remember about NorthStar Retail Group for your discussion "
            "with the sponsor include:\n\n"
            "* **Leadership and Culture:** Pragmatic and operations-focused.\n"
            "* **Stakeholder Dynamics:**\n"
            "  * **Finance:** Wants facts separated from assumptions.\n"
            "  * **Operations:** Wants more capacity.\n\n"
            "Note: This assumes no vendor delays."
        )
        spoken = prepare_tts_text(northstar)
        self.assertNotIn("Key points to remember", spoken)
        self.assertNotIn("Note:", spoken)
        self.assertIn("Leadership and Culture: Pragmatic and operations-focused.", spoken)
        self.assertIn("Stakeholder Dynamics:", spoken)
        self.assertIn("Finance: Wants facts separated from assumptions.", spoken)
        self.assertIn("Operations: Wants more capacity.", spoken)

        passage_lead = (
            'Here is the passage for "The Polar Bear":\n'
            "- Lives in the Arctic.\n"
            "- Swims well."
        )
        self.assertEqual(
            prepare_tts_text(passage_lead),
            "Lives in the Arctic. Swims well.",
        )

        assuming_lead = (
            "Assuming you mean NorthStar, here are the facts:\n\n"
            "NorthStar was founded in 2011.\n\n"
            "Let me know if you need anything else."
        )
        self.assertEqual(
            prepare_tts_text(assuming_lead),
            "NorthStar was founded in 2011.",
        )

        single_reply = "You're welcome! Let me know if you need anything else."
        self.assertEqual(prepare_tts_text(single_reply), single_reply)

    def test_prepare_tts_text_handles_nested_and_multiformat_bullets(self):
        from src.frontend.components.converse import prepare_tts_text

        nested_star = (
            "* Features\n"
            "  * Search\n"
            "  * Voice\n"
            "- Pricing\n"
            "+ Support"
        )
        self.assertEqual(
            prepare_tts_text(nested_star),
            "Features. Search. Voice. Pricing. Support",
        )

        vi_semicolon = (
            "Hoạt động kinh doanh chính của Công ty là:\n"
            "- Kinh doanh bất động sản;\n"
            "- Nhà hàng và dịch vụ ăn uống;\n"
            "- Bán buôn thực phẩm"
        )
        self.assertEqual(
            prepare_tts_text(vi_semicolon),
            "Kinh doanh bất động sản. Nhà hàng và dịch vụ ăn uống. Bán buôn thực phẩm",
        )

        unicode_and_dot = (
            "• First point\n"
            "◦ Sub point\n"
            "▪ Third point\n"
            ". Dot bullet\n"
            "1. Numbered one\n"
            "2) Numbered two\n"
            "a. Choice A\n"
            "b. Choice B"
        )
        self.assertEqual(
            prepare_tts_text(unicode_and_dot),
            "First point. Sub point. Third point. Dot bullet. Numbered one. Numbered two. a. Choice A. b. Choice B",
        )

        inline_bullets = "Danh sách: • Mục một • Mục hai • Mục ba"
        self.assertEqual(
            prepare_tts_text(inline_bullets),
            "Danh sách: Mục một. Mục hai. Mục ba",
        )

        table_md = (
            "Ban điều hành\n\n"
            "| Họ tên | Chức vụ |\n"
            "| --- | --- |\n"
            "| Ông A | Chủ tịch |\n"
            "| Bà B | Tổng Giám đốc |"
        )
        spoken_table = prepare_tts_text(table_md)
        self.assertNotIn("---", spoken_table)
        self.assertEqual(
            spoken_table,
            "Ban điều hành. Họ tên, Chức vụ. Ông A, Chủ tịch. Bà B, Tổng Giám đốc",
        )

    def test_build_answer_footer_html_is_single_line_and_escaped(self):
        from src.frontend.components.converse import build_answer_footer_html

        html = build_answer_footer_html(
            [
                {"label": "DOC <1>", "url": "http://bavatini-api:8001/doc?a=1&b=2"},
                {"label": "plain", "url": ""},
            ],
            'Say "hello" & <goodbye>',
        )
        self.assertNotIn("\n", html)
        self.assertIn("answer-footer-row", html)
        self.assertIn("DOC &lt;1&gt;", html)
        self.assertIn("http://bavatini-api:8001/doc?a=1&amp;b=2", html)
        self.assertIn("<span>plain</span>", html)
        self.assertIn("tts-controls", html)
        self.assertIn("tts-play-btn", html)
        self.assertIn("tts-rewind-btn", html)
        self.assertIn("tts-forward-btn", html)
        self.assertIn("tts-stop-btn", html)
        self.assertIn("tts-speed-btn", html)
        self.assertIn(">0.9x</button>", html)
        self.assertIn('aria-label="Voice speed 0.9x"', html)
        self.assertLess(html.index("tts-speed-btn"), html.index("tts-rewind-btn"))
        self.assertLess(html.index("tts-rewind-btn"), html.index("tts-forward-btn"))
        self.assertLess(html.index("tts-forward-btn"), html.index("tts-stop-btn"))
        self.assertLess(html.index("tts-stop-btn"), html.index("tts-play-btn"))
        self.assertIn(
            'data-tts-text="Say &quot;hello&quot; &amp; &lt;goodbye&gt;"',
            html,
        )

        no_tts_html = build_answer_footer_html([{"label": "DOC 1", "url": ""}], "")
        self.assertIn("answer-source-line", no_tts_html)
        self.assertNotIn("tts-play-btn", no_tts_html)

        self.assertEqual(build_answer_footer_html([], ""), "")

    def test_build_answer_footer_html_shows_no_information_source_when_requested(self):
        from src.frontend.components.converse import build_answer_footer_html

        fallback_html = build_answer_footer_html(
            [],
            "I don't have enough information to answer that.",
            empty_source_label="no_information",
        )
        self.assertNotIn("\n", fallback_html)
        self.assertIn(
            "<em>Source: <span>no_information</span></em>", fallback_html
        )
        self.assertIn("tts-play-btn", fallback_html)

        plain_html = build_answer_footer_html([], "Hello")
        self.assertIn("answer-source-line--empty", plain_html)
        self.assertNotIn("no_information", plain_html)

        underscore_html = build_answer_footer_html(
            [], "Hello!", empty_source_label="__"
        )
        self.assertNotIn("\n", underscore_html)
        self.assertIn("<em>Source: <span>__</span></em>", underscore_html)
        self.assertIn("tts-play-btn", underscore_html)

    def test_build_user_question_html_is_single_line_and_escaped(self):
        from src.frontend.components.converse import build_user_question_html

        raw = 'Can you explain "A" & <B>?\r\nLine 2'
        html = build_user_question_html(raw)
        self.assertNotIn("\n", html)
        self.assertNotIn("\r", html)
        self.assertIn("user-question-block", html)
        self.assertIn(
            '<div class="user-question">Can you explain &quot;A&quot; &amp; &lt;B&gt;?&#10;Line 2</div>',
            html,
        )
        self.assertIn("user-reuse-btn", html)
        self.assertIn(
            'data-reuse-question="Can you explain &quot;A&quot; &amp; &lt;B&gt;?&#10;Line 2"',
            html,
        )


class LanguageAbilityEdgeCaseTests(unittest.TestCase):
    def test_supported_languages_return_fast_path_yes(self):
        from src.agent.rag.edge_cases import short_circuit_question
        from src.frontend.components.converse import split_answer_and_sources

        for prompt, expected in (
            ("Can you speak Vietnamese?", "Yes, I can speak Vietnamese!"),
            ("Can you speak French?", "Yes, I can speak French!"),
            ("Do you speak Japanese?", "Yes, I can speak Japanese!"),
            ("Can you speak Mandarin?", "Yes, I can speak Chinese!"),
        ):
            with self.subTest(prompt=prompt):
                result = short_circuit_question(prompt)
                self.assertIsNotNone(result)
                self.assertTrue(result["fast_path"])
                self.assertEqual(result["sources"], ["text_to_speech"])
                self.assertIn(expected, result["answer"])
                self.assertIn("Source: text_to_speech", result["answer"])
                _, sources, speakable = split_answer_and_sources(result["answer"])
                self.assertEqual(sources, [{"label": "text_to_speech", "url": ""}])
                self.assertNotIn("Source:", speakable)

    def test_unsupported_languages_explain_not_learned_yet(self):
        from src.agent.rag.edge_cases import short_circuit_question

        for prompt, language in (
            ("Can you speak Klingon?", "Klingon"),
            ("Can you speak Latin?", "Latin"),
            ("Could you speak Esperanto please?", "Esperanto"),
        ):
            with self.subTest(prompt=prompt):
                result = short_circuit_question(prompt)
                self.assertIsNotNone(result)
                self.assertTrue(result["fast_path"])
                self.assertEqual(result["sources"], ["text_to_speech"])
                self.assertIn(f"can't speak {language}", result["answer"])
                self.assertIn("learn it and update later", result["answer"])
                self.assertIn("Source: text_to_speech", result["answer"])

    def test_non_language_speak_questions_are_not_intercepted(self):
        from src.agent.rag.edge_cases import short_circuit_question

        for prompt in (
            "Can you speak faster?",
            "Can you speak about NorthStar?",
            "Can you speak to me?",
        ):
            with self.subTest(prompt=prompt):
                self.assertIsNone(short_circuit_question(prompt))


class EdgeTTSProviderTests(unittest.IsolatedAsyncioTestCase):
    async def test_prefers_ipv4_connector_and_closes_it(self):
        import socket
        from unittest.mock import AsyncMock
        from src.api.tts_service import EdgeTTSProvider

        created = []

        def fake_connector(family):
            conn = Mock()
            conn.family = family
            conn.close = AsyncMock()
            created.append(conn)
            return conn

        async def fake_stream():
            yield {"type": "audio", "data": b"mp3-bytes"}

        mock_comm = Mock()
        mock_comm.stream.side_effect = fake_stream
        provider = EdgeTTSProvider(retry_delay=0)

        with patch.object(provider, "_create_connector", side_effect=fake_connector), patch(
            "src.api.tts_service.edge_tts.Communicate", return_value=mock_comm
        ) as comm_cls:
            chunks = [chunk async for chunk in provider.stream("Xin chào", "", 0.9)]

        self.assertEqual(chunks, [b"mp3-bytes"])
        self.assertEqual([c.family for c in created], [socket.AF_INET])
        comm_cls.assert_called_once()
        self.assertIs(comm_cls.call_args.kwargs["connector"], created[0])
        self.assertEqual(comm_cls.call_args.kwargs["voice"], "vi-VN-HoaiMyNeural")
        created[0].close.assert_awaited_once()

    async def test_retries_transient_errors_and_falls_back_to_unspec(self):
        import socket
        from unittest.mock import AsyncMock
        from aiohttp import ClientConnectorError
        from edge_tts.exceptions import ConnectionClosedBeforeAudio
        from src.api.tts_service import EdgeTTSProvider

        created = []

        def fake_connector(family):
            conn = Mock()
            conn.family = family
            conn.close = AsyncMock()
            created.append(conn)
            return conn

        conn_key = Mock(host="speech.platform.bing.com", port=443, is_ssl=True, ssl=None)
        conn_err = ClientConnectorError(conn_key, ConnectionResetError(64, "reset"))
        closed_err = ConnectionClosedBeforeAudio("closed", close_code=1006, received=())

        call_count = 0

        def fake_communicate(**kwargs):
            nonlocal call_count
            call_count += 1
            attempt = call_count
            comm = Mock()

            async def _gen():
                if attempt == 1:
                    raise conn_err
                if attempt == 2:
                    raise closed_err
                yield {"type": "audio", "data": b"recovered"}

            comm.stream.side_effect = _gen
            return comm

        provider = EdgeTTSProvider(retry_delay=0)
        with patch.dict(os.environ, {"TTS_IP_FAMILY": "ipv4"}), patch.object(
            provider, "_create_connector", side_effect=fake_connector
        ), patch(
            "src.api.tts_service.edge_tts.Communicate", side_effect=fake_communicate
        ):
            chunks = [chunk async for chunk in provider.stream("Xin chào", "", 0.9)]

        self.assertEqual(chunks, [b"recovered"])
        self.assertEqual(
            [c.family for c in created],
            [socket.AF_INET, socket.AF_INET, socket.AF_UNSPEC],
        )
        for conn in created:
            conn.close.assert_awaited_once()

    async def test_does_not_retry_after_audio_already_yielded(self):
        from unittest.mock import AsyncMock
        from src.api.tts_service import EdgeTTSProvider

        created = []

        def fake_connector(family):
            conn = Mock()
            conn.family = family
            conn.close = AsyncMock()
            created.append(conn)
            return conn

        async def partial_stream():
            yield {"type": "audio", "data": b"part1"}
            raise ConnectionResetError("socket dropped")

        mock_comm = Mock()
        mock_comm.stream.side_effect = partial_stream
        provider = EdgeTTSProvider(retry_delay=0)

        with patch.object(provider, "_create_connector", side_effect=fake_connector), patch(
            "src.api.tts_service.edge_tts.Communicate", return_value=mock_comm
        ) as comm_cls:
            received = []
            with self.assertRaises(ConnectionResetError):
                async for chunk in provider.stream("Hello", "", 0.9):
                    received.append(chunk)

        self.assertEqual(received, [b"part1"])
        comm_cls.assert_called_once()
        created[0].close.assert_awaited_once()

    async def test_does_not_retry_value_error(self):
        from unittest.mock import AsyncMock
        from src.api.tts_service import EdgeTTSProvider

        created = []

        def fake_connector(family):
            conn = Mock()
            conn.family = family
            conn.close = AsyncMock()
            created.append(conn)
            return conn

        provider = EdgeTTSProvider(retry_delay=0)
        with patch.object(provider, "_create_connector", side_effect=fake_connector), patch(
            "src.api.tts_service.edge_tts.Communicate", side_effect=ValueError("bad voice")
        ) as comm_cls:
            with self.assertRaises(ValueError):
                async for _ in provider.stream("Hello", "bad", 0.9):
                    pass

        comm_cls.assert_called_once()
        created[0].close.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
