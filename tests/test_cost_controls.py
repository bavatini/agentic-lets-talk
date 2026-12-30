"""Unit tests for LLM/OCR cost controls, fail-fast cancellation, and local PDF text extraction."""

import asyncio
import io
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from fastapi import HTTPException
from openai import BadRequestError
from pypdf import PdfWriter

from src.core import gateway as gateway_mod
from src.core import llm as llm_mod
from src.core import settings as settings_mod
from src.documents import ocr as ocr_mod


def _make_blank_pdf(pages: int) -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _make_text_pdf(page_texts: list[str]) -> bytes:
    """Build a minimal valid PDF with selectable Type1 Helvetica text readable by pypdf."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"")  # placeholder
    pages_id = add_obj(b"")  # placeholder
    font_id = add_obj(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    )
    page_ids: list[int] = []
    for text in page_texts:
        escaped = (
            text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        )
        lines = escaped.splitlines() or [""]
        commands = ["BT", "/F1 12 Tf", "50 750 Td", "14 TL"]
        for idx, line in enumerate(lines):
            if idx == 0:
                commands.append(f"({line}) Tj")
            else:
                commands.append(f"T* ({line}) Tj")
        commands.append("ET")
        stream = "\n".join(commands).encode("latin-1")
        content_id = add_obj(
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream"
        )
        page_id = add_obj(
            (
                f"<< /Type /Page /Parent {pages_id} 0 R "
                f"/MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
                f"/Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id - 1] = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    )
    objects[catalog_id - 1] = (
        f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")
    )

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for idx, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{idx} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(out)


class TestCostControlSettingsAndClients(unittest.TestCase):
    def test_settings_defaults_and_validation(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(settings_mod.get_llm_max_retries(), 0)
            self.assertEqual(settings_mod.get_ocr_vision_detail(), "auto")
            self.assertEqual(settings_mod.get_ocr_reasoning_effort(), "none")
            self.assertEqual(settings_mod.get_ocr_max_chunks(), 25)
            self.assertTrue(settings_mod.get_ocr_pdf_text_first())

        with patch.dict(
            os.environ,
            {
                "LLM_MAX_RETRIES": "2",
                "OCR_VISION_DETAIL": "low",
                "OCR_REASONING_EFFORT": "off",
                "OCR_MAX_CHUNKS": "10",
                "OCR_PDF_TEXT_FIRST": "false",
            },
            clear=True,
        ):
            self.assertEqual(settings_mod.get_llm_max_retries(), 2)
            self.assertEqual(settings_mod.get_ocr_vision_detail(), "low")
            self.assertIsNone(settings_mod.get_ocr_reasoning_effort())
            self.assertEqual(settings_mod.get_ocr_max_chunks(), 10)
            self.assertFalse(settings_mod.get_ocr_pdf_text_first())

        with patch.dict(os.environ, {"LLM_MAX_RETRIES": "9"}, clear=True):
            with self.assertRaises(ValueError):
                settings_mod.get_llm_max_retries()
        with patch.dict(os.environ, {"OCR_VISION_DETAIL": "ultra"}, clear=True):
            with self.assertRaises(ValueError):
                settings_mod.get_ocr_vision_detail()
        with patch.dict(os.environ, {"OCR_MAX_CHUNKS": "0"}, clear=True):
            with self.assertRaises(ValueError):
                settings_mod.get_ocr_max_chunks()

    def test_llm_clients_apply_max_retries_and_ocr_overrides(self):
        with patch.dict(
            os.environ,
            {
                "LLM_API_BASE_URL": "https://example.invalid/v1",
                "LLM_API_KEY": "llm-key",
                "LLM_MODEL": "main-model",
                "OCR_MODEL": "cheap-ocr-model",
                "OCR_API_BASE_URL": "https://ocr.invalid/v1",
                "OCR_API_KEY": "ocr-key",
            },
            clear=True,
        ), patch.object(llm_mod, "OpenAI") as openai_cls:
            self.assertEqual(llm_mod.get_ocr_model_name(), "cheap-ocr-model")
            llm_mod.get_llm_client()
            llm_mod.get_ocr_llm_client()

        self.assertEqual(openai_cls.call_count, 2)
        self.assertEqual(
            openai_cls.call_args_list[0].kwargs["max_retries"], 0
        )
        self.assertEqual(
            openai_cls.call_args_list[1].kwargs["base_url"],
            "https://ocr.invalid/v1",
        )
        self.assertEqual(
            openai_cls.call_args_list[1].kwargs["api_key"], "ocr-key"
        )
        self.assertEqual(
            openai_cls.call_args_list[1].kwargs["max_retries"], 0
        )

        with patch.dict(
            os.environ,
            {"LLM_MODEL": "main-model"},
            clear=True,
        ):
            self.assertEqual(llm_mod.get_ocr_model_name(), "main-model")


class TestAIGatewayControls(unittest.TestCase):
    def _fake_response(self, content: str = "ok"):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=content),
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=120,
                completion_tokens=45,
                total_tokens=165,
                completion_tokens_details=SimpleNamespace(reasoning_tokens=12),
            ),
        )

    def test_reasoning_effort_fallback_and_usage_logging(self):
        request = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
        response = httpx.Response(400, request=request)
        bad_req = BadRequestError(
            "Unknown parameter: reasoning_effort",
            response=response,
            body={"error": {"message": "Unknown parameter: reasoning_effort"}},
        )

        client = Mock()
        client.chat.completions.create.side_effect = [
            bad_req,
            self._fake_response("first"),
            self._fake_response("second"),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            usage_path = Path(tmp) / "llm_usage.jsonl"
            with patch.object(gateway_mod, "LLM_USAGE_LOG_FILE", usage_path):
                gw = gateway_mod.AIGateway(
                    client,
                    "test-model",
                    default_reasoning_effort="none",
                    purpose="ocr",
                )
                gw.complete([{"role": "user", "content": "hi"}], 100, 0)
                gw.complete([{"role": "user", "content": "hi2"}], 100, 0)

            self.assertEqual(client.chat.completions.create.call_count, 3)
            self.assertEqual(
                client.chat.completions.create.call_args_list[0].kwargs[
                    "reasoning_effort"
                ],
                "none",
            )
            self.assertNotIn(
                "reasoning_effort",
                client.chat.completions.create.call_args_list[1].kwargs,
            )
            self.assertNotIn(
                "reasoning_effort",
                client.chat.completions.create.call_args_list[2].kwargs,
            )
            self.assertFalse(gw._supports_reasoning_effort)

            lines = [
                json.loads(line)
                for line in usage_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0]["purpose"], "ocr")
            self.assertEqual(lines[0]["model"], "test-model")
            self.assertEqual(lines[0]["prompt_tokens"], 120)
            self.assertEqual(lines[0]["completion_tokens"], 45)
            self.assertEqual(lines[0]["reasoning_tokens"], 12)
            self.assertEqual(lines[0]["total_tokens"], 165)
            self.assertEqual(lines[0]["finish_reason"], "stop")


class TestOcrFailFastAndTextFirst(unittest.TestCase):
    def test_recitation_retries_with_json_object_fallback(self):
        valid_payload = {
            "record_key": "RPT-1",
            "title": "Report",
            "category": "finance",
            "effective_date": None,
            "summary": "",
            "sections": [{"heading": "Summary", "content": "Extracted on retry."}],
            "qa_pairs": [],
        }
        gateway = Mock()
        gateway.complete.side_effect = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="content_filter: RECITATION",
                        message=SimpleNamespace(content=None),
                    )
                ]
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content=json.dumps(valid_payload)),
                    )
                ]
            ),
        ]
        doc = ocr_mod.extract_dataset_document(
            gateway,
            "report.pdf",
            "application/pdf",
            _make_blank_pdf(1),
            "finance",
        )
        self.assertEqual(gateway.complete.call_count, 2)
        self.assertEqual(
            gateway.complete.call_args_list[1].kwargs["response_format"],
            {"type": "json_object"},
        )
        self.assertEqual(doc.title, "Report")

    def test_parallel_chunks_fail_fast_and_honor_cancel_event(self):
        pdf_bytes = _make_blank_pdf(12)  # 3 chunks of 5/5/2 pages
        gateway = Mock()

        preset_cancel = threading.Event()
        preset_cancel.set()
        with self.assertRaises(ocr_mod.ExtractionCancelledError):
            ocr_mod.extract_dataset_document(
                gateway,
                "scan.pdf",
                "application/pdf",
                pdf_bytes,
                "finance",
                cancel_event=preset_cancel,
            )
        self.assertEqual(gateway.complete.call_count, 0)

        def _fail_on_first(**kwargs):
            text = kwargs["messages"][1]["content"][0]["text"]
            if "pages 1-5 of 12" in text:
                raise RuntimeError("chunk failed")
            time.sleep(0.05)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(
                            content=json.dumps(
                                {
                                    "record_key": "SCAN",
                                    "title": "Scan",
                                    "category": "finance",
                                    "effective_date": None,
                                    "summary": "",
                                    "sections": [
                                        {"heading": "S", "content": "Body."}
                                    ],
                                    "qa_pairs": [],
                                }
                            )
                        ),
                    )
                ]
            )

        gateway.complete.side_effect = _fail_on_first
        with self.assertRaisesRegex(RuntimeError, "chunk failed"):
            ocr_mod.extract_dataset_document(
                gateway,
                "scan.pdf",
                "application/pdf",
                pdf_bytes,
                "finance",
            )
        first_chunk_calls = [
            call
            for call in gateway.complete.call_args_list
            if "pages 1-5 of 12" in call.kwargs["messages"][1]["content"][0]["text"]
        ]
        self.assertEqual(len(first_chunk_calls), 1)

    def test_max_chunks_guardrail_blocks_before_calling_provider(self):
        pdf_bytes = _make_blank_pdf(16)  # 4 chunks of 5/5/5/1 pages
        gateway = Mock()
        with patch.dict(os.environ, {"OCR_MAX_CHUNKS": "2"}, clear=False):
            with self.assertRaisesRegex(ValueError, "OCR_MAX_CHUNKS=2"):
                ocr_mod.extract_dataset_document(
                    gateway,
                    "huge.pdf",
                    "application/pdf",
                    pdf_bytes,
                    "finance",
                )
        self.assertEqual(gateway.complete.call_count, 0)

    def test_vision_detail_uses_env_setting_not_hardcoded_high(self):
        payload = {
            "record_key": "IMG-1",
            "title": "Scanned",
            "category": "hr",
            "effective_date": None,
            "summary": "",
            "sections": [{"heading": "H", "content": "Text."}],
            "qa_pairs": [],
        }
        gateway = Mock()
        gateway.complete.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=json.dumps(payload)),
                )
            ]
        )
        with patch.dict(os.environ, {"OCR_VISION_DETAIL": "auto"}, clear=False):
            ocr_mod.extract_dataset_document(
                gateway, "scan.png", "image/png", b"\x89PNG", "hr"
            )
        detail = gateway.complete.call_args.kwargs["messages"][1]["content"][1][
            "image_url"
        ]["detail"]
        self.assertEqual(detail, "auto")

    def test_digital_pdf_extracts_locally_with_zero_llm_calls(self):
        page1 = (
            "Annual Report 2026\n"
            "Consolidated revenue grew strongly during fiscal year 2026 across all "
            "core operating regions and enterprise product segments worldwide."
        )
        page2 = (
            "Financial Highlights\n"
            "Operating margin expanded due to disciplined infrastructure spending, "
            "automated document processing, and lower cloud compute utilization."
        )
        pdf_bytes = _make_text_pdf([page1, page2])
        gateway = Mock()

        with patch.dict(os.environ, {"OCR_PDF_TEXT_FIRST": "true"}, clear=False):
            doc = ocr_mod.extract_dataset_document(
                gateway,
                "Report (Part 1 of 2, pp. 1-2).pdf",
                "application/pdf",
                pdf_bytes,
                "finance",
            )
        self.assertEqual(gateway.complete.call_count, 0)
        self.assertEqual(doc.title, "Annual Report 2026")
        self.assertEqual(doc.category, "finance")
        self.assertEqual(doc.record_key, "Report (Part 1 of 2, pp. 1-2)")
        self.assertIn("Consolidated revenue grew strongly", doc.sections[0].content)
        self.assertIn("Operating margin expanded", doc.sections[0].content)

        # Turning OCR_PDF_TEXT_FIRST off sends PDF to Vision OCR as before.
        payload = {
            "record_key": "RPT",
            "title": "Report",
            "category": "finance",
            "effective_date": None,
            "summary": "",
            "sections": [{"heading": "H", "content": "OCR body."}],
            "qa_pairs": [],
        }
        gateway.complete.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=json.dumps(payload)),
                )
            ]
        )
        with patch.dict(os.environ, {"OCR_PDF_TEXT_FIRST": "false"}, clear=False):
            ocr_mod.extract_dataset_document(
                gateway,
                "Report.pdf",
                "application/pdf",
                pdf_bytes,
                "finance",
            )
        self.assertEqual(gateway.complete.call_count, 1)

    def test_stage_uploaded_file_cancels_in_flight_on_disconnect(self):
        from src.api import conn
        from src.api.routers.datasets import _stage_uploaded_file

        class _FakeUpload:
            filename = "scan.txt"
            content_type = "text/plain"

            async def read(self, size: int = -1):
                return b"sample text"

        class _DisconnectingRequest:
            def __init__(self):
                self.calls = 0

            async def is_disconnected(self):
                self.calls += 1
                return self.calls >= 2

        observed_cancel = threading.Event()

        def _fake_extract(
            gateway, filename, media_type, content, category, cancel_event=None
        ):
            assert cancel_event is not None
            if cancel_event.wait(timeout=2.0):
                observed_cancel.set()
                raise ocr_mod.ExtractionCancelledError("Extraction cancelled.")
            raise AssertionError("cancel_event was not set on disconnect")

        fake_ocr_gw = Mock(name="ocr_gateway")
        fake_engine = SimpleNamespace(gateway=Mock(name="chat_gw"), ocr_gateway=fake_ocr_gw)
        with patch.object(
            conn, "extract_dataset_document", side_effect=_fake_extract
        ) as extract_mock, patch.object(
            conn, "get_engine", return_value=fake_engine
        ), patch.object(
            conn.upload_store, "create_import"
        ) as create_import:
            with self.assertRaises(HTTPException) as ctx:
                asyncio.run(
                    _stage_uploaded_file(
                        _FakeUpload(),
                        "hr",
                        allow_duplicate=True,
                        request=_DisconnectingRequest(),
                    )
                )

        self.assertEqual(ctx.exception.status_code, 499)
        self.assertTrue(observed_cancel.is_set())
        self.assertIs(extract_mock.call_args.args[0], fake_ocr_gw)
        create_import.assert_not_called()


if __name__ == "__main__":
    unittest.main()
