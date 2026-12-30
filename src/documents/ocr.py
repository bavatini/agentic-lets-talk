"""Gemini vision OCR with schema-constrained dataset extraction."""

import base64
import io
import json
import re
import threading
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError, field_validator

from src.core.gateway import parse_json_object
from src.core.issue_logging import get_issue_logger
from src.core.settings import (
    get_ocr_max_chunks,
    get_ocr_pdf_text_first,
    get_ocr_vision_detail,
)
from src.core.text_utils import (
    TABLE_SEP_CELL_PATTERN as _TABLE_SEP_CELL_PATTERN,
    format_gfm_row as _format_gfm_row,
    is_table_separator_row as _is_table_sep_row,
    normalize_markdown_bullets,
    split_pipe_cells as _split_pipe_cells,
)
from src.documents.prompt_learner import load_extraction_prompt

issue_logger = get_issue_logger()


class EmptyDocumentExtractionError(ValueError):
    """Raised when a document contains no extractable text or Q&A content."""


class ExtractionCancelledError(RuntimeError):
    """Raised when an extraction is cancelled or aborted."""


class _CancelToken:
    """Combines an optional caller cancel_event with a sibling abort_event."""

    def __init__(self, *events: threading.Event | None):
        self._events = [ev for ev in events if ev is not None]

    def is_set(self) -> bool:
        return any(ev.is_set() for ev in self._events)


class ExtractedSection(BaseModel):
    heading: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=20000)


class ExtractedQA(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field(default="", max_length=20000)


class ExtractedDatasetDocument(BaseModel):
    record_key: str = Field(min_length=1, max_length=200)
    title: str = Field(min_length=1, max_length=300)
    category: str = Field(min_length=1, max_length=100)
    effective_date: str | None = None
    summary: str = ""
    sections: list[ExtractedSection] = Field(min_length=1, max_length=100)
    qa_pairs: list[ExtractedQA] = Field(default_factory=list, max_length=500)

    @field_validator("record_key")
    @classmethod
    def clean_record_key(cls, value: str) -> str:
        cleaned = re.sub(r"\s+", " ", _normalize_unicode(value)).strip()
        if not cleaned:
            raise ValueError("record_key cannot be blank")
        return cleaned


EXTRACTION_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "record_key": {
            "type": "string",
            "description": "Stable document or policy identifier used to match updates.",
        },
        "title": {"type": "string"},
        "category": {"type": "string"},
        "effective_date": {"type": ["string", "null"]},
        "summary": {"type": "string"},
        "sections": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "heading": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["heading", "content"],
            },
        },
        "qa_pairs": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "question": {"type": "string"},
                    "answer": {"type": "string"},
                },
                "required": ["question", "answer"],
            },
        },
    },
    "required": [
        "record_key",
        "title",
        "category",
        "effective_date",
        "summary",
        "sections",
        "qa_pairs",
    ],
}

TEXT_MEDIA_TYPES = {"text/plain", "text/csv", "text/markdown"}
MAX_TEXT_INPUT = 120_000
_CORE_KEYS = {"record_key", "title", "sections", "qa_pairs", "summary"}
_SPLIT_PART_FILENAME_PATTERN = re.compile(
    r"\(Part\s+(\d+)\s+of\s+(\d+)(?:,\s*pp\.\s*[\d-]+)?\)\s*$",
    flags=re.IGNORECASE,
)
_PDF_CHUNK_MAX_PAGES = 5
_PDF_CHUNK_MAX_BYTES = 6 * 1024 * 1024
_PDF_CHUNK_TRIGGER_PAGES = 6
_PDF_CHUNK_TRIGGER_BYTES = 2 * 1024 * 1024
_PDF_CHUNK_MAX_WORKERS = 3
_PDF_TEXT_MIN_CHARS_PER_PAGE = 80
_PDF_TEXT_MIN_PAGE_RATIO = 0.7
_PDF_TEXT_MIN_TOTAL_CHARS = 120
_PDF_TEXT_MAX_GARBLED_RATIO = 0.1


def _is_clean_extracted_text(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < _PDF_TEXT_MIN_CHARS_PER_PAGE:
        return False
    garbled = sum(
        1
        for ch in stripped
        if ch == "\ufffd" or (ord(ch) < 32 and ch not in "\n\r\t")
    )
    return (garbled / len(stripped)) <= _PDF_TEXT_MAX_GARBLED_RATIO


def _extract_pdf_page_texts(content: bytes) -> list[str] | None:
    try:
        from pypdf import PdfReader
    except ImportError:
        return None
    try:
        reader = PdfReader(io.BytesIO(content))
        return [_normalize_unicode(page.extract_text() or "") for page in reader.pages]
    except Exception:
        return None


def _pages_have_usable_text(page_texts: list[str] | None) -> bool:
    if not page_texts:
        return False
    total_chars = sum(len(text.strip()) for text in page_texts)
    if total_chars < _PDF_TEXT_MIN_TOTAL_CHARS:
        return False
    clean_pages = sum(1 for text in page_texts if _is_clean_extracted_text(text))
    return (clean_pages / len(page_texts)) >= _PDF_TEXT_MIN_PAGE_RATIO


def _build_document_from_pdf_text(
    page_texts: list[str],
    filename: str,
    category: str,
    start_page: int = 1,
) -> ExtractedDatasetDocument:
    stem = _normalize_unicode(Path(filename).stem).strip() or "upload"
    non_empty_lines = [
        line.strip()
        for page in page_texts
        for line in page.splitlines()
        if line.strip()
    ]
    title = stem
    for line in non_empty_lines[:15]:
        if 3 <= len(line) <= 120 and not re.fullmatch(r"[\d\s./-]+", line):
            title = line
            break
    summary_source = re.sub(r"\s+", " ", " ".join(non_empty_lines[:20])).strip()
    summary = summary_source[:400]

    sections: list[dict] = []
    current_pages: list[str] = []
    group_start = start_page
    group_end = start_page
    current_len = 0

    def _flush() -> None:
        nonlocal current_pages, current_len
        if not current_pages:
            return
        body = "\n\n".join(current_pages).strip()
        if not body:
            current_pages = []
            current_len = 0
            return
        if len(page_texts) == 1:
            heading = title[:200]
        elif group_start == group_end:
            heading = f"Page {group_start}"
        else:
            heading = f"Pages {group_start}\u2013{group_end}"
        sections.append({"heading": heading, "content": body})
        current_pages = []
        current_len = 0

    for offset, raw_text in enumerate(page_texts):
        cleaned = raw_text.strip()
        if not cleaned:
            continue
        page_num = start_page + offset
        addition_len = len(cleaned) + (2 if current_pages else 0)
        if current_pages and (current_len + addition_len > 18000):
            _flush()
        if not current_pages:
            group_start = page_num
        group_end = page_num
        current_pages.append(cleaned)
        current_len += len(cleaned) + (2 if len(current_pages) > 1 else 0)
    _flush()

    payload = {
        "record_key": stem,
        "title": title,
        "category": category,
        "effective_date": None,
        "summary": summary,
        "sections": sections,
        "qa_pairs": [],
    }
    normalized = _normalize_extracted_payload(payload, filename, category)
    document = ExtractedDatasetDocument.model_validate(normalized)
    document.category = category
    return document


def _split_pdf_chunks(
    content: bytes,
    max_pages: int = _PDF_CHUNK_MAX_PAGES,
    max_bytes: int = _PDF_CHUNK_MAX_BYTES,
) -> list[tuple[int, int, bytes]] | None:
    """Split a large or multi-page PDF into size-bounded page-batch PDF chunks."""
    try:
        from pypdf import PdfReader, PdfWriter
    except ImportError:
        return None
    try:
        reader = PdfReader(io.BytesIO(content))
        total_pages = len(reader.pages)
    except Exception:
        return None
    should_chunk = total_pages > _PDF_CHUNK_TRIGGER_PAGES or (
        total_pages > 2 and len(content) > _PDF_CHUNK_TRIGGER_BYTES
    )
    if not should_chunk:
        return None

    def _serialize_range(start_idx: int, end_idx: int) -> list[tuple[int, int, bytes]]:
        writer = PdfWriter()
        for page_idx in range(start_idx, end_idx):
            writer.add_page(reader.pages[page_idx])
        buffer = io.BytesIO()
        writer.write(buffer)
        chunk_bytes = buffer.getvalue()
        if max_bytes > 0 and len(chunk_bytes) > max_bytes and (end_idx - start_idx) > 1:
            mid = (start_idx + end_idx) // 2
            return _serialize_range(start_idx, mid) + _serialize_range(mid, end_idx)
        return [(start_idx + 1, end_idx, chunk_bytes)]

    step = max(1, max_pages)
    chunks: list[tuple[int, int, bytes]] = []
    for start_idx in range(0, total_pages, step):
        end_idx = min(start_idx + step, total_pages)
        chunks.extend(_serialize_range(start_idx, end_idx))
    return chunks


def _merge_chunk_documents(
    chunk_docs: list[ExtractedDatasetDocument],
    filename: str,
    category: str,
) -> ExtractedDatasetDocument:
    """Deterministically merge per-chunk OCR results in page order."""
    stem = _normalize_unicode(Path(filename).stem).strip() or "upload"
    stem_cf = stem.casefold()
    record_key = chunk_docs[0].record_key
    for doc in chunk_docs:
        candidate = doc.record_key.strip()
        if candidate and candidate.casefold() != stem_cf:
            record_key = candidate
            break
    title = chunk_docs[0].title
    effective_date = next(
        (doc.effective_date for doc in chunk_docs if doc.effective_date),
        None,
    )
    summary = next(
        (doc.summary for doc in chunk_docs if (doc.summary or "").strip()),
        "",
    )

    merged_raw: list[dict] = []
    for doc in chunk_docs:
        for sec in doc.sections:
            heading = sec.heading.strip()
            content = sec.content.strip()
            if not content:
                continue
            if (
                merged_raw
                and merged_raw[-1]["heading"].strip().casefold() == heading.casefold()
            ):
                combined = f"{merged_raw[-1]['content']}\n\n{content}"
                merged_raw[-1]["content"] = normalize_markdown_bullets(
                    _normalize_markdown_tables(combined)
                )
            else:
                merged_raw.append({"heading": heading, "content": content})

    final_sections: list[dict] = []
    for item in merged_raw:
        base_heading = item["heading"][:200]
        parts = _split_text_chunks(item["content"], 20000)
        for part_idx, part in enumerate(parts, start=1):
            if len(parts) > 1:
                suffix = f" (part {part_idx})"
                part_heading = f"{base_heading[:200 - len(suffix)]}{suffix}"
            else:
                part_heading = base_heading
            if len(final_sections) < 99 or (
                len(final_sections) == 99 and len(parts) == part_idx
            ):
                final_sections.append({"heading": part_heading, "content": part})
            elif len(final_sections) < 100:
                final_sections.append({"heading": part_heading, "content": part})
            else:
                last = final_sections[-1]
                candidate = f"{last['content']}\n\n{part}"
                if len(candidate) <= 20000:
                    last["content"] = candidate
                else:
                    last["content"] = candidate[:20000]

    qa_pairs: list[dict] = []
    seen_qa: set[tuple[str, str]] = set()
    for doc in chunk_docs:
        for pair in doc.qa_pairs:
            key = (pair.question.strip(), pair.answer.strip())
            if not key[0] or key in seen_qa:
                continue
            seen_qa.add(key)
            qa_pairs.append({"question": key[0], "answer": key[1]})
            if len(qa_pairs) >= 500:
                break
        if len(qa_pairs) >= 500:
            break

    return ExtractedDatasetDocument.model_validate(
        {
            "record_key": record_key[:200],
            "title": title[:300],
            "category": category,
            "effective_date": effective_date,
            "summary": summary,
            "sections": final_sections,
            "qa_pairs": qa_pairs,
        }
    )


def _is_pipe_row(
    line: str,
    min_cols: int = 2,
    allow_unframed_two_col: bool = False,
) -> bool:
    stripped = line.strip()
    if not stripped or "|" not in stripped:
        return False
    cells = _split_pipe_cells(stripped)
    if len(cells) < min_cols:
        return False
    if stripped.startswith("|") and stripped.endswith("|"):
        return True
    if stripped.count("|") >= 2:
        return True
    return allow_unframed_two_col and stripped.count("|") == 1


def _normalize_markdown_tables(text: str) -> str:
    if "|" not in text:
        return text
    lines = text.splitlines()
    output: list[str] = []
    in_code_fence = False
    i = 0
    total = len(lines)

    while i < total:
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            output.append(line)
            i += 1
            continue
        if in_code_fence:
            output.append(line)
            i += 1
            continue

        has_next_sep = i + 1 < total and _is_table_sep_row(lines[i + 1])
        if _is_pipe_row(line, min_cols=2, allow_unframed_two_col=has_next_sep):
            header_cells = _split_pipe_cells(line)
            col_count = len(header_cells)
            confirmed = has_next_sep
            if not confirmed:
                seen_non_empty = 0
                look = i + 1
                while look < total and seen_non_empty < 2:
                    cand = lines[look]
                    if not cand.strip():
                        break
                    seen_non_empty += 1
                    if _is_pipe_row(
                        cand, min_cols=2, allow_unframed_two_col=(col_count == 2)
                    ):
                        if col_count != 2 or len(_split_pipe_cells(cand)) == 2:
                            confirmed = True
                            break
                    look += 1

            if confirmed:
                sep_cells: list[str] | None = None
                j = i + 1
                if has_next_sep:
                    sep_cells = _split_pipe_cells(lines[j])
                    j += 1
                body_rows: list[list[str]] = []
                while j < total:
                    cur = lines[j]
                    cur_stripped = cur.strip()
                    if cur_stripped.startswith("```"):
                        break
                    if not cur_stripped:
                        k = j
                        while k < total and not lines[k].strip():
                            k += 1
                        if k < total:
                            k_has_sep = k + 1 < total and _is_table_sep_row(
                                lines[k + 1]
                            )
                            if k_has_sep:
                                break
                            if (
                                _is_pipe_row(
                                    lines[k],
                                    min_cols=2,
                                    allow_unframed_two_col=(col_count == 2),
                                )
                                and len(_split_pipe_cells(lines[k])) == col_count
                            ):
                                j = k
                                continue
                            if (
                                not _is_pipe_row(lines[k])
                                and k + 1 < total
                                and _is_pipe_row(
                                    lines[k + 1],
                                    min_cols=2,
                                    allow_unframed_two_col=(col_count == 2),
                                )
                                and len(_split_pipe_cells(lines[k + 1])) == col_count
                                and not (
                                    k + 2 < total and _is_table_sep_row(lines[k + 2])
                                )
                            ):
                                j = k
                                continue
                        break
                    if _is_table_sep_row(cur):
                        j += 1
                        continue
                    if _is_pipe_row(
                        cur, min_cols=2, allow_unframed_two_col=(col_count == 2)
                    ):
                        body_rows.append(_split_pipe_cells(cur))
                        j += 1
                        continue
                    if j + 1 < total and _is_pipe_row(
                        lines[j + 1],
                        min_cols=2,
                        allow_unframed_two_col=(col_count == 2),
                    ):
                        body_rows.append([cur_stripped])
                        j += 1
                        continue
                    break

                width = max([col_count] + [len(row) for row in body_rows])
                if output and output[-1].strip() != "":
                    output.append("")
                output.append(_format_gfm_row(header_cells, width))
                if sep_cells is not None:
                    sep_row = [
                        cell if _TABLE_SEP_CELL_PATTERN.fullmatch(cell) else "---"
                        for cell in sep_cells
                    ]
                    if len(sep_row) < width:
                        sep_row.extend(["---"] * (width - len(sep_row)))
                    output.append(_format_gfm_row(sep_row[:width], width))
                else:
                    output.append(_format_gfm_row(["---"] * width, width))
                for row in body_rows:
                    output.append(_format_gfm_row(row, width))
                if j < total and lines[j].strip() != "":
                    output.append("")
                i = j
                continue

        output.append(line)
        i += 1

    return "\n".join(output)


def _extract_response_text(response) -> tuple[str, str | None]:
    choices = getattr(response, "choices", None) or []
    if not choices:
        return "", None
    choice = choices[0]
    finish_reason = getattr(choice, "finish_reason", None)
    message = getattr(choice, "message", None)
    content = getattr(message, "content", None) if message is not None else None
    if content is None:
        return "", finish_reason
    if isinstance(content, str):
        return content.strip(), finish_reason
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(getattr(item, "text", None), str):
                parts.append(item.text)
        return "\n".join(parts).strip(), finish_reason
    return str(content).strip(), finish_reason


def _normalize_unicode(value: str) -> str:
    return unicodedata.normalize("NFC", value)


def _decode_text_upload(content: bytes) -> str:
    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return _normalize_unicode(content.decode("utf-16"))
        except UnicodeDecodeError as exc:
            raise ValueError("The uploaded text document is not valid UTF-8.") from exc
    try:
        return _normalize_unicode(content.decode("utf-8-sig"))
    except UnicodeDecodeError as utf8_exc:
        if b"\x00" in content:
            raise ValueError(
                "The uploaded text document is not valid UTF-8."
            ) from utf8_exc
        try:
            return _normalize_unicode(content.decode("cp1258"))
        except UnicodeDecodeError as exc:
            raise ValueError(
                "The uploaded text document is not valid UTF-8."
            ) from exc


def _coerce_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        items = [_coerce_text(item) for item in value]
        return "\n".join(item for item in items if item)
    return _normalize_unicode(str(value)).strip()


def _split_text_chunks(text: str, max_length: int) -> list[str]:
    remaining = text.strip()
    if not remaining:
        return []
    if len(remaining) <= max_length:
        return [remaining]
    chunks: list[str] = []
    while remaining:
        if len(remaining) <= max_length:
            chunks.append(remaining)
            break
        split_at = remaining.rfind("\n", 0, max_length + 1)
        if split_at <= 0:
            split_at = remaining.rfind(" ", 0, max_length + 1)
        if split_at <= 0:
            split_at = max_length
        chunk = remaining[:split_at].strip()
        if chunk:
            chunks.append(chunk)
        remaining = remaining[split_at:].strip()
    return chunks


def _normalize_extracted_payload(
    parsed: dict, filename: str, category: str
) -> dict:
    payload = parsed
    if not any(key in payload for key in _CORE_KEYS) and len(payload) == 1:
        only_value = next(iter(payload.values()))
        if isinstance(only_value, dict):
            payload = only_value

    stem = _normalize_unicode(Path(filename).stem).strip() or "upload"
    record_key = re.sub(
        r"\s+", " ", _normalize_unicode(_coerce_text(payload.get("record_key")))
    ).strip()
    if not record_key:
        record_key = stem
    record_key = record_key[:200]
    part_match = _SPLIT_PART_FILENAME_PATTERN.search(stem)
    if part_match:
        part_num, part_total = part_match.group(1), part_match.group(2)
        if not re.search(
            rf"\bpart\s+{re.escape(part_num)}\b",
            record_key,
            flags=re.IGNORECASE,
        ):
            part_tag = f" (Part {part_num} of {part_total})"
            record_key = f"{record_key[: 200 - len(part_tag)].rstrip()}{part_tag}"

    title = _normalize_unicode(_coerce_text(payload.get("title"))) or record_key or stem
    title = title[:300]

    effective_date = _normalize_unicode(_coerce_text(payload.get("effective_date"))) or None
    summary = normalize_markdown_bullets(
        _normalize_unicode(_coerce_text(payload.get("summary")))
    )

    raw_qa_pairs = payload.get("qa_pairs")
    qa_pairs: list[dict] = []
    if isinstance(raw_qa_pairs, list):
        for item in raw_qa_pairs:
            if not isinstance(item, dict):
                continue
            question = _normalize_unicode(_coerce_text(item.get("question")))[:2000]
            if not question:
                continue
            answer = _normalize_unicode(_coerce_text(item.get("answer")))[:20000]
            qa_pairs.append({"question": question, "answer": answer})
            if len(qa_pairs) >= 500:
                break

    raw_sections = payload.get("sections")
    section_entries: list = []
    if isinstance(raw_sections, list):
        section_entries = raw_sections
    elif isinstance(raw_sections, str):
        section_entries = [raw_sections]

    sections: list[dict] = []
    for idx, item in enumerate(section_entries, start=1):
        if isinstance(item, dict):
            content = _normalize_unicode(_coerce_text(item.get("content")))
            heading = (
                _normalize_unicode(_coerce_text(item.get("heading")))
                or title
                or f"Section {idx}"
            )
        elif isinstance(item, str):
            content = _normalize_unicode(item).strip()
            heading = title or f"Section {idx}"
        else:
            continue
        if not content:
            continue
        content = normalize_markdown_bullets(_normalize_markdown_tables(content))
        base_heading = heading[:200]
        chunks = _split_text_chunks(content, 20000)
        for part_idx, chunk in enumerate(chunks, start=1):
            if len(chunks) > 1:
                suffix = f" (part {part_idx})"
                part_heading = f"{base_heading[:200 - len(suffix)]}{suffix}"
            else:
                part_heading = base_heading
            sections.append({"heading": part_heading, "content": chunk})
            if len(sections) >= 100:
                break
        if len(sections) >= 100:
            break

    if not sections:
        if summary:
            sections.append({"heading": title[:200], "content": summary[:20000]})
        elif qa_pairs:
            combined_qa = "\n\n".join(
                f"{pair['question']}\n{pair['answer']}".strip() for pair in qa_pairs
            )[:20000]
            sections.append({"heading": title[:200], "content": combined_qa})
        else:
            raise EmptyDocumentExtractionError(
                "No extractable content found in this document."
            )

    return {
        "record_key": record_key,
        "title": title,
        "category": category,
        "effective_date": effective_date,
        "summary": summary,
        "sections": sections,
        "qa_pairs": qa_pairs,
    }


def _format_validation_reason(exc: Exception, finish_reason: str | None) -> str:
    if isinstance(exc, EmptyDocumentExtractionError):
        reason = "no extractable content"
    elif isinstance(exc, ValidationError):
        fields: list[str] = []
        for error in exc.errors()[:5]:
            loc = ".".join(str(part) for part in error.get("loc", ()))
            if loc and loc not in fields:
                fields.append(loc)
        reason = (
            f"validation failed on {', '.join(fields)}"
            if fields
            else "validation failed"
        )
    elif isinstance(exc, json.JSONDecodeError):
        reason = "invalid JSON"
    elif "Empty JSON response" in str(exc):
        reason = "empty response"
    else:
        reason = "invalid JSON"

    if finish_reason and finish_reason != "stop":
        reason = f"{reason}, finish_reason={finish_reason}"
    return reason


def _build_retry_user_content(
    user_content: str | list[dict], retry_reminder: str
) -> str | list[dict]:
    if isinstance(user_content, str):
        return f"{user_content}\n\n{retry_reminder}"
    return [*user_content, {"type": "text", "text": retry_reminder}]


def _extract_single_document(
    gateway,
    filename: str,
    media_type: str,
    content: bytes,
    category: str,
    system_prompt: str,
    user_prompt_template: str,
    retry_reminder: str,
    page_range_note: str | None = None,
    cancel_event=None,
) -> ExtractedDatasetDocument:
    prompt = user_prompt_template.replace("{category}", repr(category))
    if media_type in TEXT_MEDIA_TYPES or filename.lower().endswith(
        (".txt", ".csv", ".md")
    ):
        source_text = _decode_text_upload(content)
        if len(source_text) > MAX_TEXT_INPUT:
            raise ValueError("The uploaded text exceeds the extraction limit.")
        user_content: str | list[dict] = (
            f"{prompt}\n\nFilename: {filename}\n\n{source_text}"
        )
    else:
        header_text = f"{prompt}\n\nFilename: {filename}"
        if page_range_note:
            header_text = f"{header_text}\n{page_range_note}"
        encoded = base64.b64encode(content).decode("ascii")
        user_content = [
            {"type": "text", "text": header_text},
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:{media_type};base64,{encoded}",
                    "detail": get_ocr_vision_detail(),
                },
            },
        ]

    attempts = (
        (
            user_content,
            12000,
            0,
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "dataset_document",
                    "strict": True,
                    "schema": EXTRACTION_SCHEMA,
                },
            },
        ),
        (
            _build_retry_user_content(user_content, retry_reminder),
            16000,
            0.1,
            {"type": "json_object"},
        ),
    )

    last_exc: Exception | None = None
    last_reason = "invalid JSON"
    for attempt_index, (attempt_content, max_tokens, temperature, response_format) in enumerate(
        attempts, start=1
    ):
        if cancel_event is not None and cancel_event.is_set():
            raise ExtractionCancelledError("Extraction cancelled.")
        response = gateway.complete(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": attempt_content},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
            response_format=response_format,
        )
        raw, finish_reason = _extract_response_text(response)
        try:
            parsed = parse_json_object(raw)
            normalized = _normalize_extracted_payload(parsed, filename, category)
            document = ExtractedDatasetDocument.model_validate(normalized)
            document.category = category
            return document
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_exc = exc
            last_reason = _format_validation_reason(exc, finish_reason)
            if attempt_index == 1:
                issue_logger.warning(
                    "Dataset OCR attempt 1 failed (%s); retrying with json_object fallback",
                    last_reason,
                )

    if isinstance(last_exc, EmptyDocumentExtractionError):
        issue_logger.warning(
            "Dataset OCR extraction found no extractable content: %s", last_reason
        )
        raise ValueError("No extractable content found in this document.") from last_exc

    issue_logger.error("Dataset OCR extraction failed after retry: %s", last_reason)
    raise ValueError(
        f"Gemini extraction did not match the dataset schema ({last_reason})."
    ) from last_exc


def extract_dataset_document(
    gateway,
    filename: str,
    media_type: str,
    content: bytes,
    category: str,
    cancel_event=None,
) -> ExtractedDatasetDocument:
    """Extract a document into structured body sections and Q&A pairs."""
    if cancel_event is not None and cancel_event.is_set():
        raise ExtractionCancelledError("Extraction cancelled.")

    is_pdf = media_type == "application/pdf" or filename.lower().endswith(".pdf")
    page_texts: list[str] | None = None
    if is_pdf and get_ocr_pdf_text_first():
        page_texts = _extract_pdf_page_texts(content)
        if _pages_have_usable_text(page_texts):
            assert page_texts is not None
            issue_logger.info(
                "Extracted digital PDF %s locally via pypdf (%d pages, 0 LLM calls)",
                filename,
                len(page_texts),
            )
            return _build_document_from_pdf_text(page_texts, filename, category)

    system_prompt, user_prompt_template, retry_reminder = load_extraction_prompt(
        category=category
    )
    if is_pdf:
        chunks = _split_pdf_chunks(content)
        if chunks and len(chunks) > 1:
            total_pages = chunks[-1][1]
            chunk_local_texts: list[list[str] | None] = []
            vision_chunk_count = 0
            for start_page, end_page, _chunk_bytes in chunks:
                if page_texts is not None:
                    slice_texts = page_texts[start_page - 1 : end_page]
                    if _pages_have_usable_text(slice_texts):
                        chunk_local_texts.append(slice_texts)
                        continue
                chunk_local_texts.append(None)
                vision_chunk_count += 1

            max_chunks = get_ocr_max_chunks()
            if vision_chunk_count > max_chunks:
                raise ValueError(
                    f"PDF requires {vision_chunk_count} OCR chunks, exceeding "
                    f"OCR_MAX_CHUNKS={max_chunks}. Split the PDF into smaller files "
                    "or increase OCR_MAX_CHUNKS."
                )

            issue_logger.info(
                "Splitting large PDF %s (%d pages, %.1f MB) into %d chunk(s) (%d vision OCR)",
                filename,
                total_pages,
                len(content) / (1024 * 1024),
                len(chunks),
                vision_chunk_count,
            )

            abort_event = threading.Event()
            combined_cancel = _CancelToken(cancel_event, abort_event)
            root_error_lock = threading.Lock()
            root_error: list[BaseException] = []

            def _record_root_error(exc: BaseException) -> None:
                if not isinstance(exc, ExtractionCancelledError):
                    with root_error_lock:
                        if not root_error:
                            root_error.append(exc)
                abort_event.set()

            def _run_chunk(
                idx: int,
                entry: tuple[int, int, bytes],
                local_slice: list[str] | None,
            ) -> tuple[int, ExtractedDatasetDocument | None]:
                if combined_cancel.is_set():
                    raise ExtractionCancelledError("Extraction cancelled.")
                start_page, end_page, chunk_bytes = entry
                if local_slice is not None:
                    return idx, _build_document_from_pdf_text(
                        local_slice,
                        filename,
                        category,
                        start_page=start_page,
                    )
                note = (
                    f"Page range: pages {start_page}-{end_page} of {total_pages}. "
                    "Extract ALL body content, tables, and Q&A from these pages verbatim."
                )
                try:
                    doc = _extract_single_document(
                        gateway,
                        filename,
                        media_type,
                        chunk_bytes,
                        category,
                        system_prompt,
                        user_prompt_template,
                        retry_reminder,
                        page_range_note=note,
                        cancel_event=combined_cancel,
                    )
                    return idx, doc
                except ValueError as exc:
                    if isinstance(exc.__cause__, EmptyDocumentExtractionError) or (
                        "No extractable content" in str(exc)
                    ):
                        return idx, None
                    _record_root_error(exc)
                    raise
                except BaseException as exc:
                    _record_root_error(exc)
                    raise

            max_workers = min(_PDF_CHUNK_MAX_WORKERS, len(chunks))
            executor = ThreadPoolExecutor(max_workers=max_workers)
            futures = [
                executor.submit(_run_chunk, idx, entry, chunk_local_texts[idx])
                for idx, entry in enumerate(chunks)
            ]
            ordered: dict[int, ExtractedDatasetDocument | None] = {}
            failed = False
            try:
                for future in as_completed(futures):
                    idx, doc = future.result()
                    ordered[idx] = doc
            except BaseException as exc:
                failed = True
                abort_event.set()
                for pending in futures:
                    pending.cancel()
                executor.shutdown(wait=False, cancel_futures=True)
                with root_error_lock:
                    if root_error:
                        raise root_error[0] from exc if root_error[0] is not exc else None
                raise
            finally:
                if not failed:
                    executor.shutdown(wait=True)

            chunk_docs = [
                ordered[idx] for idx in range(len(chunks)) if ordered.get(idx) is not None
            ]
            if not chunk_docs:
                raise ValueError("No extractable content found in this document.")
            return _merge_chunk_documents(chunk_docs, filename, category)

    return _extract_single_document(
        gateway,
        filename,
        media_type,
        content,
        category,
        system_prompt,
        user_prompt_template,
        retry_reminder,
        cancel_event=cancel_event,
    )


def _strip_json_fence(value: str) -> str:
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", value, flags=re.DOTALL | re.I)
    return match.group(1) if match else value
