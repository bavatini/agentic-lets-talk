"""LLM-bypass verbatim large-document reader, disambiguation, and table-aware pagination."""

import re
from pathlib import Path
from typing import Callable

from src.core.text_utils import fold_vietnamese as _fold_vietnamese
from src.documents.search import parse_open_file_command, parse_open_file_request

_TABLE_SEP_LINE_PATTERN = re.compile(
    r"^\s*\|?\s*:?-{3,}:?(?:\s*\|\s*:?-{3,}:?)+\s*\|?\s*$"
)

LARGE_OPEN_DOC_CHARS = 6_000
LARGE_OPEN_INLINE_MAX_CHARS = 18_000
LARGE_OPEN_PAGE_CHARS = 18_000
LARGE_OPEN_SUMMARY_PREVIEW_CHARS = 1_200
LARGE_OPEN_TOC_BUTTON_LIMIT = 4
LARGE_OPEN_TOC_LIST_LIMIT = 40


def _format_char_size(char_count: int) -> str:
    if char_count >= 1024:
        return f"~{char_count / 1024:.1f} KB"
    return f"~{char_count} chars"


def _truncate_label(text: str, max_len: int = 64) -> str:
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max(1, max_len - 3)].rstrip() + "..."


def _normalize_open_stem(value: str) -> str:
    return re.sub(r"\s+", " ", _fold_vietnamese(value or "").casefold()).strip()


def _document_from_text_file(path: Path, fallback_title: str) -> dict | None:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw:
        return None

    title = fallback_title
    effective_date: str | None = None
    summary_lines: list[str] = []
    sections: list[dict] = []
    current_heading: str | None = None
    current_lines: list[str] = []
    in_header = True

    def _flush_section() -> None:
        nonlocal current_heading, current_lines
        if current_heading is None:
            return
        content = "\n".join(current_lines).strip()
        if current_heading.casefold() == "summary":
            if content:
                summary_lines.append(content)
        elif content:
            sections.append({"heading": current_heading, "content": content})
        current_heading = None
        current_lines = []

    for line in raw.splitlines():
        if in_header and line.startswith("# "):
            title = line[2:].strip() or title
            in_header = False
            continue
        if line.startswith("## "):
            in_header = False
            _flush_section()
            current_heading = line[3:].strip()
            continue
        if current_heading is None:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith(("Record:", "Category:")):
                in_header = False
                continue
            if stripped.startswith("Effective date:"):
                in_header = False
                effective_date = stripped.split(":", 1)[1].strip() or None
                continue
            in_header = False
            current_heading = fallback_title
            current_lines.append(line)
        else:
            current_lines.append(line)

    _flush_section()
    return {
        "title": title,
        "effective_date": effective_date,
        "summary": "\n\n".join(summary_lines).strip(),
        "sections": sections,
        "qa_pairs": [],
    }


def _document_from_chunks(doc_chunks: list[dict], fallback_title: str) -> dict:
    grouped: list[tuple[str, list[str]]] = []
    for chunk in sorted(doc_chunks, key=lambda c: c.get("chunk_idx", 0)):
        heading = str(chunk.get("section") or fallback_title).strip() or fallback_title
        text = str(chunk.get("text") or "").strip()
        if not text:
            continue
        if grouped and grouped[-1][0] == heading:
            grouped[-1][1].append(text)
        else:
            grouped.append((heading, [text]))
    sections = [
        {"heading": heading, "content": "\n\n".join(parts)}
        for heading, parts in grouped
    ]
    return {
        "title": fallback_title,
        "effective_date": None,
        "summary": "",
        "sections": sections,
        "qa_pairs": [],
    }


def _extract_document_sections(document: dict) -> list[dict]:
    sections: list[dict] = []
    for raw_sec in document.get("sections") or []:
        if not isinstance(raw_sec, dict):
            continue
        heading = str(raw_sec.get("heading") or "").strip() or "Section"
        content = str(raw_sec.get("content") or "").strip()
        if not content:
            continue
        idx = len(sections) + 1
        rendered = f"## {heading}\n\n{content}"
        sections.append(
            {
                "index": idx,
                "heading": heading,
                "content": content,
                "char_count": len(rendered),
            }
        )

    qa_pairs = [
        q for q in (document.get("qa_pairs") or []) if isinstance(q, dict)
    ]
    if qa_pairs:
        qa_lines: list[str] = []
        q_num = 0
        for pair in qa_pairs:
            question = str(pair.get("question") or "").strip()
            if not question:
                continue
            q_num += 1
            qa_lines.append(f"Question {q_num}: {question}")
            answer = str(pair.get("answer") or "").strip()
            if answer:
                qa_lines.extend(
                    line.strip() for line in answer.splitlines() if line.strip()
                )
            qa_lines.append("")
        qa_content = "\n".join(qa_lines).strip()
        if qa_content:
            heading = "Questions and answers"
            idx = len(sections) + 1
            rendered = f"## {heading}\n\n{qa_content}"
            sections.append(
                {
                    "index": idx,
                    "heading": heading,
                    "content": qa_content,
                    "char_count": len(rendered),
                }
            )
    return sections


def _render_document_blocks(document: dict, sections: list[dict]) -> list[str]:
    blocks: list[str] = []
    summary = str(document.get("summary") or "").strip()
    if summary:
        blocks.append(f"## Summary\n\n{summary}")
    for sec in sections:
        blocks.append(f"## {sec['heading']}\n\n{sec['content']}")
    return blocks


def _is_gfm_table_separator(line: str) -> bool:
    return bool(line and "|" in line and _TABLE_SEP_LINE_PATTERN.match(line))


def _split_oversized_paragraph(paragraph: str, max_chars: int) -> list[str]:
    lines = paragraph.splitlines()
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    active_table_header: list[str] | None = None

    def _flush() -> None:
        nonlocal current, current_len
        if current:
            chunks.append("\n".join(current).rstrip())
            current = []
            current_len = 0

    idx = 0
    while idx < len(lines):
        line = lines[idx]
        next_line = lines[idx + 1] if idx + 1 < len(lines) else ""
        if "|" in line and _is_gfm_table_separator(next_line):
            pair = [line, next_line]
            pair_text = "\n".join(pair)
            pair_len = len(pair_text)
            if current and current_len + 1 + pair_len > max_chars:
                _flush()
            active_table_header = pair
            current.extend(pair)
            current_len += pair_len if len(current) == 2 else 1 + pair_len
            idx += 2
            continue

        if "|" not in line:
            active_table_header = None

        if len(line) > max_chars:
            if current:
                _flush()
            start = 0
            while start < len(line):
                chunks.append(line[start : start + max_chars])
                start += max_chars
            idx += 1
            continue

        added_len = len(line) if not current else 1 + len(line)
        if current and current_len + added_len > max_chars:
            _flush()
            if active_table_header is not None and "|" in line:
                header_len = len("\n".join(active_table_header))
                if header_len + 1 + len(line) <= max_chars:
                    current.extend(active_table_header)
                    current_len = header_len
        current.append(line)
        current_len += len(line) if len(current) == 1 else 1 + len(line)
        idx += 1

    _flush()
    return chunks or [paragraph]


def _split_large_markdown_block(block: str, max_chars: int) -> list[str]:
    if len(block) <= max_chars:
        return [block]
    paragraphs = re.split(r"\n\s*\n", block)
    pages: list[str] = []
    current: list[str] = []
    current_len = 0

    for paragraph in paragraphs:
        if not paragraph:
            continue
        if len(paragraph) > max_chars:
            prefix = ""
            if (
                current
                and len(current) == 1
                and current[0].lstrip().startswith("#")
                and len(current[0]) + 2 < max_chars // 2
            ):
                prefix = current.pop()
                current_len = 0
            elif current:
                pages.append("\n\n".join(current))
                current = []
                current_len = 0
            if prefix:
                split_parts = _split_oversized_paragraph(
                    paragraph, max_chars - len(prefix) - 2
                )
                if split_parts:
                    split_parts[0] = f"{prefix}\n\n{split_parts[0]}"
                pages.extend(split_parts)
            else:
                pages.extend(_split_oversized_paragraph(paragraph, max_chars))
            continue
        added = len(paragraph) if not current else 2 + len(paragraph)
        if current and current_len + added > max_chars:
            pages.append("\n\n".join(current))
            current = [paragraph]
            current_len = len(paragraph)
        else:
            current.append(paragraph)
            current_len += added

    if current:
        pages.append("\n\n".join(current))
    return pages or [block]


def _paginate_markdown_blocks(blocks: list[str], max_chars: int) -> list[str]:
    pages: list[str] = []
    current: list[str] = []
    current_len = 0
    for block in blocks:
        if not block:
            continue
        if len(block) > max_chars:
            if current:
                pages.append("\n\n".join(current))
                current = []
                current_len = 0
            pages.extend(_split_large_markdown_block(block, max_chars))
            continue
        added = len(block) if not current else 2 + len(block)
        if current and current_len + added > max_chars:
            pages.append("\n\n".join(current))
            current = [block]
            current_len = len(block)
        else:
            current.append(block)
            current_len += added
    if current:
        pages.append("\n\n".join(current))
    return pages or [""]


class LargeDocumentReader:
    """Direct verbatim document reader bypassing LLM generation for large or targeted opens."""

    def __init__(
        self,
        upload_store,
        get_chunks: Callable[[], list[dict]],
        refresh_knowledge: Callable[[], None],
    ):
        self.upload_store = upload_store
        self.get_chunks = get_chunks
        self.refresh_knowledge = refresh_knowledge

    def find_section_matches_for_open(self, req: dict) -> list[dict]:
        matches = self.upload_store.find_uploaded_sections(req["target"])
        if not matches and req.get("section_query"):
            combined = f"{req['target']} {req['section_query']}"
            matches = self.upload_store.find_uploaded_sections(combined)
        return matches

    def disambiguate_open_command(self, question: str) -> dict | None:
        parsed = parse_open_file_command(question)
        if parsed is None:
            return None
        target, _ = parsed
        matches = self.upload_store.find_uploaded_files(target)
        if len(matches) == 1:
            return None
        if len(matches) > 1:
            options: list[dict] = []
            for item in matches[:6]:
                filename = item["filename"]
                stem = Path(filename).stem
                title = (item.get("title") or stem).strip()
                record_key = (item.get("record_key") or "").strip()
                if (
                    record_key
                    and record_key.casefold() != title.casefold()
                    and record_key.casefold() != stem.casefold()
                ):
                    label = f"{record_key} — {title} ({filename})"
                else:
                    label = f"{title} ({filename})"
                options.append(
                    {
                        "label": label,
                        "question": f"Open {filename}",
                        "category": item.get("category") or None,
                    }
                )
            return {
                "answer": (
                    f'I found multiple documents matching "{target}". '
                    "Which one would you like to open?"
                ),
                "sources": [],
                "source_links": {},
                "clarification_options": options,
                "ok": True,
                "confidence": 1.0,
                "fast_path": True,
            }

        req = parse_open_file_request(question)
        if req is None or req["section_index"] is not None or req["section_range"] is not None:
            return None
        sec_matches = self.find_section_matches_for_open(req)
        if len(sec_matches) <= 1:
            return None
        vi = req["language"] == "vi"
        sec_options: list[dict] = []
        for match in sec_matches[:6]:
            filename = match["filename"]
            sec_idx = match["section_index"]
            heading = _truncate_label(match["section_heading"], 56)
            sec_options.append(
                {
                    "label": f"{sec_idx}. {heading} ({filename})",
                    "question": (
                        f"Mở {filename} — mục {sec_idx}"
                        if vi
                        else f"Open {filename} — section {sec_idx}"
                    ),
                    "category": match.get("category") or None,
                }
            )
        prompt = (
            f'Tôi tìm thấy nhiều mục khớp với "{req["target"]}". Bạn muốn mở mục nào?'
            if vi
            else f'I found multiple sections matching "{req["target"]}". Which one would you like to open?'
        )
        return {
            "answer": prompt,
            "sources": [],
            "source_links": {},
            "clarification_options": sec_options,
            "ok": True,
            "confidence": 1.0,
            "fast_path": True,
        }

    def resolve_direct_open_by_import_id(self, import_id: str) -> dict | None:
        openable = self.upload_store.get_openable_document(import_id)
        if not openable or openable.get("status") != "approved":
            return None
        filename = openable["filename"]
        doc_id = Path(filename).stem
        category = openable.get("category") or None
        document: dict | None = None
        if isinstance(openable.get("document"), dict) and openable["document"]:
            document = openable["document"]
        if document is None and openable.get("output_path"):
            out_path = Path(openable["output_path"])
            if out_path.is_file():
                document = _document_from_text_file(
                    out_path, openable.get("title") or doc_id
                )
        if document is None:
            self.refresh_knowledge()
            doc_chunks = [
                c
                for c in self.get_chunks()
                if c.get("doc_id", "").casefold() == doc_id.casefold()
            ]
            if not doc_chunks:
                return None
            document = _document_from_chunks(
                doc_chunks, openable.get("title") or doc_id
            )
        link_entry = {
            "import_id": openable["import_id"],
            "filename": filename,
            "record_key": openable.get("record_key", ""),
            "title": document.get("title") or openable.get("title") or doc_id,
            "media_type": openable.get("media_type", ""),
            "url": openable.get("url", ""),
        }
        return {
            "doc_id": doc_id,
            "filename": filename,
            "category": category,
            "document": document,
            "link_entry": link_entry,
            "source_links": {doc_id: link_entry},
        }

    def resolve_direct_open_target(self, target: str) -> dict | None:
        matches = self.upload_store.find_uploaded_files(target)
        if len(matches) > 1:
            return None
        if len(matches) == 1:
            matched = matches[0]
            if matched.get("status") != "approved":
                return None
            filename = matched["filename"]
            doc_id = Path(filename).stem
            category = matched.get("category") or None
            openable = self.upload_store.get_openable_document(matched["import_id"])
            document: dict | None = None
            if openable and isinstance(openable.get("document"), dict) and openable["document"]:
                document = openable["document"]
            if document is None and matched.get("output_path"):
                out_path = Path(matched["output_path"])
                if out_path.is_file():
                    document = _document_from_text_file(
                        out_path, matched.get("title") or doc_id
                    )
            if document is None:
                self.refresh_knowledge()
                doc_chunks = [
                    c
                    for c in self.get_chunks()
                    if c.get("doc_id", "").casefold() == doc_id.casefold()
                ]
                if not doc_chunks:
                    return None
                document = _document_from_chunks(
                    doc_chunks, matched.get("title") or doc_id
                )
            link_entry = {
                "import_id": matched["import_id"],
                "filename": filename,
                "record_key": matched.get("record_key", ""),
                "title": document.get("title") or matched.get("title") or doc_id,
                "media_type": matched.get("media_type", ""),
                "url": matched.get("url", ""),
            }
            return {
                "doc_id": doc_id,
                "filename": filename,
                "category": category,
                "document": document,
                "link_entry": link_entry,
                "source_links": {doc_id: link_entry},
            }

        self.refresh_knowledge()
        target_case = target.strip().casefold()
        target_folded = _normalize_open_stem(target)
        by_doc: dict[str, list[dict]] = {}
        for chunk in self.get_chunks():
            doc_id = chunk.get("doc_id", "")
            if not doc_id:
                continue
            if (
                doc_id.casefold() == target_case
                or Path(target_case).stem == doc_id.casefold()
                or (target_folded and _normalize_open_stem(doc_id) == target_folded)
            ):
                by_doc.setdefault(doc_id, []).append(chunk)
        if len(by_doc) != 1:
            return None
        doc_id, doc_chunks = next(iter(by_doc.items()))
        filepath = doc_chunks[0].get("filepath")
        document = None
        if filepath and Path(filepath).is_file():
            document = _document_from_text_file(Path(filepath), doc_id)
        if document is None:
            document = _document_from_chunks(doc_chunks, doc_id)
        return {
            "doc_id": doc_id,
            "filename": doc_id,
            "category": doc_chunks[0].get("category") or None,
            "document": document,
            "link_entry": None,
            "source_links": {},
        }

    def handle_large_open_command(self, question: str) -> dict | None:
        req = parse_open_file_request(question)
        if req is None:
            return None
        resolved = self.resolve_direct_open_target(req["target"])
        if (
            resolved is None
            and req["section_index"] is None
            and req["section_range"] is None
        ):
            sec_matches = self.find_section_matches_for_open(req)
            if len(sec_matches) == 1:
                matched_sec = sec_matches[0]
                resolved = self.resolve_direct_open_by_import_id(
                    matched_sec["import_id"]
                )
                if resolved is not None:
                    req = {
                        **req,
                        "section_index": matched_sec["section_index"],
                        "section_query": None,
                    }
        if resolved is None:
            return None

        doc_id = resolved["doc_id"]
        filename = resolved["filename"]
        category = resolved["category"]
        document = resolved["document"]
        link_entry = resolved["link_entry"]
        source_links = resolved["source_links"]
        title = str(document.get("title") or doc_id).strip() or doc_id
        effective_date = str(document.get("effective_date") or "").strip()

        sections = _extract_document_sections(document)
        all_blocks = _render_document_blocks(document, sections)
        total_chars = sum(len(block) for block in all_blocks)

        has_modifier = bool(
            req["full"]
            or req["part"] is not None
            or req["section_index"] is not None
            or req["section_range"] is not None
            or req["section_query"] is not None
        )
        if not has_modifier and total_chars <= LARGE_OPEN_DOC_CHARS:
            return None

        vi = req["language"] == "vi"

        def _cmd_overview() -> str:
            return f"Mở {filename}" if vi else f"Open {filename}"

        def _cmd_section(idx: int) -> str:
            return f"Mở {filename} — mục {idx}" if vi else f"Open {filename} — section {idx}"

        def _cmd_section_part(idx: int, part_num: int) -> str:
            return (
                f"Mở {filename} — mục {idx} phần {part_num}"
                if vi
                else f"Open {filename} — section {idx} part {part_num}"
            )

        def _cmd_range(start_idx: int, end_idx: int) -> str:
            return (
                f"Mở {filename} — mục {start_idx}-{end_idx}"
                if vi
                else f"Open {filename} — sections {start_idx}-{end_idx}"
            )

        def _cmd_part(part_num: int) -> str:
            return f"Mở {filename} — phần {part_num}" if vi else f"Open {filename} — part {part_num}"

        def _build_response(
            answer: str,
            options: list[dict] | None = None,
            include_attachment: bool = False,
        ) -> dict:
            payload = {
                "answer": answer,
                "sources": [doc_id],
                "source_links": source_links,
                "clarification_options": (options or [])[:6],
                "ok": True,
                "confidence": 1.0,
                "fast_path": True,
            }
            if include_attachment and link_entry:
                payload["file_attachment"] = link_entry
            return payload

        # Branch A: Specific section by index or heading query
        if req["section_index"] is not None or req["section_query"] is not None:
            matched_section: dict | None = None
            if req["section_index"] is not None:
                idx = req["section_index"]
                if 1 <= idx <= len(sections):
                    matched_section = sections[idx - 1]
            elif req["section_query"]:
                q_norm = _normalize_open_stem(req["section_query"])
                for sec in sections:
                    if q_norm and q_norm in _normalize_open_stem(sec["heading"]):
                        matched_section = sec
                        break

            if matched_section is None:
                not_found_msg = (
                    (
                        f"**{title}**\n\n"
                        f"Không tìm thấy mục được yêu cầu. Tài liệu này có {len(sections)} mục.\n\n"
                        f"Source: [{doc_id}]"
                    )
                    if vi
                    else (
                        f"**{title}**\n\n"
                        f"The requested section was not found. This document has {len(sections)} section(s).\n\n"
                        f"Source: [{doc_id}]"
                    )
                )
                return _build_response(
                    not_found_msg,
                    options=[
                        {
                            "label": "Quay lại mục lục" if vi else "Back to overview",
                            "question": _cmd_overview(),
                            "category": category,
                        }
                    ],
                )

            sec_idx = matched_section["index"]
            sec_block = f"## {matched_section['heading']}\n\n{matched_section['content']}"
            sec_pages = _paginate_markdown_blocks([sec_block], LARGE_OPEN_PAGE_CHARS)
            part_num = max(1, min(req["part"] or 1, len(sec_pages)))
            body = sec_pages[part_num - 1]
            lines = [f"**{title}**"]
            if len(sec_pages) > 1:
                lines.append(
                    f"*Mục {sec_idx}/{len(sections)} · Phần {part_num}/{len(sec_pages)} ({_format_char_size(matched_section['char_count'])})*"
                    if vi
                    else f"*Section {sec_idx} of {len(sections)} · Part {part_num} of {len(sec_pages)} ({_format_char_size(matched_section['char_count'])})*"
                )
            else:
                lines.append(
                    f"*Mục {sec_idx}/{len(sections)} ({_format_char_size(matched_section['char_count'])})*"
                    if vi
                    else f"*Section {sec_idx} of {len(sections)} ({_format_char_size(matched_section['char_count'])})*"
                )
            lines.extend([body, f"Source: [{doc_id}]"])

            nav_options: list[dict] = []
            if part_num < len(sec_pages):
                nav_options.append(
                    {
                        "label": (
                            f"Phần tiếp theo ({part_num + 1}/{len(sec_pages)})"
                            if vi
                            else f"Next part ({part_num + 1} of {len(sec_pages)})"
                        ),
                        "question": _cmd_section_part(sec_idx, part_num + 1),
                        "category": category,
                    }
                )
            if sec_idx < len(sections):
                nxt = sections[sec_idx]
                nav_options.append(
                    {
                        "label": (
                            f"Mục tiếp: {nxt['index']}. {_truncate_label(nxt['heading'], 44)}"
                            if vi
                            else f"Next: {nxt['index']}. {_truncate_label(nxt['heading'], 44)}"
                        ),
                        "question": _cmd_section(nxt["index"]),
                        "category": category,
                    }
                )
            if sec_idx > 1:
                prev = sections[sec_idx - 2]
                nav_options.append(
                    {
                        "label": (
                            f"Mục trước: {prev['index']}. {_truncate_label(prev['heading'], 44)}"
                            if vi
                            else f"Previous: {prev['index']}. {_truncate_label(prev['heading'], 44)}"
                        ),
                        "question": _cmd_section(prev["index"]),
                        "category": category,
                    }
                )
            nav_options.append(
                {
                    "label": "Quay lại mục lục" if vi else "Back to overview",
                    "question": _cmd_overview(),
                    "category": category,
                }
            )
            return _build_response("\n\n".join(lines), options=nav_options)

        # Branch B: Section range TOC browsing
        if req["section_range"] is not None:
            if not sections:
                empty_msg = (
                    f"**{title}**\n\nTài liệu này không có danh sách mục.\n\nSource: [{doc_id}]"
                    if vi
                    else f"**{title}**\n\nThis document does not have numbered sections.\n\nSource: [{doc_id}]"
                )
                return _build_response(
                    empty_msg,
                    options=[
                        {
                            "label": "Quay lại tổng quan" if vi else "Back to overview",
                            "question": _cmd_overview(),
                            "category": category,
                        }
                    ],
                )
            raw_start, raw_end = req["section_range"]
            start = max(1, min(raw_start, len(sections)))
            end = max(start, min(raw_end, len(sections)))
            selected = sections[start - 1 : end]
            toc_lines = [
                f"{sec['index']}. {_truncate_label(sec['heading'], 80)} ({_format_char_size(sec['char_count'])})"
                for sec in selected
            ]
            header = (
                f"*Danh sách mục {start}–{end} / {len(sections)}*"
                if vi
                else f"*Sections {start}–{end} of {len(sections)}*"
            )
            answer = (
                f"**{title}**\n\n{header}\n\n"
                + "\n".join(toc_lines)
                + f"\n\nSource: [{doc_id}]"
            )
            range_options: list[dict] = [
                {
                    "label": (
                        f"{sec['index']}. {_truncate_label(sec['heading'], 48)} "
                        f"({_format_char_size(sec['char_count'])})"
                    ),
                    "question": _cmd_section(sec["index"]),
                    "category": category,
                }
                for sec in selected[:LARGE_OPEN_TOC_BUTTON_LIMIT]
            ]
            if end < len(sections):
                next_end = min(len(sections), end + LARGE_OPEN_TOC_BUTTON_LIMIT)
                range_options.append(
                    {
                        "label": (
                            f"Xem thêm mục ({end + 1}–{next_end})"
                            if vi
                            else f"More sections ({end + 1}–{next_end})"
                        ),
                        "question": _cmd_range(end + 1, next_end),
                        "category": category,
                    }
                )
            elif start > 1:
                prev_start = max(1, start - LARGE_OPEN_TOC_BUTTON_LIMIT)
                range_options.append(
                    {
                        "label": (
                            f"Các mục trước ({prev_start}–{start - 1})"
                            if vi
                            else f"Previous sections ({prev_start}–{start - 1})"
                        ),
                        "question": _cmd_range(prev_start, start - 1),
                        "category": category,
                    }
                )
            range_options.append(
                {
                    "label": "Quay lại mục lục" if vi else "Back to overview",
                    "question": _cmd_overview(),
                    "category": category,
                }
            )
            return _build_response(answer, options=range_options)

        pages = _paginate_markdown_blocks(all_blocks, LARGE_OPEN_PAGE_CHARS)

        # Branch C: Full / paginated read or medium-large inline doc
        if req["full"] or req["part"] is not None or total_chars <= LARGE_OPEN_INLINE_MAX_CHARS:
            if len(pages) == 1:
                answer = f"**{title}**\n\n{pages[0]}\n\nSource: [{doc_id}]"
                return _build_response(
                    answer,
                    options=[],
                    include_attachment=(req["part"] is None and link_entry is not None),
                )
            part_num = max(1, min(req["part"] or 1, len(pages)))
            part_header = (
                f"*Phần {part_num}/{len(pages)} ({_format_char_size(total_chars)})*"
                if vi
                else f"*Part {part_num} of {len(pages)} ({_format_char_size(total_chars)})*"
            )
            answer = (
                f"**{title}**\n\n{part_header}\n\n"
                f"{pages[part_num - 1]}\n\nSource: [{doc_id}]"
            )
            part_options: list[dict] = []
            if part_num < len(pages):
                part_options.append(
                    {
                        "label": (
                            f"Phần tiếp theo ({part_num + 1}/{len(pages)})"
                            if vi
                            else f"Next part ({part_num + 1} of {len(pages)})"
                        ),
                        "question": _cmd_part(part_num + 1),
                        "category": category,
                    }
                )
            if part_num > 1:
                part_options.append(
                    {
                        "label": (
                            f"Phần trước ({part_num - 1}/{len(pages)})"
                            if vi
                            else f"Previous part ({part_num - 1} of {len(pages)})"
                        ),
                        "question": _cmd_part(part_num - 1),
                        "category": category,
                    }
                )
            part_options.append(
                {
                    "label": "Quay lại mục lục" if vi else "Back to overview",
                    "question": _cmd_overview(),
                    "category": category,
                }
            )
            return _build_response(answer, options=part_options)

        # Branch D: Very large document overview & table of contents
        meta_parts = [_format_char_size(total_chars)]
        if sections:
            meta_parts.append(
                f"{len(sections)} mục" if vi else f"{len(sections)} sections"
            )
        meta_parts.append(f"{len(pages)} phần" if vi else f"{len(pages)} parts")
        meta_line = (
            f"*Tài liệu lớn ({' · '.join(meta_parts)})*"
            if vi
            else f"*Large document ({' · '.join(meta_parts)})*"
        )
        overview_blocks: list[str] = [f"**{title}**", meta_line]
        if effective_date:
            overview_blocks.append(
                f"**Ngày hiệu lực:** {effective_date}"
                if vi
                else f"**Effective date:** {effective_date}"
            )

        summary = str(document.get("summary") or "").strip()
        if summary:
            preview = _truncate_label(summary, LARGE_OPEN_SUMMARY_PREVIEW_CHARS)
            overview_blocks.append(
                f"**Tóm tắt**\n\n{preview}" if vi else f"**Summary**\n\n{preview}"
            )
        elif all_blocks:
            preview = all_blocks[0][:LARGE_OPEN_SUMMARY_PREVIEW_CHARS].rstrip()
            if len(all_blocks[0]) > LARGE_OPEN_SUMMARY_PREVIEW_CHARS:
                preview += "..."
            overview_blocks.append(preview)

        if sections:
            shown = sections[:LARGE_OPEN_TOC_LIST_LIMIT]
            toc_lines = [
                f"{sec['index']}. {_truncate_label(sec['heading'], 80)} ({_format_char_size(sec['char_count'])})"
                for sec in shown
            ]
            remaining = len(sections) - len(shown)
            if remaining > 0:
                toc_lines.append(
                    f"... và {remaining} mục khác."
                    if vi
                    else f"... and {remaining} more sections."
                )
            toc_title = "**Mục lục**" if vi else "**Table of contents**"
            overview_blocks.append(f"{toc_title}\n\n" + "\n".join(toc_lines))

        guidance = (
            "Chọn một mục bên dưới để đọc nguyên văn, đọc tuần tự theo từng phần, mở tệp gốc, hoặc đặt câu hỏi cụ thể về tài liệu này."
            if vi
            else "Select a section below to read verbatim, read sequentially part by part, open the original file, or ask a specific question about this document."
        )
        overview_blocks.append(guidance)
        overview_blocks.append(f"Source: [{doc_id}]")

        overview_options: list[dict] = []
        if sections:
            for sec in sections[:LARGE_OPEN_TOC_BUTTON_LIMIT]:
                overview_options.append(
                    {
                        "label": (
                            f"{sec['index']}. {_truncate_label(sec['heading'], 48)} "
                            f"({_format_char_size(sec['char_count'])})"
                        ),
                        "question": _cmd_section(sec["index"]),
                        "category": category,
                    }
                )
            if len(sections) > LARGE_OPEN_TOC_BUTTON_LIMIT:
                next_end = min(len(sections), LARGE_OPEN_TOC_BUTTON_LIMIT * 2)
                overview_options.append(
                    {
                        "label": (
                            f"Xem thêm mục ({LARGE_OPEN_TOC_BUTTON_LIMIT + 1}–{next_end})"
                            if vi
                            else f"More sections ({LARGE_OPEN_TOC_BUTTON_LIMIT + 1}–{next_end})"
                        ),
                        "question": _cmd_range(
                            LARGE_OPEN_TOC_BUTTON_LIMIT + 1, next_end
                        ),
                        "category": category,
                    }
                )
            overview_options.append(
                {
                    "label": (
                        f"Đọc tuần tự (Phần 1/{len(pages)})"
                        if vi
                        else f"Read sequentially (Part 1 of {len(pages)})"
                    ),
                    "question": _cmd_part(1),
                    "category": category,
                }
            )
        else:
            for p_idx in range(1, min(len(pages), 5) + 1):
                overview_options.append(
                    {
                        "label": (
                            f"Đọc Phần {p_idx}/{len(pages)}"
                            if vi
                            else f"Read Part {p_idx} of {len(pages)}"
                        ),
                        "question": _cmd_part(p_idx),
                        "category": category,
                    }
                )

        return _build_response(
            "\n\n".join(overview_blocks),
            options=overview_options,
            include_attachment=link_entry is not None,
        )

    def retrieve_for_open_command(self, question: str) -> list[dict] | None:
        parsed = parse_open_file_command(question)
        if parsed is None:
            return None
        target, _ = parsed
        matches = self.upload_store.find_uploaded_files(target)
        if len(matches) != 1:
            return None
        matched = matches[0]
        self.refresh_knowledge()
        target_stem = Path(matched["filename"]).stem.casefold()
        doc_chunks = sorted(
            (
                chunk
                for chunk in self.get_chunks()
                if chunk.get("doc_id", "").casefold() == target_stem
            ),
            key=lambda chunk: chunk.get("chunk_idx", 0),
        )
        if not doc_chunks:
            return None
        return [
            {
                "text": chunk["text"],
                "meta": {
                    "doc_id": chunk["doc_id"],
                    "category": chunk.get("category", ""),
                    "section": chunk.get("section", "document"),
                },
            }
            for chunk in doc_chunks
        ]
