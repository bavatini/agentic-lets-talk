"""Multilingual open-document command parsing and tiered accent-folded matching."""

import json
import mimetypes
import re
import unicodedata
from pathlib import Path

from src.core.text_utils import (
    fold_vietnamese as _fold_vietnamese,
    normalize_lookup as _normalize_lookup,
    normalize_lookup_folded as _normalize_lookup_folded,
)

_OPEN_FILE_PREFIX_MODIFIER_PATTERN = re.compile(
    r"^(?:(?:please|can you|could you)\s+)?"
    r"(?P<verb>open|read|show|view)\s+"
    r"(?:(?:the)\s+)?"
    r"(?:(?P<kind>section|part)\s+(?P<num>\d+)\s+of\s+(?:the\s+)?)?"
    r"(?P<noun>file|document|pdf|attachment)?\s*(?P<rest>.+)$"
    r"|^(?:(?:hãy|vui lòng|làm ơn|giúp tôi)\s+)?"
    r"(?P<vi_verb>mở|đọc|xem)\s+"
    r"(?:(?P<vi_kind>mục|phần|trang)\s+(?P<vi_num>\d+)\s+của\s+)?"
    r"(?P<vi_noun>tài liệu|tệp|hồ sơ|file|pdf)?\s*(?P<vi_rest>.+)$",
    re.IGNORECASE,
)
_OPEN_FILE_FULL_PREFIX_PATTERN = re.compile(
    r"^(?:(?:please|can you|could you)\s+)?"
    r"(?:open|read|show|view)\s+(?:the\s+)?full\s+"
    r"(?:(?P<noun>file|document|pdf|attachment)\s+)?(?P<rest>.+)$"
    r"|^(?:(?:hãy|vui lòng|làm ơn|giúp tôi)\s+)?"
    r"(?P<vi_verb>mở|đọc|xem)\s+toàn\s+bộ\s+"
    r"(?:(?P<vi_noun>tài liệu|tệp|hồ sơ|file|pdf)\s+)?(?P<vi_rest>.+)$",
    re.IGNORECASE,
)
_OPEN_FILE_EXPLICIT_PATTERN = re.compile(
    r"^(?:(?:please|can you|could you)\s+)?"
    r"(?:open|read|show|view)\s+(?:the\s+)?(?:file|document|pdf|attachment)\s+(.+)$"
    r"|^(?:(?:hãy|vui lòng|làm ơn|giúp tôi)\s+)?"
    r"(?:mở|đọc|xem)\s+(?:tài liệu|tệp|hồ sơ|file|pdf)\s+(.+)$",
    re.IGNORECASE,
)
_OPEN_FILE_BARE_PATTERN = re.compile(
    r"^(?:(?:please|can you|could you)\s+)?open\s+(.+)$"
    r"|^(?:(?:hãy|vui lòng|làm ơn|giúp tôi)\s+)?mở\s+(.+)$",
    re.IGNORECASE,
)
_OPEN_SUFFIX_DELIMITER_PATTERN = re.compile(r"\s+(?:—|–|\||--)\s+")
_SUFFIX_SEC_PART_PATTERN = re.compile(
    r"^(?:section|mục)\s+(\d+)\s+(?:part|phần|trang)\s+(\d+)(?:\s*/\s*\d+)?$",
    re.IGNORECASE,
)
_SUFFIX_SEC_RANGE_PATTERN = re.compile(
    r"^(?:sections?|mục)\s+(\d+)\s*[-–]\s*(\d+)$",
    re.IGNORECASE,
)
_SUFFIX_SEC_INDEX_PATTERN = re.compile(
    r"^(?:section|mục)\s+(\d+)(?:\s*:\s*.+)?$",
    re.IGNORECASE,
)
_SUFFIX_PART_PATTERN = re.compile(
    r"^(?:part|phần|trang)\s+(\d+)(?:\s*/\s*\d+)?$",
    re.IGNORECASE,
)
_SUFFIX_FULL_PATTERN = re.compile(r"^(?:full|toàn\s+bộ)$", re.IGNORECASE)
_VI_CHAR_PATTERN = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)


def _clean_open_target(raw: str) -> str:
    value = raw.strip().rstrip(".!?")
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        value = value[1:-1].strip()
    return value.strip()


def _guess_media_type(filename: str, media_type: str | None = None) -> str:
    if media_type and media_type != "application/octet-stream":
        return media_type
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or media_type or "application/octet-stream"


def parse_open_file_request(question: str) -> dict | None:
    """Parse an 'Open <file>' / 'Mở <tài liệu>' command with optional section/part/full modifiers."""
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFC", question or "").strip())
    if not text:
        return None

    full = False
    section_index: int | None = None
    section_range: tuple[int, int] | None = None
    section_query: str | None = None
    part: int | None = None
    explicit = False
    is_vi = False
    raw_target = ""

    full_match = _OPEN_FILE_FULL_PREFIX_PATTERN.match(text)
    if full_match:
        full = True
        if full_match.group("vi_verb"):
            is_vi = True
            explicit = bool(full_match.group("vi_noun"))
            raw_target = full_match.group("vi_rest") or ""
        else:
            explicit = bool(full_match.group("noun"))
            raw_target = full_match.group("rest") or ""
    else:
        prefix_match = _OPEN_FILE_PREFIX_MODIFIER_PATTERN.match(text)
        matched_prefix = False
        if prefix_match:
            if prefix_match.group("vi_verb") and prefix_match.group("vi_kind"):
                matched_prefix = True
                is_vi = True
                explicit = bool(prefix_match.group("vi_noun"))
                kind = prefix_match.group("vi_kind").casefold()
                num = int(prefix_match.group("vi_num"))
                if kind == "mục":
                    section_index = num
                else:
                    part = num
                raw_target = prefix_match.group("vi_rest") or ""
            elif prefix_match.group("verb") and prefix_match.group("kind"):
                matched_prefix = True
                explicit = bool(prefix_match.group("noun"))
                kind = prefix_match.group("kind").casefold()
                num = int(prefix_match.group("num"))
                if kind == "section":
                    section_index = num
                else:
                    part = num
                raw_target = prefix_match.group("rest") or ""

        if not matched_prefix:
            explicit_match = _OPEN_FILE_EXPLICIT_PATTERN.match(text)
            if explicit_match:
                explicit = True
                if explicit_match.group(2) is not None:
                    is_vi = True
                    raw_target = explicit_match.group(2)
                else:
                    raw_target = explicit_match.group(1)
            else:
                bare_match = _OPEN_FILE_BARE_PATTERN.match(text)
                if not bare_match:
                    return None
                if bare_match.group(2) is not None:
                    is_vi = True
                    raw_target = bare_match.group(2)
                else:
                    raw_target = bare_match.group(1)

    cleaned_raw = raw_target.strip().rstrip(".!?")
    delim_match = _OPEN_SUFFIX_DELIMITER_PATTERN.search(cleaned_raw)
    if delim_match:
        target_part = cleaned_raw[: delim_match.start()]
        suffix_part = cleaned_raw[delim_match.end() :].strip()
        if suffix_part:
            sec_part_m = _SUFFIX_SEC_PART_PATTERN.match(suffix_part)
            sec_range_m = _SUFFIX_SEC_RANGE_PATTERN.match(suffix_part)
            sec_idx_m = _SUFFIX_SEC_INDEX_PATTERN.match(suffix_part)
            part_m = _SUFFIX_PART_PATTERN.match(suffix_part)
            full_m = _SUFFIX_FULL_PATTERN.match(suffix_part)
            if sec_part_m:
                section_index = int(sec_part_m.group(1))
                part = int(sec_part_m.group(2))
            elif sec_range_m:
                start_i = int(sec_range_m.group(1))
                end_i = int(sec_range_m.group(2))
                section_range = (min(start_i, end_i), max(start_i, end_i))
            elif sec_idx_m:
                section_index = int(sec_idx_m.group(1))
            elif part_m:
                part = int(part_m.group(1))
            elif full_m:
                full = True
            else:
                section_query = suffix_part
            if _VI_CHAR_PATTERN.search(suffix_part) or re.match(
                r"^(?:mục|phần|trang|toàn\s+bộ)\b", suffix_part, re.IGNORECASE
            ):
                is_vi = True
    else:
        target_part = cleaned_raw

    target = _clean_open_target(target_part)
    if not target:
        return None
    if not is_vi and _VI_CHAR_PATTERN.search(text):
        is_vi = True
    return {
        "target": target,
        "explicit": explicit,
        "full": full,
        "section_index": section_index,
        "section_range": section_range,
        "section_query": section_query,
        "part": part,
        "language": "vi" if is_vi else "en",
    }


def parse_open_file_command(question: str) -> tuple[str, bool] | None:
    """Parse an 'Open <filename>' or Vietnamese 'Mở <tài liệu>' command."""
    parsed = parse_open_file_request(question)
    if parsed is None:
        return None
    return (parsed["target"], parsed["explicit"])


def score_uploaded_files(query: str, candidates: list[dict]) -> list[dict]:
    """Tiered accent-folded file matching over openable upload records."""
    cleaned = _clean_open_target(query)
    if not cleaned:
        return []
    query_lower = unicodedata.normalize("NFC", cleaned).casefold()
    query_norm = _normalize_lookup(cleaned)
    query_folded = _normalize_lookup_folded(cleaned)
    query_tokens = [token for token in query_norm.split() if token]
    query_folded_tokens = [token for token in query_folded.split() if token]
    if not query_norm:
        return []

    scored: list[tuple[tuple[float, int, int, int], dict]] = []
    for idx, item in enumerate(candidates):
        filename = item["filename"]
        stem = Path(filename).stem
        title = item.get("title", "")
        record_key = item.get("record_key", "")
        filename_lower = unicodedata.normalize("NFC", filename).casefold()
        stem_lower = unicodedata.normalize("NFC", stem).casefold()
        stem_norm = _normalize_lookup(stem)
        title_norm = _normalize_lookup(title)
        record_norm = _normalize_lookup(record_key)
        filename_norm = _normalize_lookup(filename)
        stem_folded = _normalize_lookup_folded(stem)
        title_folded = _normalize_lookup_folded(title)
        record_folded = _normalize_lookup_folded(record_key)
        filename_folded = _normalize_lookup_folded(filename)
        status_rank = 0 if item["status"] == "approved" else 1

        tier: float | None = None
        length_diff = 0
        if filename_lower == query_lower:
            tier = 0
        elif stem_lower == query_lower:
            tier = 1
        elif query_norm in {stem_norm, title_norm, record_norm}:
            tier = 2
        elif query_folded and query_folded in {
            stem_folded,
            title_folded,
            record_folded,
        }:
            tier = 2.5
        elif (
            query_norm in stem_norm
            or query_norm in title_norm
            or query_norm in filename_norm
        ):
            tier = 3
            length_diff = min(
                abs(len(value) - len(query_norm))
                for value in (stem_norm, title_norm, filename_norm)
                if query_norm in value
            )
        elif query_folded and (
            query_folded in stem_folded
            or query_folded in title_folded
            or query_folded in filename_folded
        ):
            tier = 3.5
            length_diff = min(
                abs(len(value) - len(query_folded))
                for value in (stem_folded, title_folded, filename_folded)
                if query_folded in value
            )
        elif query_tokens and all(
            token in f"{stem_norm} {title_norm} {filename_norm}".split()
            for token in query_tokens
        ):
            tier = 4
            length_diff = abs(len(stem_norm) - len(query_norm))
        elif query_folded_tokens and all(
            token in f"{stem_folded} {title_folded} {filename_folded}".split()
            for token in query_folded_tokens
        ):
            tier = 4.5
            length_diff = abs(len(stem_folded) - len(query_folded))

        if tier is not None:
            scored.append(((tier, status_rank, length_diff, idx), item))

    if not scored:
        return []
    scored.sort(key=lambda entry: entry[0])
    best_tier, best_status = scored[0][0][0], scored[0][0][1]
    return [
        item
        for (tier, status_rank, _, _), item in scored
        if tier == best_tier and status_rank == best_status
    ]


def score_uploaded_sections(query: str, approved_rows: list) -> list[dict]:
    """Tiered accent-folded section-heading matching across approved documents."""
    cleaned = _clean_open_target(query)
    if not cleaned:
        return []
    query_lower = unicodedata.normalize("NFC", cleaned).casefold()
    query_norm = _normalize_lookup(cleaned)
    query_folded = _normalize_lookup_folded(cleaned)
    query_tokens = [token for token in query_norm.split() if token]
    query_folded_tokens = [token for token in query_folded.split() if token]
    if not query_norm:
        return []

    scored: list[tuple[tuple[float, int, int, int], dict]] = []
    for doc_idx, row in enumerate(approved_rows):
        import_id = row["import_id"]
        filename = row["source_filename"]
        if not import_id or not filename:
            continue
        try:
            document = json.loads(row["document_json"])
        except (TypeError, ValueError):
            continue
        if not isinstance(document, dict):
            continue

        ordered_headings: list[tuple[int, str]] = []
        for raw_sec in document.get("sections") or []:
            if not isinstance(raw_sec, dict):
                continue
            content = str(raw_sec.get("content") or "").strip()
            if not content:
                continue
            heading = str(raw_sec.get("heading") or "").strip() or "Section"
            ordered_headings.append((len(ordered_headings) + 1, heading))

        qa_pairs = [
            q for q in (document.get("qa_pairs") or []) if isinstance(q, dict)
        ]
        if any(str(q.get("question") or "").strip() for q in qa_pairs):
            ordered_headings.append(
                (len(ordered_headings) + 1, "Questions and answers")
            )

        category = document.get("category", "")
        title = document.get("title", Path(filename).stem)
        media_type = _guess_media_type(filename, row["media_type"])
        doc_id = Path(filename).stem
        url = f"/datasets/imports/{import_id}/file"

        for sec_idx, heading in ordered_headings:
            heading_lower = unicodedata.normalize("NFC", heading).casefold()
            heading_norm = _normalize_lookup(heading)
            heading_folded = _normalize_lookup_folded(heading)

            tier: float | None = None
            length_diff = 0
            if heading_lower == query_lower:
                tier = 0
            elif heading_norm == query_norm:
                tier = 1
            elif query_folded and heading_folded == query_folded:
                tier = 1.5
            elif len(query_norm) >= 4 and query_norm in heading_norm:
                tier = 2
                length_diff = abs(len(heading_norm) - len(query_norm))
            elif (
                len(query_folded) >= 4
                and query_folded
                and query_folded in heading_folded
            ):
                tier = 2.5
                length_diff = abs(len(heading_folded) - len(query_folded))
            elif len(query_tokens) >= 2 and all(
                token in heading_norm.split() for token in query_tokens
            ):
                tier = 3
                length_diff = abs(len(heading_norm) - len(query_norm))
            elif len(query_folded_tokens) >= 2 and all(
                token in heading_folded.split() for token in query_folded_tokens
            ):
                tier = 3.5
                length_diff = abs(len(heading_folded) - len(query_folded))

            if tier is not None:
                scored.append(
                    (
                        (tier, length_diff, doc_idx, sec_idx),
                        {
                            "import_id": import_id,
                            "filename": filename,
                            "doc_id": doc_id,
                            "title": title,
                            "record_key": row["record_key"],
                            "category": category,
                            "media_type": media_type,
                            "url": url,
                            "section_index": sec_idx,
                            "section_heading": heading,
                        },
                    )
                )

    if not scored:
        return []
    scored.sort(key=lambda entry: entry[0])
    best_tier = scored[0][0][0]
    return [item for (tier, _, _, _), item in scored if tier == best_tier]
