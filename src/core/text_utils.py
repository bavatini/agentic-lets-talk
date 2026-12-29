"""Shared Unicode/Vietnamese normalization and GFM Markdown table helpers."""

import re
import unicodedata

TABLE_SEP_CELL_PATTERN = re.compile(r"^:?-{3,}:?$")


def fold_vietnamese(value: str) -> str:
    """Fold Vietnamese diacritics and đ/Đ to ASCII equivalents while keeping NFC base."""
    normalized = unicodedata.normalize("NFC", value or "")
    replaced = normalized.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", replaced)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def normalize_lookup(value: str) -> str:
    """Normalize text for case-insensitive token/substring lookup."""
    folded = unicodedata.normalize("NFC", value or "").casefold()
    cleaned = re.sub(r"[^\w]+", " ", folded).replace("_", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_lookup_folded(value: str) -> str:
    """Normalize text with Vietnamese diacritics folded for accent-insensitive lookup."""
    return normalize_lookup(fold_vietnamese(value))


def split_pipe_cells(line: str) -> list[str]:
    """Split a Markdown table row into trimmed cells, preserving escaped pipes."""
    stripped = line.strip()
    if stripped.startswith("|") and stripped.endswith("|") and len(stripped) >= 2:
        stripped = stripped[1:-1]
    elif stripped.startswith("|"):
        stripped = stripped[1:]
    return [cell.strip() for cell in re.split(r"(?<!\\)\|", stripped)]


def is_table_separator_row(line: str, min_cols: int = 2) -> bool:
    """Return True when a line is a GFM Markdown table separator row."""
    if "|" not in line:
        return False
    cells = split_pipe_cells(line)
    return len(cells) >= min_cols and all(
        TABLE_SEP_CELL_PATTERN.fullmatch(cell) for cell in cells
    )


def format_gfm_row(cells: list[str], width: int) -> str:
    """Format cells as a pipe-framed GFM row padded to the exact column width."""
    padded = list(cells)
    if len(padded) < width:
        padded.extend([""] * (width - len(padded)))
    return "| " + " | ".join(padded) + " |"


_UNORDERED_BULLET_LINE_PATTERN = re.compile(
    r"^([ \t]*)(?:[•·∙◦▪▫‣●○■□]|\.)[ \t]+(?=\S)"
)
_FENCE_LINE_PATTERN = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")


def normalize_markdown_bullets(text: str) -> str:
    """Convert dot/symbol unordered bullets to hyphen ('- '), skipping tables and code fences."""
    if not text:
        return text
    lines = text.splitlines()
    output: list[str] = []
    fence_char = ""
    fence_len = 0
    for line in lines:
        fence_match = _FENCE_LINE_PATTERN.match(line)
        if fence_char:
            output.append(line)
            if fence_match:
                marker = fence_match.group(1)
                if marker[0] == fence_char and len(marker) >= fence_len:
                    fence_char = ""
                    fence_len = 0
            continue
        if fence_match:
            marker = fence_match.group(1)
            fence_char = marker[0]
            fence_len = len(marker)
            output.append(line)
            continue
        if line.lstrip().startswith("|"):
            output.append(line)
            continue
        output.append(_UNORDERED_BULLET_LINE_PATTERN.sub(r"\1- ", line, count=1))
    result = "\n".join(output)
    if text.endswith("\n"):
        result += "\n"
    return result


_INLINE_UNICODE_BULLET_PATTERN = re.compile(
    r"(?<=[^\n])[ \t]*([•·∙◦▪▫‣●○■□])[ \t]+"
)
_HORIZONTAL_RULE_PATTERN = re.compile(r"^[-*_]{3,}$")
_SPEECH_UNORDERED_BULLET_PATTERN = re.compile(
    r"^(?:[-*+•·∙◦▪▫‣●○■□–—]\s+|\.\s+(?=\S))(.*)$"
)
_SPEECH_NUMBERED_BULLET_PATTERN = re.compile(r"^\d+[.)]\s+(.*)$")
_SPEECH_LETTERED_BULLET_PATTERN = re.compile(r"^([a-zA-Z][.)])\s+(.*)$")
_SPEECH_HEADING_PATTERN = re.compile(r"^#{1,6}\s+(.*)$")
_INLINE_MARKDOWN_CHARS = re.compile(r"[#*`_~>|]")


def _strip_inline_markdown(text: str) -> str:
    return re.sub(r"\s+", " ", _INLINE_MARKDOWN_CHARS.sub("", text)).strip()


def normalize_markdown_for_speech(text: str) -> str:
    """Normalize Markdown lists, tables, and headings into pause-separated speech text."""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"```[\s\S]*?```", " Code block omitted. ", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = cleaned.replace(r"\$", "$")
    cleaned = _INLINE_UNICODE_BULLET_PATTERN.sub(r"\n\1 ", cleaned)

    segments: list[tuple[str, bool]] = []
    for block in re.split(r"\n\s*\n", cleaned):
        current: list[str] = []
        current_is_bullet = False

        def _flush() -> None:
            nonlocal current, current_is_bullet
            if current:
                joined = re.sub(r"\s+", " ", " ".join(current)).strip()
                if joined:
                    segments.append((joined, current_is_bullet))
                current = []
                current_is_bullet = False

        for raw_line in block.splitlines():
            line = raw_line.strip()
            if not line or _HORIZONTAL_RULE_PATTERN.fullmatch(line):
                continue
            if is_table_separator_row(line):
                _flush()
                continue
            if raw_line.lstrip().startswith("|"):
                _flush()
                cells = [
                    cell
                    for cell in (_strip_inline_markdown(c) for c in split_pipe_cells(line))
                    if cell
                ]
                if cells:
                    segments.append((", ".join(cells), False))
                continue

            heading_match = _SPEECH_HEADING_PATTERN.match(line)
            if heading_match:
                _flush()
                heading_text = _strip_inline_markdown(heading_match.group(1))
                if heading_text:
                    current.append(heading_text)
                    current_is_bullet = False
                continue

            unordered_match = _SPEECH_UNORDERED_BULLET_PATTERN.match(line)
            if unordered_match:
                _flush()
                item_text = unordered_match.group(1).strip()
                while True:
                    nested_match = _SPEECH_UNORDERED_BULLET_PATTERN.match(item_text)
                    if not nested_match:
                        break
                    item_text = nested_match.group(1).strip()
                item_text = _strip_inline_markdown(item_text)
                if item_text:
                    current.append(item_text)
                    current_is_bullet = True
                continue

            numbered_match = _SPEECH_NUMBERED_BULLET_PATTERN.match(line)
            if numbered_match:
                _flush()
                item_text = _strip_inline_markdown(numbered_match.group(1))
                if item_text:
                    current.append(item_text)
                    current_is_bullet = True
                continue

            lettered_match = _SPEECH_LETTERED_BULLET_PATTERN.match(line)
            if lettered_match:
                _flush()
                label = lettered_match.group(1)
                body = _strip_inline_markdown(lettered_match.group(2))
                if body:
                    current.append(f"{label} {body}")
                    current_is_bullet = True
                continue

            plain = _strip_inline_markdown(line)
            if plain:
                current.append(plain)

        _flush()

    normalized_segments: list[str] = []
    for index, (seg, is_bullet) in enumerate(segments):
        seg = re.sub(r"\s+", " ", seg).strip()
        if not seg:
            continue
        if index < len(segments) - 1:
            if is_bullet and len(seg) > 1 and seg[-1] in ";,":
                seg = f"{seg[:-1]}."
            elif seg[-1] not in ".!?:;,":
                seg = f"{seg}."
        normalized_segments.append(seg)

    return re.sub(r"\s+", " ", " ".join(normalized_segments)).strip()
