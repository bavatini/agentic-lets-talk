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
