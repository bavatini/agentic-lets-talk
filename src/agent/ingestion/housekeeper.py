"""Housekeeper service to audit and safely clean oldest records and local data."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import unicodedata
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from src.agent.ingestion.store import ManualUploadStore
from src.agent.issue_logging import get_issue_logger
from src.agent.settings import DATA_DIR
from src.api import chat_history
from src.api.tts_service import CACHE_DIR as DEFAULT_TTS_CACHE_DIR

issue_logger = get_issue_logger()

ALLOWED_SCOPES = frozenset(
    {
        "records",
        "pending_imports",
        "rejected_imports",
        "imports",
        "orphans",
        "chats",
        "logs",
        "cache",
        "all",
    }
)
_CATEGORY_SCOPES = frozenset(
    {"records", "pending_imports", "rejected_imports", "imports"}
)
_CACHE_EXTENSIONS = frozenset({".mp3", ".wav", ".bin", ".tmp"})
_DEFAULT_LOG_FILENAMES = {
    "query_log": "query_log.jsonl",
    "review_queue": "review_queue.jsonl",
    "upload_audit": "upload_audit.jsonl",
    "edge_case_proposals": "edge_case_proposals.jsonl",
    "policy_proposals": "policy_proposals.jsonl",
}
_TIMESTAMP_KEYS = ("ts", "timestamp", "created_at")

_MAX_LIMIT = 500
_MAX_DISPLAY_ITEMS = 20

_CONFIRM_EN_RE = re.compile(
    r"^(?:confirm|approve|execute)\s+(?:housekeeper|cleanup|clean)\s+([a-f0-9]{6,16})$",
    re.IGNORECASE,
)
_CANCEL_EN_RE = re.compile(
    r"^(?:cancel|abort)\s+(?:housekeeper|cleanup|clean)\s+([a-f0-9]{6,16})$",
    re.IGNORECASE,
)
_CONFIRM_VI_RE = re.compile(
    r"^(?:xác\s+nhận)\s+(?:dọn\s+dẹp|housekeeper)\s+([a-f0-9]{6,16})$",
    re.IGNORECASE,
)
_CANCEL_VI_RE = re.compile(
    r"^(?:hủy|huỷ)\s+(?:dọn\s+dẹp|housekeeper)\s+([a-f0-9]{6,16})$",
    re.IGNORECASE,
)

_QUESTION_GUARD_RE = re.compile(
    r"^(?:"
    r"what(?:'s|\s)|why(?:'s|\s)|who(?:'s|\s)|where(?:'s|\s)|when(?:'s|\s)|how(?:'s|\s)|"
    r"is\s|are\s|does\s|do\s|did\s|"
    r"explain\s|describe\s|tell\s+me\s+about\s|open\s|mở\s|"
    r"tại\s+sao\s|là\s+gì|giải\s+thích\s|như\s+thế\s+nào"
    r")",
    re.IGNORECASE,
)
_VI_FINANCIAL_AUDIT_GUARD_RE = re.compile(
    r"^(?:báo\s+cáo\s+kiểm\s+toán|kiểm\s+toán\b)",
    re.IGNORECASE,
)
_VI_CHAR_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)
_HOUSEKEEPER_WORD_RE = re.compile(r"\b(?:housekeeper|housekeeping)\b", re.IGNORECASE)
_IMPERATIVE_PREFIX_RE = re.compile(
    r"^(?:(?:please|can\s+you|could\s+you|run|hãy|vui\s+lòng|làm\s+ơn|giúp\s+tôi)\s+)*"
    r"(?P<verb>audit|inspect|check|list|show|report|clean\s+up|cleanup|clean|purge|prune|delete|remove|compact|vacuum|"
    r"kiểm\s+tra|rà\s+soát|thống\s+kê|dọn\s+dẹp|dọn|xóa|xoá|làm\s+sạch|nén)\b",
    re.IGNORECASE,
)
_CLEAN_VERB_RE = re.compile(
    r"\b(?:clean\s+up|cleanup|clean|purge|prune|delete|remove|dọn\s+dẹp|dọn|xóa|xoá|làm\s+sạch)\b",
    re.IGNORECASE,
)
_COMPACT_VERB_RE = re.compile(r"\b(?:compact|vacuum|nén)\b", re.IGNORECASE)
_AUDIT_VERB_RE = re.compile(
    r"\b(?:audit|inspect|check|list|show|report|kiểm\s+tra|rà\s+soát|thống\s+kê)\b",
    re.IGNORECASE,
)

_AGE_SIGNAL_RE = re.compile(
    r"\b(?:oldest|older\s+than|before\s+\d{4}-\d{2}-\d{2}|keep\s+(?:the\s+)?(?:latest|newest|last)|"
    r"keep\s+(?:only\s+)?\d+\s+(?:latest|newest|most\s+recent))\b"
    r"|(?:cũ\s+nhất|cũ\s+hơn|trước\s+\d{4}-\d{2}-\d{2}|giữ\s+(?:lại\s+)?\d+[^\n]{0,24}(?:mới\s+nhất|gần\s+nhất))",
    re.IGNORECASE,
)
_OP_TARGET_SIGNAL_RE = re.compile(
    r"\b(?:orphans?|rejected\s+(?:imports?|uploads?)|pending\s+(?:imports?|uploads?)|"
    r"superseded\s+(?:imports?|uploads?)|tts\s+cache|audio\s+cache|query\s+logs?|"
    r"review\s+queue|audit\s+logs?|chat\s+history|storage|database)\b"
    r"|(?:bộ\s+nhớ\s+đệm\s+tts|bộ\s+nhớ\s+đệm|tệp\s+mồ\s+côi|file\s+mồ\s+côi|"
    r"lịch\s+sử\s+trò\s+chuyện|nhật\s+ký|bộ\s+lưu\s+trữ|cơ\s+sở\s+dữ\s+liệu)",
    re.IGNORECASE,
)

_OLDER_THAN_EN_RE = re.compile(
    r"\bolder\s+than\s+(\d+(?:\.\d+)?)\s*(hour|hr|day|week|month|year)s?\b",
    re.IGNORECASE,
)
_OLDER_THAN_VI_RE = re.compile(
    r"cũ\s+hơn\s+(\d+(?:\.\d+)?)\s*(giờ|ngày|tuần|tháng|năm)\b",
    re.IGNORECASE,
)
_BEFORE_DATE_RE = re.compile(r"\b(?:before|trước)\s+(\d{4}-\d{2}-\d{2})\b", re.IGNORECASE)
_KEEP_LATEST_EN_RE = re.compile(
    r"\bkeep(?:\s+the)?\s+(?:latest|newest|last)\s+(\d+)\b"
    r"|\bkeep(?:\s+only)?\s+(\d+)\s+(?:latest|newest|most\s+recent)\b",
    re.IGNORECASE,
)
_KEEP_LATEST_VI_RE = re.compile(
    r"giữ\s+(?:lại\s+)?(\d+)(?:\s+[^\d,.!?]{1,24}?)?\s+(?:mới\s+nhất|gần\s+nhất)",
    re.IGNORECASE,
)

_LIMIT_PATTERNS = (
    re.compile(r"\b(?:top|first)?\s*(\d+)\s+(?:oldest|earliest)\b", re.IGNORECASE),
    re.compile(r"\b(?:oldest|earliest)\s+(\d+)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:clean\s+up|cleanup|clean|purge|prune|delete|remove|audit|list|show)\s+(\d+)\s+"
        r"(?:oldest|earliest|records?|documents?|files?|imports?|uploads?|orphans?|chats?|conversations?|logs?|entries|items?|cache)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:xóa|xoá|dọn\s+dẹp|dọn|làm\s+sạch|kiểm\s+tra|rà\s+soát|thống\s+kê)?\s*(\d+)\s+"
        r"(?:bản\s+ghi|tài\s+liệu|tệp|file|bản\s+nhập|cuộc\s+trò\s+chuyện|trò\s+chuyện|mục|nhật\s+ký|tệp\s+mồ\s+côi)\s+cũ\s+nhất",
        re.IGNORECASE,
    ),
    re.compile(
        r"cũ\s+nhất\s+(\d+)\b",
        re.IGNORECASE,
    ),
)

_PLURAL_NOUN_RE = re.compile(
    r"\b(?:records|documents|files|imports|uploads|orphans|chats|conversations|logs|entries|items)\b"
    r"|(?:các|những)\s+(?:bản\s+ghi|tài\s+liệu|tệp|file|bản\s+nhập|cuộc\s+trò\s+chuyện|trò\s+chuyện|mục|nhật\s+ký)",
    re.IGNORECASE,
)
_SINGULAR_NOUN_RE = re.compile(
    r"\b(?:record|document|file|import|upload|orphan|chat|conversation|log\s+entry|entry|item)\b"
    r"|(?:bản\s+ghi|tài\s+liệu|tệp|file|bản\s+nhập|cuộc\s+trò\s+chuyện|mục)\s+cũ\s+nhất",
    re.IGNORECASE,
)

_CATEGORY_EXPLICIT_RE = re.compile(
    r"(?:in|from|for|of|trong|ở|từ|thuộc)\s+(?:category|danh\s+mục)\s+([a-z0-9][a-z0-9_-]*)",
    re.IGNORECASE,
)
_CATEGORY_SHORT_RE = re.compile(
    r"\b(?:in|from|for|of|trong|ở|từ|thuộc)\s+(?:the\s+)?([a-z0-9][a-z0-9_-]*)",
    re.IGNORECASE,
)
_CATEGORY_STOPWORDS = frozenset(
    {
        "the",
        "all",
        "any",
        "local",
        "storage",
        "database",
        "db",
        "system",
        "days",
        "day",
        "weeks",
        "week",
        "months",
        "month",
        "years",
        "year",
        "hours",
        "hour",
        "hrs",
        "hr",
        "data",
        "records",
        "record",
        "documents",
        "document",
        "files",
        "file",
        "imports",
        "import",
        "uploads",
        "upload",
        "orphans",
        "orphan",
        "chats",
        "chat",
        "conversations",
        "conversation",
        "logs",
        "log",
        "cache",
        "tts",
        "audio",
        "oldest",
        "earliest",
        "latest",
        "newest",
        "last",
        "pending",
        "rejected",
        "approved",
        "superseded",
        "history",
        "audit",
        "query",
        "review",
        "queue",
        "category",
        "entries",
        "entry",
        "items",
        "item",
        "housekeeper",
        "housekeeping",
        "this",
        "that",
        "my",
        "our",
        "app",
        "now",
        "please",
        "than",
        "before",
        "danh",
        "mục",
        "ngày",
        "tuần",
        "tháng",
        "năm",
        "giờ",
        "tất",
        "cả",
        "cũ",
        "mới",
        "nhất",
        "dữ",
        "liệu",
        "bản",
        "ghi",
        "tài",
        "hệ",
        "thống",
        "lịch",
        "sử",
        "nhật",
        "ký",
        "trò",
        "chuyện",
        "tệp",
        "mồ",
        "côi",
    }
)

_UNIT_HOURS_EN = {
    "hour": 1.0,
    "hr": 1.0,
    "day": 24.0,
    "week": 24.0 * 7,
    "month": 24.0 * 30,
    "year": 24.0 * 365,
}
_UNIT_HOURS_VI = {
    "giờ": 1.0,
    "ngày": 24.0,
    "tuần": 24.0 * 7,
    "tháng": 24.0 * 30,
    "năm": 24.0 * 365,
}

_SCOPE_LABELS_EN = {
    "records": "approved records",
    "pending_imports": "pending imports",
    "rejected_imports": "rejected/superseded imports",
    "imports": "imports & uploads",
    "orphans": "orphan upload files",
    "chats": "chat history",
    "logs": "JSONL logs",
    "cache": "TTS cache",
    "all": "all local data",
}
_SCOPE_LABELS_VI = {
    "records": "bản ghi đã duyệt",
    "pending_imports": "bản nhập đang chờ",
    "rejected_imports": "bản nhập bị từ chối/đã thay thế",
    "imports": "bản nhập & tệp tải lên",
    "orphans": "tệp tải lên mồ côi",
    "chats": "lịch sử trò chuyện",
    "logs": "nhật ký JSONL",
    "cache": "bộ nhớ đệm TTS",
    "all": "toàn bộ dữ liệu cục bộ",
}


def _detect_scope(text: str) -> str:
    lowered = text.casefold()
    if re.search(r"\borphans?\b|tệp\s+mồ\s+côi|file\s+mồ\s+côi", lowered):
        return "orphans"
    if re.search(
        r"\bpending\s+(?:imports?|uploads?|records?)\b|bản\s+nhập\s+(?:đang\s+)?chờ|tải\s+lên\s+(?:đang\s+)?chờ",
        lowered,
    ):
        return "pending_imports"
    if re.search(
        r"\b(?:rejected|superseded)\s+(?:imports?|uploads?|records?)\b|bản\s+nhập\s+bị\s+từ\s+chối|đã\s+thay\s+thế",
        lowered,
    ):
        return "rejected_imports"
    if re.search(r"\b(?:tts\s+cache|audio\s+cache|cache)\b|bộ\s+nhớ\s+đệm", lowered):
        return "cache"
    if re.search(
        r"\b(?:query\s+logs?|review\s+queue|audit\s+logs?|logs?|log\s+entr(?:y|ies))\b|nhật\s+ký",
        lowered,
    ):
        return "logs"
    if re.search(
        r"\b(?:chat\s+history|chats?|conversations?)\b|lịch\s+sử\s+trò\s+chuyện|cuộc\s+trò\s+chuyện|trò\s+chuyện",
        lowered,
    ):
        return "chats"
    if re.search(r"\b(?:imports?|uploads?)\b|bản\s+nhập|tải\s+lên", lowered):
        return "imports"
    if re.search(
        r"\b(?:records?|documents?|files?)\b|bản\s+ghi|tài\s+liệu|tệp|file",
        lowered,
    ):
        return "records"
    return "all"


def parse_housekeeper_request(question: str) -> dict | None:
    """Parse an English or Vietnamese housekeeper audit/clean/compact/confirm request."""
    text = re.sub(r"\s+", " ", unicodedata.normalize("NFC", question or "").strip())
    if not text:
        return None
    stripped_punct = text.rstrip(".!?").strip()

    for pattern, action, lang in (
        (_CONFIRM_EN_RE, "confirm", "en"),
        (_CANCEL_EN_RE, "cancel", "en"),
        (_CONFIRM_VI_RE, "confirm", "vi"),
        (_CANCEL_VI_RE, "cancel", "vi"),
    ):
        match = pattern.match(stripped_punct)
        if match:
            return {
                "action": action,
                "token": match.group(1).casefold(),
                "language": lang,
            }

    if _QUESTION_GUARD_RE.match(stripped_punct):
        return None
    if _VI_FINANCIAL_AUDIT_GUARD_RE.match(stripped_punct):
        return None

    has_housekeeper_word = bool(_HOUSEKEEPER_WORD_RE.search(stripped_punct))
    has_imperative = bool(_IMPERATIVE_PREFIX_RE.match(stripped_punct))
    has_age_signal = bool(_AGE_SIGNAL_RE.search(stripped_punct))
    has_op_target = bool(_OP_TARGET_SIGNAL_RE.search(stripped_punct))

    if not has_housekeeper_word:
        if not has_imperative or not (has_age_signal or has_op_target):
            return None

    is_vi = bool(
        _VI_CHAR_RE.search(stripped_punct)
        or re.search(
            r"\b(?:dọn\s+dẹp|dọn|kiểm\s+tra|rà\s+soát|thống\s+kê|bản\s+ghi|cũ\s+nhất|cũ\s+hơn)\b",
            stripped_punct,
            re.IGNORECASE,
        )
    )

    if _CLEAN_VERB_RE.search(stripped_punct):
        action = "clean"
    elif _COMPACT_VERB_RE.search(stripped_punct):
        action = "compact"
    elif _AUDIT_VERB_RE.search(stripped_punct):
        action = "audit"
    else:
        action = "audit"

    scope = _detect_scope(stripped_punct)

    older_than_hours: float | None = None
    older_en = _OLDER_THAN_EN_RE.search(stripped_punct)
    older_vi = _OLDER_THAN_VI_RE.search(stripped_punct)
    if older_en:
        qty = float(older_en.group(1))
        unit = older_en.group(2).casefold()
        if qty > 0:
            older_than_hours = qty * _UNIT_HOURS_EN[unit]
    elif older_vi:
        qty = float(older_vi.group(1))
        unit = older_vi.group(2).casefold()
        if qty > 0:
            older_than_hours = qty * _UNIT_HOURS_VI[unit]

    before: str | None = None
    before_match = _BEFORE_DATE_RE.search(stripped_punct)
    if before_match:
        candidate_date = before_match.group(1)
        try:
            datetime.strptime(candidate_date, "%Y-%m-%d")
            before = candidate_date
        except ValueError:
            before = None

    keep_latest: int | None = None
    keep_en = _KEEP_LATEST_EN_RE.search(stripped_punct)
    keep_vi = _KEEP_LATEST_VI_RE.search(stripped_punct)
    if keep_en:
        raw_keep = keep_en.group(1) or keep_en.group(2)
        keep_latest = max(0, min(int(raw_keep), _MAX_LIMIT))
    elif keep_vi:
        keep_latest = max(0, min(int(keep_vi.group(1)), _MAX_LIMIT))

    # Strip age/date/keep clauses before parsing item count so their numbers don't collide.
    limit_scan = _OLDER_THAN_EN_RE.sub(" ", stripped_punct)
    limit_scan = _OLDER_THAN_VI_RE.sub(" ", limit_scan)
    limit_scan = _BEFORE_DATE_RE.sub(" ", limit_scan)
    limit_scan = _KEEP_LATEST_EN_RE.sub(" ", limit_scan)
    limit_scan = _KEEP_LATEST_VI_RE.sub(" ", limit_scan)

    limit: int | None = None
    for pat in _LIMIT_PATTERNS:
        m = pat.search(limit_scan)
        if m:
            raw_num = int(m.group(1))
            if raw_num > 0:
                limit = min(raw_num, _MAX_LIMIT)
                break

    singular = False
    if (
        limit is None
        and older_than_hours is None
        and before is None
        and keep_latest is None
        and action == "clean"
        and re.search(r"\b(?:oldest|earliest)\b|cũ\s+nhất", stripped_punct, re.IGNORECASE)
        and not _PLURAL_NOUN_RE.search(limit_scan)
        and _SINGULAR_NOUN_RE.search(limit_scan)
    ):
        limit = 1
        singular = True

    category: str | None = None
    cat_explicit = _CATEGORY_EXPLICIT_RE.search(stripped_punct)
    if cat_explicit:
        candidate = cat_explicit.group(1).strip(".,;:!?").casefold()
        if candidate:
            category = candidate
    else:
        for cat_match in _CATEGORY_SHORT_RE.finditer(stripped_punct):
            candidate = cat_match.group(1).strip(".,;:!?").casefold()
            if not candidate or candidate in _CATEGORY_STOPWORDS or candidate.isdigit():
                continue
            category = candidate
            break

    return {
        "action": action,
        "scope": scope,
        "limit": limit,
        "older_than_hours": older_than_hours,
        "before": before,
        "keep_latest": keep_latest,
        "category": category,
        "singular": singular,
        "language": "vi" if is_vi else "en",
    }


def _parse_iso_dt(raw: str | None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.1f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} B"


def _short_ts(raw: str | None) -> str:
    dt = _parse_iso_dt(raw)
    if dt is None:
        return str(raw or "")[:19]
    return dt.strftime("%Y-%m-%d %H:%M UTC")


def _truncate(text: str, max_len: int = 56) -> str:
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    cleaned = cleaned.replace("|", "/")
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max(1, max_len - 3)].rstrip() + "..."


def _line_hash(raw_line: str) -> str:
    return hashlib.sha256(raw_line.encode("utf-8")).hexdigest()


class Housekeeper:
    """Audit and safely remove oldest local records, imports, orphans, chats, logs, and cache."""

    def __init__(
        self,
        upload_store: ManualUploadStore | None = None,
        chat_db_path: Path | None = None,
        data_dir: Path | None = None,
        tts_cache_dir: Path | None = None,
        log_files: dict[str, Path] | None = None,
        on_knowledge_changed: Callable[[], None] | None = None,
        confirmation_ttl_seconds: int = 600,
    ):
        self.upload_store = upload_store if upload_store is not None else ManualUploadStore()
        self.data_dir = Path(data_dir) if data_dir is not None else Path(DATA_DIR)
        self.chat_db_path = (
            Path(chat_db_path)
            if chat_db_path is not None
            else self.data_dir / "chat_history.sqlite3"
            if data_dir is not None
            else Path(chat_history.DATABASE_PATH)
        )
        self.tts_cache_dir = (
            Path(tts_cache_dir)
            if tts_cache_dir is not None
            else self.data_dir / "tts_cache"
            if data_dir is not None
            else Path(DEFAULT_TTS_CACHE_DIR)
        )
        if log_files is not None:
            self.log_files = {k: Path(v) for k, v in log_files.items()}
        else:
            self.log_files = {
                name: self.data_dir / filename
                for name, filename in _DEFAULT_LOG_FILENAMES.items()
            }
        self.on_knowledge_changed = on_knowledge_changed
        self.confirmation_ttl_seconds = max(30, int(confirmation_ttl_seconds))
        self._lock = threading.Lock()
        self._pending_plans: dict[str, dict] = {}

    def _compute_cutoff(
        self,
        now_dt: datetime,
        older_than_hours: float | None = None,
        before: str | None = None,
    ) -> datetime | None:
        cutoffs: list[datetime] = []
        if older_than_hours is not None and older_than_hours > 0:
            cutoffs.append(now_dt - timedelta(hours=older_than_hours))
        if before:
            try:
                parsed = datetime.strptime(before.strip(), "%Y-%m-%d").replace(
                    tzinfo=timezone.utc
                )
                cutoffs.append(parsed)
            except ValueError:
                pass
        if not cutoffs:
            return None
        return min(cutoffs)

    def _collect_log_entries(self) -> list[dict]:
        entries: list[dict] = []
        for log_name, log_path in self.log_files.items():
            if not log_path.is_file():
                continue
            try:
                lines = log_path.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            for line_index, raw_line in enumerate(lines):
                if not raw_line.strip():
                    continue
                try:
                    payload = json.loads(raw_line)
                except (TypeError, ValueError):
                    continue
                if not isinstance(payload, dict):
                    continue
                raw_ts = None
                for key in _TIMESTAMP_KEYS:
                    if payload.get(key):
                        raw_ts = str(payload[key])
                        break
                dt = _parse_iso_dt(raw_ts)
                if dt is None:
                    continue
                preview = (
                    payload.get("question")
                    or payload.get("event")
                    or payload.get("phrase")
                    or log_name
                )
                entries.append(
                    {
                        "scope": "logs",
                        "log_name": log_name,
                        "log_path": str(log_path),
                        "line_index": line_index,
                        "line_hash": _line_hash(raw_line),
                        "label": f"{log_name}: {_truncate(str(preview), 44)}",
                        "category": "",
                        "timestamp": dt.isoformat(),
                        "_dt": dt,
                        "size_bytes": len((raw_line + "\n").encode("utf-8")),
                    }
                )
        entries.sort(key=lambda item: (item["_dt"], item["log_name"], item["line_index"]))
        return entries

    def _collect_cache_entries(self) -> list[dict]:
        root = self.tts_cache_dir.resolve()
        if not root.is_dir():
            return []
        entries: list[dict] = []
        for item in root.iterdir():
            if not item.is_file() or item.suffix not in _CACHE_EXTENSIONS:
                continue
            try:
                resolved = item.resolve()
                if resolved.parent != root:
                    continue
                stat = resolved.stat()
            except OSError:
                continue
            dt = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
            entries.append(
                {
                    "scope": "cache",
                    "path": str(resolved),
                    "label": item.name,
                    "category": "",
                    "timestamp": dt.isoformat(),
                    "_dt": dt,
                    "size_bytes": stat.st_size,
                }
            )
        entries.sort(key=lambda item: (item["_dt"], item["label"]))
        return entries

    def _collect_all_scopes(
        self,
        category: str | None = None,
        now_dt: datetime | None = None,
        protect_recent_chat_seconds: int = 60,
    ) -> tuple[dict[str, list[dict]], int]:
        ref_now = now_dt or datetime.now(timezone.utc)
        grouped: dict[str, list[dict]] = {}

        records = []
        for rec in self.upload_store.list_approved_records_ordered(
            category=category, oldest_first=True
        ):
            dt = _parse_iso_dt(rec.get("approved_at")) or datetime.min.replace(
                tzinfo=timezone.utc
            )
            records.append(
                {
                    "scope": "records",
                    "record_key": rec["record_key"],
                    "import_id": rec.get("import_id"),
                    "label": rec.get("filename") or rec.get("title") or rec["record_key"],
                    "category": rec.get("category") or "",
                    "timestamp": rec.get("approved_at") or dt.isoformat(),
                    "_dt": dt,
                    "size_bytes": int(rec.get("size_bytes") or 0),
                }
            )
        grouped["records"] = records

        pending_imports = []
        for imp in self.upload_store.list_imports_by_age(
            statuses=("pending",), category=category, include_superseded=False
        ):
            dt = _parse_iso_dt(imp.get("created_at")) or datetime.min.replace(
                tzinfo=timezone.utc
            )
            pending_imports.append(
                {
                    "scope": "pending_imports",
                    "import_id": imp["import_id"],
                    "record_key": imp.get("record_key") or "",
                    "label": imp.get("filename") or imp["import_id"],
                    "category": imp.get("category") or "",
                    "timestamp": imp.get("created_at") or dt.isoformat(),
                    "_dt": dt,
                    "size_bytes": int(imp.get("size_bytes") or 0),
                }
            )
        grouped["pending_imports"] = pending_imports

        rejected_imports = []
        for imp in self.upload_store.list_imports_by_age(
            statuses=("rejected",), category=category, include_superseded=True
        ):
            dt = _parse_iso_dt(imp.get("created_at")) or datetime.min.replace(
                tzinfo=timezone.utc
            )
            rejected_imports.append(
                {
                    "scope": "rejected_imports",
                    "import_id": imp["import_id"],
                    "record_key": imp.get("record_key") or "",
                    "status": imp.get("status") or "rejected",
                    "label": imp.get("filename") or imp["import_id"],
                    "category": imp.get("category") or "",
                    "timestamp": imp.get("created_at") or dt.isoformat(),
                    "_dt": dt,
                    "size_bytes": int(imp.get("size_bytes") or 0),
                }
            )
        grouped["rejected_imports"] = rejected_imports

        orphans = []
        for orph in self.upload_store.list_orphan_upload_files():
            dt = _parse_iso_dt(orph.get("modified_at")) or datetime.min.replace(
                tzinfo=timezone.utc
            )
            orphans.append(
                {
                    "scope": "orphans",
                    "path": orph["path"],
                    "label": orph["relative_path"],
                    "category": "",
                    "timestamp": orph.get("modified_at") or dt.isoformat(),
                    "_dt": dt,
                    "size_bytes": int(orph.get("size_bytes") or 0),
                }
            )
        grouped["orphans"] = orphans

        protect_cutoff = ref_now - timedelta(seconds=max(0, protect_recent_chat_seconds))
        chats = []
        skipped_active_chats = 0
        for chat in chat_history.list_chats_oldest(database_path=self.chat_db_path):
            dt = _parse_iso_dt(chat.get("updated_at") or chat.get("created_at"))
            if dt is not None and protect_recent_chat_seconds > 0 and dt >= protect_cutoff:
                skipped_active_chats += 1
                continue
            eff_dt = dt or datetime.min.replace(tzinfo=timezone.utc)
            chats.append(
                {
                    "scope": "chats",
                    "chat_id": chat["id"],
                    "label": _truncate(chat.get("title") or chat["id"], 50),
                    "category": "",
                    "timestamp": chat.get("updated_at") or chat.get("created_at") or eff_dt.isoformat(),
                    "_dt": eff_dt,
                    "size_bytes": max(0, int(chat.get("message_count") or 0)) * 256,
                    "message_count": int(chat.get("message_count") or 0),
                }
            )
        grouped["chats"] = chats
        grouped["logs"] = self._collect_log_entries()
        grouped["cache"] = self._collect_cache_entries()
        return grouped, skipped_active_chats

    @staticmethod
    def _filter_scope_items(
        items: list[dict],
        cutoff: datetime | None = None,
        keep_latest: int | None = None,
    ) -> list[dict]:
        filtered = list(items)
        if cutoff is not None:
            filtered = [item for item in filtered if item["_dt"] < cutoff]
        if keep_latest is not None:
            drop_count = max(0, len(items) - max(0, keep_latest))
            allowed_count = drop_count
            if cutoff is not None:
                # Intersection: items must be older than cutoff AND outside the newest keep_latest.
                keep_set = {id(item) for item in items[drop_count:]}
                filtered = [item for item in filtered if id(item) not in keep_set]
            else:
                filtered = items[:allowed_count]
        return filtered

    def audit(
        self,
        scope: str = "all",
        category: str | None = None,
        limit: int | None = None,
        older_than_hours: float | None = None,
        before: str | None = None,
        keep_latest: int | None = None,
        protect_recent_chat_seconds: int = 60,
        now: datetime | None = None,
    ) -> dict:
        if scope not in ALLOWED_SCOPES:
            raise ValueError(f"Unsupported housekeeper scope: {scope}")
        ref_now = now or datetime.now(timezone.utc)
        if ref_now.tzinfo is None:
            ref_now = ref_now.replace(tzinfo=timezone.utc)
        cutoff = self._compute_cutoff(
            ref_now, older_than_hours=older_than_hours, before=before
        )
        eff_category = category.strip().casefold() if category and scope in _CATEGORY_SCOPES else None

        grouped, skipped_active_chats = self._collect_all_scopes(
            category=eff_category,
            now_dt=ref_now,
            protect_recent_chat_seconds=protect_recent_chat_seconds,
        )

        totals = {
            name: {
                "count": len(items),
                "bytes": sum(int(item.get("size_bytes") or 0) for item in items),
            }
            for name, items in grouped.items()
        }

        if scope == "all":
            target_scopes = [
                "records",
                "rejected_imports",
                "pending_imports",
                "orphans",
                "chats",
                "logs",
                "cache",
            ]
        elif scope == "imports":
            target_scopes = ["rejected_imports"]
            if not eff_category:
                target_scopes.append("orphans")
        else:
            target_scopes = [scope]

        candidates: list[dict] = []
        for sc in target_scopes:
            candidates.extend(
                self._filter_scope_items(
                    grouped.get(sc, []),
                    cutoff=cutoff,
                    keep_latest=keep_latest,
                )
            )

        candidates.sort(key=lambda item: (item["_dt"], item["scope"], item["label"]))
        if limit is not None and limit > 0:
            candidates = candidates[:limit]

        cleaned_candidates = [
            {k: v for k, v in item.items() if k != "_dt"} for item in candidates
        ]
        reclaimable_bytes = sum(int(item.get("size_bytes") or 0) for item in cleaned_candidates)
        return {
            "scope": scope,
            "filters": {
                "category": eff_category,
                "limit": limit,
                "older_than_hours": older_than_hours,
                "before": before,
                "keep_latest": keep_latest,
                "cutoff": cutoff.isoformat() if cutoff else None,
            },
            "generated_at": ref_now.isoformat(),
            "totals": totals,
            "matched_count": len(cleaned_candidates),
            "reclaimable_bytes": reclaimable_bytes,
            "skipped_active_chats": skipped_active_chats,
            "candidates": cleaned_candidates,
        }

    def _delete_log_candidates(self, log_candidates: list[dict]) -> tuple[int, int]:
        by_path: dict[str, Counter[str]] = {}
        for item in log_candidates:
            path_str = item.get("log_path")
            h = item.get("line_hash")
            if not path_str or not h:
                continue
            by_path.setdefault(path_str, Counter())[h] += 1

        allowed_paths = {p.resolve() for p in self.log_files.values()}
        deleted_count = 0
        reclaimed_bytes = 0
        for path_str, hash_counts in by_path.items():
            log_path = Path(path_str)
            try:
                resolved = log_path.resolve()
            except OSError:
                continue
            if resolved not in allowed_paths or not resolved.is_file():
                continue
            try:
                raw_lines = resolved.read_text(encoding="utf-8").splitlines()
            except OSError:
                continue
            kept_lines: list[str] = []
            remaining = Counter(hash_counts)
            changed = False
            for line in raw_lines:
                h = _line_hash(line)
                if remaining.get(h, 0) > 0:
                    remaining[h] -= 1
                    deleted_count += 1
                    reclaimed_bytes += len((line + "\n").encode("utf-8"))
                    changed = True
                else:
                    kept_lines.append(line)
            if changed:
                tmp_path = resolved.with_suffix(resolved.suffix + ".tmp")
                content = ("\n".join(kept_lines) + "\n") if kept_lines else ""
                tmp_path.write_text(content, encoding="utf-8")
                os.replace(tmp_path, resolved)
        return deleted_count, reclaimed_bytes

    def _delete_cache_candidates(self, cache_candidates: list[dict]) -> tuple[int, int]:
        root = self.tts_cache_dir.resolve()
        if not root.is_dir():
            return 0, 0
        deleted_count = 0
        reclaimed_bytes = 0
        seen: set[Path] = set()
        for item in cache_candidates:
            raw_path = item.get("path")
            if not raw_path:
                continue
            try:
                resolved = Path(raw_path).resolve()
            except OSError:
                continue
            if (
                resolved in seen
                or resolved.parent != root
                or resolved.suffix not in _CACHE_EXTENSIONS
                or not resolved.is_file()
            ):
                continue
            seen.add(resolved)
            try:
                size = resolved.stat().st_size
                resolved.unlink()
            except OSError:
                continue
            deleted_count += 1
            reclaimed_bytes += size
        return deleted_count, reclaimed_bytes

    def _execute_candidates(
        self,
        candidates: list[dict],
        actor: str = "housekeeper",
        reason: str = "",
        compact: bool = True,
    ) -> dict:
        deleted_by_scope: Counter[str] = Counter()
        deleted_items: list[dict] = []
        reclaimed_bytes = 0
        knowledge_changed = False

        record_items = [c for c in candidates if c.get("scope") == "records"]
        import_items = [
            c for c in candidates if c.get("scope") in {"pending_imports", "rejected_imports"}
        ]
        orphan_items = [c for c in candidates if c.get("scope") == "orphans"]
        chat_items = [c for c in candidates if c.get("scope") == "chats"]
        log_items = [c for c in candidates if c.get("scope") == "logs"]
        cache_items = [c for c in candidates if c.get("scope") == "cache"]

        for item in record_items:
            record_key = item.get("record_key")
            if not record_key:
                continue
            res = self.upload_store.delete_approved_record(
                record_key, actor=actor, reason=reason
            )
            if res is not None:
                deleted_by_scope["records"] += 1
                reclaimed_bytes += int(res.get("reclaimed_bytes") or 0)
                knowledge_changed = True
                deleted_items.append(
                    {"scope": "records", "label": res.get("filename") or record_key}
                )

        for item in import_items:
            import_id = item.get("import_id")
            if not import_id:
                continue
            try:
                res = self.upload_store.delete_import_record(
                    import_id, actor=actor, reason=reason
                )
            except ValueError:
                continue
            if res is not None:
                scope_name = item["scope"]
                deleted_by_scope[scope_name] += 1
                reclaimed_bytes += int(res.get("reclaimed_bytes") or 0)
                deleted_items.append(
                    {"scope": scope_name, "label": res.get("filename") or import_id}
                )

        if orphan_items:
            orphan_res = self.upload_store.delete_orphan_upload_files(
                paths=[item["path"] for item in orphan_items if item.get("path")],
                actor=actor,
                reason=reason,
            )
            if orphan_res["removed_files"] > 0:
                deleted_by_scope["orphans"] += orphan_res["removed_files"]
                reclaimed_bytes += int(orphan_res.get("reclaimed_bytes") or 0)
                for rel in orphan_res.get("paths", []):
                    deleted_items.append({"scope": "orphans", "label": rel})

        if chat_items:
            chat_ids = [item["chat_id"] for item in chat_items if item.get("chat_id")]
            removed_chats = chat_history.delete_chats(
                chat_ids, database_path=self.chat_db_path
            )
            if removed_chats > 0:
                deleted_by_scope["chats"] += removed_chats
                reclaimed_bytes += sum(
                    int(item.get("size_bytes") or 0) for item in chat_items
                )
                for item in chat_items:
                    deleted_items.append({"scope": "chats", "label": item.get("label", "")})

        if log_items:
            rm_logs, log_bytes = self._delete_log_candidates(log_items)
            if rm_logs > 0:
                deleted_by_scope["logs"] += rm_logs
                reclaimed_bytes += log_bytes
                deleted_items.append(
                    {"scope": "logs", "label": f"{rm_logs} log entr{'y' if rm_logs == 1 else 'ies'}"}
                )

        if cache_items:
            rm_cache, cache_bytes = self._delete_cache_candidates(cache_items)
            if rm_cache > 0:
                deleted_by_scope["cache"] += rm_cache
                reclaimed_bytes += cache_bytes
                deleted_items.append(
                    {"scope": "cache", "label": f"{rm_cache} cache file(s)"}
                )

        db_reclaimed_bytes = 0
        if compact:
            # VACUUM databases only — never delete unapproved orphan upload files here.
            up_before, up_after = self.upload_store.vacuum_database()
            chat_before, chat_after = chat_history.compact(self.chat_db_path)
            db_reclaimed_bytes = max(0, up_before - up_after) + max(
                0, chat_before - chat_after
            )

        knowledge_refreshed = False
        warning: str | None = None
        if knowledge_changed and self.on_knowledge_changed is not None:
            try:
                self.on_knowledge_changed()
                knowledge_refreshed = True
            except Exception as exc:
                issue_logger.error(
                    "Knowledge refresh failed after housekeeper cleanup: %s",
                    type(exc).__name__,
                )
                warning = (
                    "Records were removed, but the knowledge index could not be "
                    "refreshed immediately. It will refresh on the next query."
                )

        return {
            "executed": True,
            "deleted_count": sum(deleted_by_scope.values()),
            "deleted_by_scope": dict(deleted_by_scope),
            "reclaimed_bytes": reclaimed_bytes,
            "db_reclaimed_bytes": db_reclaimed_bytes,
            "knowledge_refreshed": knowledge_refreshed,
            "warning": warning,
            "deleted_items": deleted_items[:_MAX_DISPLAY_ITEMS],
        }

    def clean(
        self,
        scope: str = "all",
        category: str | None = None,
        limit: int | None = None,
        older_than_hours: float | None = None,
        before: str | None = None,
        keep_latest: int | None = None,
        dry_run: bool = True,
        actor: str = "housekeeper",
        reason: str = "",
        compact: bool = True,
        protect_recent_chat_seconds: int = 60,
        now: datetime | None = None,
    ) -> dict:
        report = self.audit(
            scope=scope,
            category=category,
            limit=limit,
            older_than_hours=older_than_hours,
            before=before,
            keep_latest=keep_latest,
            protect_recent_chat_seconds=protect_recent_chat_seconds,
            now=now,
        )
        if dry_run:
            return {
                **report,
                "dry_run": True,
                "executed": False,
                "deleted_count": 0,
                "deleted_by_scope": {},
                "reclaimed_bytes": 0,
                "db_reclaimed_bytes": 0,
                "knowledge_refreshed": False,
                "warning": None,
                "deleted_items": [],
            }
        result = self._execute_candidates(
            report["candidates"],
            actor=actor,
            reason=reason,
            compact=compact,
        )
        return {
            **report,
            "dry_run": False,
            **result,
        }

    def _prune_expired_plans_locked(self, now_dt: datetime) -> None:
        expired = [
            token
            for token, plan in self._pending_plans.items()
            if plan["expires_at"] <= now_dt
        ]
        for token in expired:
            self._pending_plans.pop(token, None)

    def _store_plan(
        self,
        candidates: list[dict],
        scope: str,
        language: str,
        reason: str,
        compact: bool = True,
        now_dt: datetime | None = None,
    ) -> str:
        ref_now = now_dt or datetime.now(timezone.utc)
        token = uuid.uuid4().hex[:8]
        with self._lock:
            self._prune_expired_plans_locked(ref_now)
            self._pending_plans[token] = {
                "candidates": candidates,
                "scope": scope,
                "language": language,
                "reason": reason,
                "compact": compact,
                "expires_at": ref_now + timedelta(seconds=self.confirmation_ttl_seconds),
            }
        return token

    def _format_audit_markdown(
        self,
        report: dict,
        vi: bool,
        heading: str | None = None,
    ) -> str:
        scope_labels = _SCOPE_LABELS_VI if vi else _SCOPE_LABELS_EN
        scope_name = scope_labels.get(report["scope"], report["scope"])
        lines: list[str] = []
        if heading:
            lines.append(f"**{heading}**")
        else:
            lines.append(
                f"**Kiểm tra dọn dẹp (Housekeeper) — {scope_name}**"
                if vi
                else f"**Housekeeper Audit — {scope_name}**"
            )

        totals = report["totals"]
        if vi:
            lines.append("| Phạm vi | Số lượng | Dung lượng |")
            lines.append("| --- | --- | --- |")
        else:
            lines.append("| Scope | Items | Size |")
            lines.append("| --- | --- | --- |")
        for key in ("records", "pending_imports", "rejected_imports", "orphans", "chats", "logs", "cache"):
            stat = totals.get(key) or {"count": 0, "bytes": 0}
            lines.append(
                f"| {scope_labels[key]} | {stat['count']} | {_format_bytes(stat['bytes'])} |"
            )

        candidates = report["candidates"]
        if candidates:
            shown = candidates[:_MAX_DISPLAY_ITEMS]
            lines.append("")
            lines.append(
                f"**Mục cũ nhất phù hợp ({report['matched_count']} mục, ~{_format_bytes(report['reclaimable_bytes'])})**"
                if vi
                else f"**Oldest matching items ({report['matched_count']} total, ~{_format_bytes(report['reclaimable_bytes'])})**"
            )
            if vi:
                lines.append("| Thời gian | Loại | Mục | Danh mục | Dung lượng |")
                lines.append("| --- | --- | --- | --- | --- |")
            else:
                lines.append("| Timestamp | Scope | Item | Category | Size |")
                lines.append("| --- | --- | --- | --- | --- |")
            for item in shown:
                cat = item.get("category") or "-"
                lines.append(
                    f"| {_short_ts(item.get('timestamp'))} | {item['scope']} | "
                    f"{_truncate(str(item.get('label', '')), 48)} | {cat} | "
                    f"{_format_bytes(int(item.get('size_bytes') or 0))} |"
                )
            remaining = len(candidates) - len(shown)
            if remaining > 0:
                lines.append(
                    f"*... và {remaining} mục khác.*"
                    if vi
                    else f"*... and {remaining} more item(s).*"
                )
        else:
            lines.append("")
            lines.append(
                "Không tìm thấy mục nào phù hợp với điều kiện lọc."
                if vi
                else "No items matched the requested filters."
            )

        skipped = int(report.get("skipped_active_chats") or 0)
        if skipped > 0:
            lines.append("")
            lines.append(
                f"*Lưu ý: Đã bảo vệ {skipped} cuộc trò chuyện đang hoạt động gần đây.*"
                if vi
                else f"*Note: Protected {skipped} recently active chat(s) from cleanup.*"
            )

        lines.append("")
        lines.append("Source: [housekeeper]")
        return "\n".join(lines)

    @staticmethod
    def _wrap_response(
        answer: str,
        options: list[dict] | None = None,
        ok: bool = True,
    ) -> dict:
        return {
            "answer": answer,
            "sources": ["housekeeper"],
            "source_links": {},
            "clarification_options": (options or [])[:6],
            "ok": ok,
            "confidence": 1.0 if ok else 0.0,
            "fast_path": True,
        }

    def handle_query(
        self,
        question: str,
        category: str | None = None,
    ) -> dict | None:
        parsed = parse_housekeeper_request(question)
        if parsed is None:
            return None

        vi = parsed["language"] == "vi"
        action = parsed["action"]

        if action == "confirm":
            token = parsed["token"]
            now_dt = datetime.now(timezone.utc)
            with self._lock:
                self._prune_expired_plans_locked(now_dt)
                plan = self._pending_plans.pop(token, None)
            if plan is None:
                msg = (
                    f"Không tìm thấy hoặc đã hết hạn yêu cầu dọn dẹp `{token}`. Vui lòng chạy lại lệnh dọn dẹp để xem trước.\n\nSource: [housekeeper]"
                    if vi
                    else f"Cleanup plan `{token}` was not found or has expired. Please run the clean command again to generate a fresh preview.\n\nSource: [housekeeper]"
                )
                return self._wrap_response(msg, ok=False)
            result = self._execute_candidates(
                plan["candidates"],
                actor="housekeeper-chat",
                reason=plan["reason"],
                compact=plan.get("compact", True),
            )
            scope_labels = _SCOPE_LABELS_VI if vi else _SCOPE_LABELS_EN
            breakdown = ", ".join(
                f"{count} {scope_labels.get(sc, sc)}"
                for sc, count in result["deleted_by_scope"].items()
            )
            lines = [
                f"**Hoàn tất dọn dẹp (`{token}`)**" if vi else f"**Housekeeper Cleanup Complete (`{token}`)**",
                (
                    f"Đã xóa **{result['deleted_count']}** mục ({breakdown or '0'}), giải phóng **{_format_bytes(result['reclaimed_bytes'])}**."
                    if vi
                    else f"Removed **{result['deleted_count']}** item(s) ({breakdown or 'none'}), reclaiming **{_format_bytes(result['reclaimed_bytes'])}**."
                ),
            ]
            if result["db_reclaimed_bytes"] > 0:
                lines.append(
                    f"Thu gọn cơ sở dữ liệu SQLite: giải phóng **{_format_bytes(result['db_reclaimed_bytes'])}**."
                    if vi
                    else f"Compacted SQLite databases: reclaimed **{_format_bytes(result['db_reclaimed_bytes'])}**."
                )
            if result["knowledge_refreshed"]:
                lines.append(
                    "Chỉ mục tri thức (ChromaDB/BM25) đã được làm mới."
                    if vi
                    else "The knowledge index (ChromaDB/BM25) has been refreshed."
                )
            if result["warning"]:
                lines.append(f"⚠️ {result['warning']}")
            lines.extend(["", "Source: [housekeeper]"])
            return self._wrap_response("\n".join(lines), ok=True)

        if action == "cancel":
            token = parsed["token"]
            now_dt = datetime.now(timezone.utc)
            with self._lock:
                self._prune_expired_plans_locked(now_dt)
                plan = self._pending_plans.pop(token, None)
            if plan is None:
                msg = (
                    f"Không tìm thấy yêu cầu dọn dẹp `{token}` đang chờ.\n\nSource: [housekeeper]"
                    if vi
                    else f"No pending cleanup plan found for `{token}`.\n\nSource: [housekeeper]"
                )
            else:
                msg = (
                    f"Đã hủy yêu cầu dọn dẹp `{token}`. Không có dữ liệu nào bị xóa.\n\nSource: [housekeeper]"
                    if vi
                    else f"Cancelled cleanup plan `{token}`. No data was deleted.\n\nSource: [housekeeper]"
                )
            return self._wrap_response(msg, ok=True)

        scope = parsed["scope"]
        eff_category = parsed.get("category")
        if eff_category is None and category and scope in _CATEGORY_SCOPES:
            eff_category = category.strip().casefold()

        if action == "compact":
            orphans = self.upload_store.list_orphan_upload_files()
            if orphans:
                orphan_candidates = [
                    {
                        "scope": "orphans",
                        "path": item["path"],
                        "label": item["relative_path"],
                        "category": "",
                        "timestamp": item["modified_at"],
                        "size_bytes": item["size_bytes"],
                    }
                    for item in orphans
                ]
                token = self._store_plan(
                    orphan_candidates,
                    scope="orphans",
                    language=parsed["language"],
                    reason=question,
                    compact=True,
                )
                total_bytes = sum(int(item["size_bytes"]) for item in orphans)
                lines = [
                    f"**Xem trước thu gọn & dọn tệp mồ côi (`{token}`)**"
                    if vi
                    else f"**Compact & Orphan Cleanup Preview (`{token}`)**",
                    (
                        f"Tìm thấy **{len(orphans)}** tệp tải lên mồ côi (~{_format_bytes(total_bytes)}). Xác nhận để xóa các tệp này và nén SQLite?"
                        if vi
                        else f"Found **{len(orphans)}** orphan upload file(s) (~{_format_bytes(total_bytes)}). Confirm to remove them and VACUUM SQLite databases?"
                    ),
                    "",
                    "Source: [housekeeper]",
                ]
                options = [
                    {
                        "label": (
                            f"Xác nhận xóa {len(orphans)} tệp mồ côi & nén"
                            if vi
                            else f"Confirm remove {len(orphans)} orphan(s) & compact"
                        ),
                        "question": f"Xác nhận dọn dẹp {token}" if vi else f"Confirm housekeeper {token}",
                    },
                    {
                        "label": "Hủy bỏ" if vi else "Cancel",
                        "question": f"Hủy dọn dẹp {token}" if vi else f"Cancel housekeeper {token}",
                    },
                ]
                return self._wrap_response("\n".join(lines), options=options, ok=True)

            up_before, up_after = self.upload_store.vacuum_database()
            chat_before, chat_after = chat_history.compact(self.chat_db_path)
            msg = (
                f"**Đã thu gọn cơ sở dữ liệu**\n\n"
                f"- `manual_uploads.sqlite3`: {_format_bytes(up_before)} → {_format_bytes(up_after)}\n"
                f"- `chat_history.sqlite3`: {_format_bytes(chat_before)} → {_format_bytes(chat_after)}\n"
                f"- Tệp mồ côi: 0\n\nSource: [housekeeper]"
                if vi
                else f"**Storage Compacted**\n\n"
                f"- `manual_uploads.sqlite3`: {_format_bytes(up_before)} → {_format_bytes(up_after)}\n"
                f"- `chat_history.sqlite3`: {_format_bytes(chat_before)} → {_format_bytes(chat_after)}\n"
                f"- Orphan files: 0\n\nSource: [housekeeper]"
            )
            return self._wrap_response(msg, ok=True)

        report = self.audit(
            scope=scope,
            category=eff_category,
            limit=parsed["limit"],
            older_than_hours=parsed["older_than_hours"],
            before=parsed["before"],
            keep_latest=parsed["keep_latest"],
        )

        if action == "audit":
            options: list[dict] = []
            if report["totals"]["records"]["count"] > 0:
                options.append(
                    {
                        "label": "Xem trước xóa 1 bản ghi cũ nhất" if vi else "Preview clean oldest 1 record",
                        "question": "Xóa 1 bản ghi cũ nhất" if vi else "Clean oldest 1 record",
                    }
                )
            if report["totals"]["orphans"]["count"] > 0:
                options.append(
                    {
                        "label": "Xem trước dọn tệp mồ côi" if vi else "Preview clean orphan uploads",
                        "question": "Dọn tệp mồ côi" if vi else "Clean orphan uploads",
                    }
                )
            if report["totals"]["rejected_imports"]["count"] > 0:
                options.append(
                    {
                        "label": "Xem trước dọn bản nhập bị từ chối" if vi else "Preview clean rejected imports",
                        "question": "Dọn bản nhập bị từ chối" if vi else "Clean rejected imports",
                    }
                )
            return self._wrap_response(
                self._format_audit_markdown(report, vi=vi),
                options=options,
                ok=True,
            )

        # action == "clean"
        is_unbounded = (
            scope in {"records", "chats", "logs", "all"}
            and parsed["limit"] is None
            and parsed["older_than_hours"] is None
            and parsed["before"] is None
            and parsed["keep_latest"] is None
            and not parsed["singular"]
        )
        if is_unbounded:
            heading = (
                "Cần giới hạn trước khi dọn dẹp (Housekeeper)"
                if vi
                else "Housekeeper Safety Check — Specify a Limit or Age"
            )
            body = self._format_audit_markdown(report, vi=vi, heading=heading)
            hint = (
                "\n\nĐể tránh xóa nhầm toàn bộ dữ liệu, vui lòng chọn giới hạn hoặc điều kiện tuổi bên dưới:"
                if vi
                else "\n\nTo avoid accidentally wiping everything, choose a specific count or age filter below:"
            )
            body = body.replace("\n\nSource: [housekeeper]", f"{hint}\n\nSource: [housekeeper]")
            options = [
                {
                    "label": "Xóa 1 bản ghi cũ nhất" if vi else "Clean oldest 1 record",
                    "question": "Xóa 1 bản ghi cũ nhất" if vi else "Clean oldest 1 record",
                },
                {
                    "label": "Xóa 3 bản ghi cũ nhất" if vi else "Clean oldest 3 records",
                    "question": "Xóa 3 bản ghi cũ nhất" if vi else "Clean oldest 3 records",
                },
                {
                    "label": "Xóa bản ghi cũ hơn 30 ngày" if vi else "Clean records older than 30 days",
                    "question": "Xóa bản ghi cũ hơn 30 ngày" if vi else "Clean records older than 30 days",
                },
                {
                    "label": "Dọn tệp tải lên mồ côi" if vi else "Clean orphan uploads",
                    "question": "Dọn tệp mồ côi" if vi else "Clean orphan uploads",
                },
            ]
            return self._wrap_response(body, options=options, ok=True)

        if report["matched_count"] == 0:
            msg = self._format_audit_markdown(
                report,
                vi=vi,
                heading="Không có mục cũ nào cần dọn dẹp" if vi else "Housekeeper — Nothing to Clean",
            )
            return self._wrap_response(msg, ok=True)

        token = self._store_plan(
            report["candidates"],
            scope=scope,
            language=parsed["language"],
            reason=question,
            compact=True,
        )
        heading = (
            f"Xem trước dọn dẹp (`{token}`) — Chưa xóa dữ liệu"
            if vi
            else f"Housekeeper Dry-Run Preview (`{token}`) — Nothing Deleted Yet"
        )
        body = self._format_audit_markdown(report, vi=vi, heading=heading)
        confirm_note = (
            f"\n\nNhấn nút xác nhận bên dưới để xóa **{report['matched_count']}** mục đã liệt kê (hết hạn sau {self.confirmation_ttl_seconds // 60} phút)."
            if vi
            else f"\n\nConfirm below to permanently remove the **{report['matched_count']}** listed item(s) (plan expires in {self.confirmation_ttl_seconds // 60} min)."
        )
        body = body.replace("\n\nSource: [housekeeper]", f"{confirm_note}\n\nSource: [housekeeper]")
        options = [
            {
                "label": (
                    f"Xác nhận xóa {report['matched_count']} mục (~{_format_bytes(report['reclaimable_bytes'])})"
                    if vi
                    else f"Confirm delete {report['matched_count']} item(s) (~{_format_bytes(report['reclaimable_bytes'])})"
                ),
                "question": f"Xác nhận dọn dẹp {token}" if vi else f"Confirm housekeeper {token}",
            },
            {
                "label": "Hủy bỏ" if vi else "Cancel",
                "question": f"Hủy dọn dẹp {token}" if vi else f"Cancel housekeeper {token}",
            },
        ]
        return self._wrap_response(body, options=options, ok=True)
