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

from src.agent.ingestion.store import ManualUploadStore, _fold_vietnamese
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
_CURRENT_CHAT_DELETE_EN_RE = re.compile(
    r"^(?:(?:please|can\s+you|could\s+you)\s+)*"
    r"(?:delete|remove|clean(?:\s+up)?|clear|purge)\s+"
    r"(?:this|the\s+current|current|my\s+current)\s+"
    r"(?:conversation|chat|thread|dialog|chat\s+history)$",
    re.IGNORECASE,
)
_CURRENT_CHAT_DELETE_VI_RE = re.compile(
    r"^(?:(?:hãy|vui\s+lòng|làm\s+ơn|giúp\s+tôi)\s+)*"
    r"(?:xóa|xoá|dọn(?:\s+dẹp)?|làm\s+sạch)\s+"
    r"(?:cuộc\s+trò\s+chuyện|cuộc\s+trò\s+truyện|trò\s+chuyện|trò\s+truyện|"
    r"cuộc\s+hội\s+thoại|hội\s+thoại|đoạn\s+chat|"
    r"lịch\s+sử\s+trò\s+chuyện|lịch\s+sử\s+trò\s+truyện|lịch\s+sử\s+chat)\s+"
    r"(?:này|hiện\s+tại)$",
    re.IGNORECASE,
)
_CHAT_BY_ID_EN_RE = re.compile(
    r"^(?:(?:please|can\s+you|could\s+you)\s+)*"
    r"(?:delete|remove|clean(?:\s+up)?|clear|purge)\s+"
    r"(?:the\s+)?(?:conversation|chat)\s+id:([a-z0-9-]{6,64})$",
    re.IGNORECASE,
)
_CHAT_BY_ID_VI_RE = re.compile(
    r"^(?:(?:hãy|vui\s+lòng|làm\s+ơn|giúp\s+tôi)\s+)*"
    r"(?:xóa|xoá|dọn(?:\s+dẹp)?|làm\s+sạch)\s+"
    r"(?:cuộc\s+trò\s+(?:chuyện|truyện)|trò\s+(?:chuyện|truyện)|"
    r"cuộc\s+hội\s+thoại|hội\s+thoại|đoạn\s+chat)\s+id:([a-z0-9-]{6,64})$",
    re.IGNORECASE,
)
_CHAT_BY_TITLE_EN_RE = re.compile(
    r"^(?:(?:please|can\s+you|could\s+you)\s+)*"
    r"(?:delete|remove|clean(?:\s+up)?|clear|purge)\s+"
    r"(?:(?P<all>all)\s+)?(?:the\s+)?(?P<noun>conversations?|chats?|chat\s+history)"
    r"(?:\s+(?:about|titled|named|called|with\s+title|matching|containing|with)\b|\s*[:—–-]\s*|\s+)"
    r"(?P<title>.+)$",
    re.IGNORECASE,
)
_CHAT_BY_TITLE_VI_RE = re.compile(
    r"^(?:(?:hãy|vui\s+lòng|làm\s+ơn|giúp\s+tôi)\s+)*"
    r"(?:xóa|xoá|dọn(?:\s+dẹp)?|làm\s+sạch)\s+"
    r"(?:(?P<all>tất\s+cả|toàn\s+bộ)\s+)?(?:các\s+|những\s+)?"
    r"(?P<noun>cuộc\s+trò\s+(?:chuyện|truyện)|trò\s+(?:chuyện|truyện)|"
    r"cuộc\s+hội\s+thoại|hội\s+thoại|đoạn\s+chat|"
    r"lịch\s+sử\s+trò\s+(?:chuyện|truyện)|lịch\s+sử\s+chat)"
    r"(?:\s+(?:về|có\s+tiêu\s+đề|tiêu\s+đề|có\s+tên|tên|chứa|có\s+chứa)\b|\s*[:—–-]\s*|\s+)"
    r"(?P<title>.+)$",
    re.IGNORECASE,
)
_TITLE_RESERVED_RE = re.compile(
    r"^(?:this|the\s+current|current|my\s+current|all|này|hiện\s+tại|tất\s+cả|toàn\s+bộ)$"
    r"|\b(?:oldest|earliest|older\s+than|keep\s+(?:the\s+)?(?:latest|newest|last))\b"
    r"|(?:cũ\s+nhất|cũ\s+hơn|giữ\s+lại|trước\s+\d{4}-\d{2}-\d{2}|\bbefore\s+\d{4}-\d{2}-\d{2}\b)"
    r"|^\d+\s*(?:oldest|earliest|cũ\s+nhất)",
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
    r"lịch\s+sử\s+trò\s+(?:chuyện|truyện)|lịch\s+sử\s+chat|cuộc\s+trò\s+(?:chuyện|truyện)|"
    r"cuộc\s+hội\s+thoại|hội\s+thoại|đoạn\s+chat|nhật\s+ký|bộ\s+lưu\s+trữ|cơ\s+sở\s+dữ\s+liệu)",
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
        r"(?:oldest|earliest|records?|documents?|files?|imports?|uploads?|orphans?|chats?|conversations?|chat\s+history|logs?|entries|items?|cache)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:xóa|xoá|dọn\s+dẹp|dọn|làm\s+sạch|kiểm\s+tra|rà\s+soát|thống\s+kê)?\s*(\d+)\s+"
        r"(?:bản\s+ghi|tài\s+liệu|tệp|file|bản\s+nhập|"
        r"lịch\s+sử\s+trò\s+(?:chuyện|truyện)|lịch\s+sử\s+chat|"
        r"cuộc\s+trò\s+(?:chuyện|truyện)|trò\s+(?:chuyện|truyện)|"
        r"cuộc\s+hội\s+thoại|hội\s+thoại|đoạn\s+chat|"
        r"mục|nhật\s+ký|tệp\s+mồ\s+côi)\s+cũ\s+nhất",
        re.IGNORECASE,
    ),
    re.compile(
        r"cũ\s+nhất\s+(\d+)\b",
        re.IGNORECASE,
    ),
)

_PLURAL_NOUN_RE = re.compile(
    r"\b(?:records|documents|files|imports|uploads|orphans|chats|conversations|logs|entries|items)\b"
    r"|(?:các|những)\s+(?:bản\s+ghi|tài\s+liệu|tệp|file|bản\s+nhập|"
    r"cuộc\s+trò\s+(?:chuyện|truyện)|trò\s+(?:chuyện|truyện)|"
    r"cuộc\s+hội\s+thoại|hội\s+thoại|đoạn\s+chat|mục|nhật\s+ký)",
    re.IGNORECASE,
)
_SINGULAR_NOUN_RE = re.compile(
    r"\b(?:record|document|file|import|upload|orphan|chat|conversation|log\s+entry|entry|item)\b"
    r"|(?:bản\s+ghi|tài\s+liệu|tệp|file|bản\s+nhập|"
    r"lịch\s+sử\s+trò\s+(?:chuyện|truyện)|lịch\s+sử\s+chat|"
    r"cuộc\s+trò\s+(?:chuyện|truyện)|trò\s+(?:chuyện|truyện)|"
    r"cuộc\s+hội\s+thoại|hội\s+thoại|đoạn\s+chat|mục)\s+cũ\s+nhất",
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
        "truyện",
        "cuộc",
        "hội",
        "thoại",
        "đoạn",
        "này",
        "hiện",
        "tại",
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
        r"\b(?:chat\s+history|chats?|conversations?)\b|"
        r"lịch\s+sử\s+trò\s+(?:chuyện|truyện)|lịch\s+sử\s+chat|"
        r"cuộc\s+trò\s+(?:chuyện|truyện)|trò\s+(?:chuyện|truyện)|"
        r"cuộc\s+hội\s+thoại|hội\s+thoại|đoạn\s+chat",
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

    if _CURRENT_CHAT_DELETE_EN_RE.match(stripped_punct):
        return {
            "action": "clean",
            "scope": "current_chat",
            "limit": 1,
            "older_than_hours": None,
            "before": None,
            "keep_latest": None,
            "category": None,
            "singular": True,
            "language": "en",
        }
    if _CURRENT_CHAT_DELETE_VI_RE.match(stripped_punct):
        return {
            "action": "clean",
            "scope": "current_chat",
            "limit": 1,
            "older_than_hours": None,
            "before": None,
            "keep_latest": None,
            "category": None,
            "singular": True,
            "language": "vi",
        }

    if _QUESTION_GUARD_RE.match(stripped_punct):
        return None
    if _VI_FINANCIAL_AUDIT_GUARD_RE.match(stripped_punct):
        return None

    for id_pat, lang in ((_CHAT_BY_ID_EN_RE, "en"), (_CHAT_BY_ID_VI_RE, "vi")):
        id_match = id_pat.match(stripped_punct)
        if id_match:
            return {
                "action": "clean",
                "scope": "chat_by_id",
                "chat_id": id_match.group(1),
                "limit": 1,
                "older_than_hours": None,
                "before": None,
                "keep_latest": None,
                "category": None,
                "singular": True,
                "language": lang,
            }

    for title_pat, lang in ((_CHAT_BY_TITLE_EN_RE, "en"), (_CHAT_BY_TITLE_VI_RE, "vi")):
        title_match = title_pat.match(stripped_punct)
        if not title_match:
            continue
        raw_title = (title_match.group("title") or "").strip().rstrip(".!?").strip()
        if (
            len(raw_title) >= 2
            and (
                (raw_title[0] == raw_title[-1] and raw_title[0] in {'"', "'"})
                or (raw_title[0] == "“" and raw_title[-1] == "”")
            )
        ):
            raw_title = raw_title[1:-1].strip()
        if (
            len(raw_title) >= 2
            and not _AGE_SIGNAL_RE.search(raw_title)
            and not _TITLE_RESERVED_RE.search(raw_title)
        ):
            match_all = bool(title_match.group("all"))
            return {
                "action": "clean",
                "scope": "chat_by_title",
                "title_query": raw_title,
                "match_all": match_all,
                "limit": None,
                "older_than_hours": None,
                "before": None,
                "keep_latest": None,
                "category": None,
                "singular": not match_all,
                "language": lang,
            }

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


def _normalize_title_text(value: str) -> str:
    folded = unicodedata.normalize("NFC", value or "").casefold()
    cleaned = re.sub(r"[^\w]+", " ", folded).replace("_", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


def _normalize_title_folded(value: str) -> str:
    return _normalize_title_text(_fold_vietnamese(value))


def _build_chat_candidate(chat: dict) -> dict:
    msg_count = max(0, int(chat.get("message_count") or 0))
    chat_title = (chat.get("title") or chat["id"]).strip()
    return {
        "scope": "chats",
        "chat_id": chat["id"],
        "title": chat_title,
        "label": _truncate(chat_title, 60),
        "category": "",
        "timestamp": chat.get("updated_at") or chat.get("created_at") or "",
        "size_bytes": msg_count * 256,
        "message_count": msg_count,
    }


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

    def find_chats_by_title(self, query: str) -> list[dict]:
        cleaned = re.sub(r"\s+", " ", unicodedata.normalize("NFC", query or "").strip())
        if len(cleaned) < 2:
            return []
        q_lower = cleaned.casefold()
        q_norm = _normalize_title_text(cleaned)
        q_folded = _normalize_title_folded(cleaned)
        q_compact = q_folded.replace(" ", "")
        q_tokens = q_norm.split()
        q_folded_tokens = q_folded.split()
        if not q_norm and not q_compact:
            return []

        chats = chat_history.list_chats_oldest(database_path=self.chat_db_path)
        scored: list[tuple[tuple[float, float], dict]] = []
        for chat in chats:
            title = str(chat.get("title") or "").strip()
            if not title:
                continue
            t_lower = unicodedata.normalize("NFC", title).casefold()
            t_norm = _normalize_title_text(title)
            t_folded = _normalize_title_folded(title)
            t_compact = t_folded.replace(" ", "")
            t_tokens = set(t_norm.split())
            t_folded_tokens = set(t_folded.split())

            tier: float | None = None
            if t_lower == q_lower:
                tier = 0.0
            elif (q_norm and t_norm == q_norm) or (q_folded and t_folded == q_folded):
                tier = 1.0
            elif q_lower in t_lower or (q_norm and q_norm in t_norm):
                tier = 2.0
            elif (q_folded and q_folded in t_folded) or (q_compact and q_compact in t_compact):
                tier = 2.5
            elif (q_tokens and all(tok in t_tokens for tok in q_tokens)) or (
                q_folded_tokens and all(tok in t_folded_tokens for tok in q_folded_tokens)
            ):
                tier = 3.0

            if tier is not None:
                dt = _parse_iso_dt(chat.get("updated_at") or chat.get("created_at"))
                sort_ts = -(dt.timestamp() if dt is not None else 0.0)
                scored.append(((tier, sort_ts), chat))

        if not scored:
            return []
        scored.sort(key=lambda entry: entry[0])
        if scored[0][0][0] <= 1.0:
            exact_tier = scored[0][0][0]
            return [chat for (tier, _), chat in scored if tier <= 1.0 and tier == exact_tier]
        return [chat for _, chat in scored]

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
        exclude_chat_ids: set[str] | None = None,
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
        excluded_ids = exclude_chat_ids or set()
        chats = []
        skipped_active_chats = 0
        for chat in chat_history.list_chats_oldest(database_path=self.chat_db_path):
            if chat["id"] in excluded_ids:
                skipped_active_chats += 1
                continue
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
        exclude_chat_ids: set[str] | None = None,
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
            exclude_chat_ids=exclude_chat_ids,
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
        deleted_chat_ids: list[str] = []
        deleted_chats: list[dict] = []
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
                deleted_chat_ids.extend(dict.fromkeys(chat_ids))
                seen_chat_ids: set[str] = set()
                reclaimed_bytes += sum(
                    int(item.get("size_bytes") or 0) for item in chat_items
                )
                for item in chat_items:
                    cid = item.get("chat_id")
                    if cid and cid not in seen_chat_ids:
                        seen_chat_ids.add(cid)
                        deleted_chats.append(
                            {
                                "id": cid,
                                "title": str(item.get("title") or item.get("label") or "").strip(),
                            }
                        )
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
            "deleted_chat_ids": deleted_chat_ids,
            "deleted_chats": deleted_chats,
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
        exclude_chat_ids: set[str] | None = None,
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
            exclude_chat_ids=exclude_chat_ids,
            now=now,
        )
        if dry_run:
            return {
                **report,
                "dry_run": True,
                "executed": False,
                "deleted_count": 0,
                "deleted_by_scope": {},
                "deleted_chat_ids": [],
                "deleted_chats": [],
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
        deleted_chat_ids: list[str] | None = None,
        deleted_chats: list[dict] | None = None,
    ) -> dict:
        return {
            "answer": answer,
            "sources": ["housekeeper"],
            "source_links": {},
            "clarification_options": (options or [])[:6],
            "deleted_chat_ids": list(deleted_chat_ids or []),
            "deleted_chats": list(deleted_chats or []),
            "ok": ok,
            "confidence": 1.0 if ok else 0.0,
            "fast_path": True,
        }

    def handle_query(
        self,
        question: str,
        category: str | None = None,
        active_chat_id: str | None = None,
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
            ]
            if result["deleted_count"] == 1 and len(result.get("deleted_chats") or []) == 1:
                del_title = result["deleted_chats"][0].get("title") or ""
                lines.append(
                    f'Đã xóa cuộc trò chuyện "{del_title}".'
                    if vi
                    else f'Deleted conversation "{del_title}".'
                )
            else:
                lines.append(
                    f"Đã xóa **{result['deleted_count']}** mục ({breakdown or '0'}), giải phóng **{_format_bytes(result['reclaimed_bytes'])}**."
                    if vi
                    else f"Removed **{result['deleted_count']}** item(s) ({breakdown or 'none'}), reclaiming **{_format_bytes(result['reclaimed_bytes'])}**."
                )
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
            return self._wrap_response(
                "\n".join(lines),
                ok=True,
                deleted_chat_ids=result.get("deleted_chat_ids"),
                deleted_chats=result.get("deleted_chats"),
            )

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
        if scope in {"current_chat", "chat_by_id"}:
            target_id = active_chat_id if scope == "current_chat" else parsed["chat_id"]
            chat = (
                chat_history.get_chat(target_id, database_path=self.chat_db_path)
                if target_id
                else None
            )
            if chat is None:
                if scope == "current_chat":
                    msg = (
                        "Hiện không có cuộc trò chuyện đang mở nào được lưu để xóa.\n\nSource: [housekeeper]"
                        if vi
                        else "There is no active saved conversation to delete.\n\nSource: [housekeeper]"
                    )
                else:
                    msg = (
                        f"Không tìm thấy cuộc trò chuyện `{target_id}`.\n\nSource: [housekeeper]"
                        if vi
                        else f"Conversation `{target_id}` was not found.\n\nSource: [housekeeper]"
                    )
                return self._wrap_response(msg, ok=False)
            candidate = _build_chat_candidate(chat)
            token = self._store_plan(
                [candidate],
                scope=scope,
                language=parsed["language"],
                reason=question,
                compact=True,
            )
            lines = [
                (
                    f"**Xem trước xóa cuộc trò chuyện (`{token}`) — Chưa xóa dữ liệu**"
                    if vi
                    else f"**Delete Conversation Preview (`{token}`) — Nothing Deleted Yet**"
                ),
                (
                    f"- **Cuộc trò chuyện:** {candidate['label']}\n"
                    f"- **Số tin nhắn:** {candidate['message_count']}\n"
                    f"- **Cập nhật lần cuối:** {_short_ts(candidate['timestamp'])}\n\n"
                    f"Nhấn xác nhận bên dưới để xóa vĩnh viễn cuộc trò chuyện này (hết hạn sau {self.confirmation_ttl_seconds // 60} phút)."
                    if vi
                    else f"- **Conversation:** {candidate['label']}\n"
                    f"- **Messages:** {candidate['message_count']}\n"
                    f"- **Last updated:** {_short_ts(candidate['timestamp'])}\n\n"
                    f"Confirm below to permanently delete this conversation (plan expires in {self.confirmation_ttl_seconds // 60} min)."
                ),
                "",
                "Source: [housekeeper]",
            ]
            options = [
                {
                    "label": (
                        "Xác nhận xóa cuộc trò chuyện này"
                        if vi
                        else "Confirm delete this conversation"
                    ),
                    "question": f"Xác nhận dọn dẹp {token}" if vi else f"Confirm housekeeper {token}",
                },
                {
                    "label": "Hủy bỏ" if vi else "Cancel",
                    "question": f"Hủy dọn dẹp {token}" if vi else f"Cancel housekeeper {token}",
                },
            ]
            return self._wrap_response("\n".join(lines), options=options, ok=True)

        if scope == "chat_by_title":
            title_query = parsed["title_query"]
            match_all = bool(parsed.get("match_all"))
            matches = self.find_chats_by_title(title_query)
            if not matches:
                msg = (
                    f'Không tìm thấy cuộc trò chuyện nào khớp với "{title_query}".\n\nSource: [housekeeper]'
                    if vi
                    else f'No conversation matched "{title_query}".\n\nSource: [housekeeper]'
                )
                return self._wrap_response(
                    msg,
                    options=[
                        {
                            "label": "Kiểm tra lịch sử trò chuyện" if vi else "Audit conversations",
                            "question": "Kiểm tra lịch sử trò chuyện" if vi else "Audit chat history",
                        }
                    ],
                    ok=False,
                )
            if len(matches) == 1 or match_all:
                candidates = [_build_chat_candidate(chat) for chat in matches]
                token = self._store_plan(
                    candidates,
                    scope="chat_by_title",
                    language=parsed["language"],
                    reason=question,
                    compact=True,
                )
                if len(candidates) == 1:
                    cand = candidates[0]
                    lines = [
                        (
                            f"**Xem trước xóa cuộc trò chuyện (`{token}`) — Chưa xóa dữ liệu**"
                            if vi
                            else f"**Delete Conversation Preview (`{token}`) — Nothing Deleted Yet**"
                        ),
                        (
                            f"- **Cuộc trò chuyện:** {cand['label']}\n"
                            f"- **Số tin nhắn:** {cand['message_count']}\n"
                            f"- **Cập nhật lần cuối:** {_short_ts(cand['timestamp'])}\n\n"
                            f"Nhấn xác nhận bên dưới để xóa vĩnh viễn cuộc trò chuyện này (hết hạn sau {self.confirmation_ttl_seconds // 60} phút)."
                            if vi
                            else f"- **Conversation:** {cand['label']}\n"
                            f"- **Messages:** {cand['message_count']}\n"
                            f"- **Last updated:** {_short_ts(cand['timestamp'])}\n\n"
                            f"Confirm below to permanently delete this conversation (plan expires in {self.confirmation_ttl_seconds // 60} min)."
                        ),
                        "",
                        "Source: [housekeeper]",
                    ]
                    confirm_label = (
                        "Xác nhận xóa cuộc trò chuyện này"
                        if vi
                        else "Confirm delete this conversation"
                    )
                else:
                    lines = [
                        (
                            f"**Xem trước xóa {len(candidates)} cuộc trò chuyện (`{token}`) — Chưa xóa dữ liệu**"
                            if vi
                            else f"**Delete {len(candidates)} Matching Conversations Preview (`{token}`) — Nothing Deleted Yet**"
                        ),
                        "| # | Cuộc trò chuyện | Tin nhắn | Cập nhật |"
                        if vi
                        else "| # | Conversation | Messages | Updated |",
                        "| --- | --- | --- | --- |",
                    ]
                    for idx, cand in enumerate(candidates[:_MAX_DISPLAY_ITEMS], start=1):
                        lines.append(
                            f"| {idx} | {cand['label']} | {cand['message_count']} | {_short_ts(cand['timestamp'])} |"
                        )
                    if len(candidates) > _MAX_DISPLAY_ITEMS:
                        lines.append(
                            f"*... và {len(candidates) - _MAX_DISPLAY_ITEMS} cuộc trò chuyện khác.*"
                            if vi
                            else f"*... and {len(candidates) - _MAX_DISPLAY_ITEMS} more conversation(s).*"
                        )
                    lines.append("")
                    lines.append(
                        f"Nhấn xác nhận bên dưới để xóa vĩnh viễn **{len(candidates)}** cuộc trò chuyện đã liệt kê (hết hạn sau {self.confirmation_ttl_seconds // 60} phút)."
                        if vi
                        else f"Confirm below to permanently delete the **{len(candidates)}** listed conversation(s) (plan expires in {self.confirmation_ttl_seconds // 60} min)."
                    )
                    lines.extend(["", "Source: [housekeeper]"])
                    confirm_label = (
                        f"Xác nhận xóa {len(candidates)} cuộc trò chuyện"
                        if vi
                        else f"Confirm delete {len(candidates)} conversation(s)"
                    )
                options = [
                    {
                        "label": confirm_label,
                        "question": f"Xác nhận dọn dẹp {token}" if vi else f"Confirm housekeeper {token}",
                    },
                    {
                        "label": "Hủy bỏ" if vi else "Cancel",
                        "question": f"Hủy dọn dẹp {token}" if vi else f"Cancel housekeeper {token}",
                    },
                ]
                return self._wrap_response("\n".join(lines), options=options, ok=True)

            # Multiple matches -> disambiguation buttons (each opens preview -> confirm)
            lines = [
                (
                    f'Tìm thấy **{len(matches)}** cuộc trò chuyện khớp với "{title_query}". Bạn muốn xóa cuộc trò chuyện nào?'
                    if vi
                    else f'I found **{len(matches)}** conversations matching "{title_query}". Which one would you like to delete?'
                ),
                "| # | Cuộc trò chuyện | Tin nhắn | Cập nhật |"
                if vi
                else "| # | Conversation | Messages | Updated |",
                "| --- | --- | --- | --- |",
            ]
            for idx, chat in enumerate(matches[:10], start=1):
                lines.append(
                    f"| {idx} | {_truncate(chat.get('title') or chat['id'], 52)} | "
                    f"{int(chat.get('message_count') or 0)} | "
                    f"{_short_ts(chat.get('updated_at') or chat.get('created_at'))} |"
                )
            lines.extend(["", "Source: [housekeeper]"])
            options = []
            for idx, chat in enumerate(matches[:5], start=1):
                short_title = _truncate(chat.get("title") or chat["id"], 42)
                dt = _parse_iso_dt(chat.get("updated_at") or chat.get("created_at"))
                date_label = dt.strftime("%Y-%m-%d") if dt else ""
                label = f"{idx}. {short_title} ({date_label})" if date_label else f"{idx}. {short_title}"
                options.append(
                    {
                        "label": label,
                        "question": (
                            f"Xóa cuộc trò chuyện id:{chat['id']}"
                            if vi
                            else f"Delete conversation id:{chat['id']}"
                        ),
                    }
                )
            all_q_prefix = "Xóa tất cả cuộc trò chuyện " if vi else "Delete all conversations "
            safe_query = title_query[: max(1, 480 - len(all_q_prefix))]
            options.append(
                {
                    "label": (
                        f"Xóa tất cả {len(matches)} cuộc trò chuyện khớp"
                        if vi
                        else f"Delete all {len(matches)} matching conversations"
                    ),
                    "question": f"{all_q_prefix}{safe_query}",
                }
            )
            return self._wrap_response("\n".join(lines), options=options, ok=True)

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

        exclude_chat_ids = (
            {active_chat_id}
            if active_chat_id and scope in {"chats", "all"}
            else None
        )
        protect_recent = 0 if exclude_chat_ids else 60
        report = self.audit(
            scope=scope,
            category=eff_category,
            limit=parsed["limit"],
            older_than_hours=parsed["older_than_hours"],
            before=parsed["before"],
            keep_latest=parsed["keep_latest"],
            protect_recent_chat_seconds=protect_recent,
            exclude_chat_ids=exclude_chat_ids,
        )

        if action == "audit":
            options: list[dict] = []
            if scope == "chats":
                if report["totals"]["chats"]["count"] > 0:
                    options.append(
                        {
                            "label": (
                                "Xem trước xóa 1 cuộc trò chuyện cũ nhất"
                                if vi
                                else "Preview delete oldest 1 conversation"
                            ),
                            "question": (
                                "Xóa 1 cuộc trò chuyện cũ nhất"
                                if vi
                                else "Delete oldest 1 conversation"
                            ),
                        }
                    )
                if active_chat_id:
                    options.append(
                        {
                            "label": (
                                "Xóa cuộc trò chuyện này"
                                if vi
                                else "Delete this conversation"
                            ),
                            "question": (
                                "Xóa cuộc trò chuyện này"
                                if vi
                                else "Delete this conversation"
                            ),
                        }
                    )
            else:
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
            if scope == "chats":
                options = [
                    {
                        "label": "Xóa 1 cuộc trò chuyện cũ nhất" if vi else "Clean oldest 1 conversation",
                        "question": "Xóa 1 cuộc trò chuyện cũ nhất" if vi else "Clean oldest 1 conversation",
                    },
                    {
                        "label": "Xóa 3 cuộc trò chuyện cũ nhất" if vi else "Clean oldest 3 conversations",
                        "question": "Xóa 3 cuộc trò chuyện cũ nhất" if vi else "Clean oldest 3 conversations",
                    },
                    {
                        "label": "Xóa cuộc trò chuyện cũ hơn 7 ngày" if vi else "Clean conversations older than 7 days",
                        "question": "Xóa cuộc trò chuyện cũ hơn 7 ngày" if vi else "Clean conversations older than 7 days",
                    },
                ]
                if active_chat_id:
                    options.append(
                        {
                            "label": "Xóa cuộc trò chuyện này" if vi else "Delete this conversation",
                            "question": "Xóa cuộc trò chuyện này" if vi else "Delete this conversation",
                        }
                    )
            elif scope == "logs":
                options = [
                    {
                        "label": "Dọn nhật ký cũ hơn 30 ngày" if vi else "Clean logs older than 30 days",
                        "question": "Dọn nhật ký cũ hơn 30 ngày" if vi else "Clean logs older than 30 days",
                    },
                    {
                        "label": "Dọn nhật ký giữ lại 100 dòng mới nhất" if vi else "Clean logs keep latest 100",
                        "question": "Dọn nhật ký giữ lại 100 dòng mới nhất" if vi else "Clean logs keep latest 100",
                    },
                ]
            else:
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
