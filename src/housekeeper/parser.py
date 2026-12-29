"""EN/VI Housekeeper command parser, scope constants, and formatting helpers."""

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

from src.core.text_utils import fold_vietnamese as _fold_vietnamese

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


