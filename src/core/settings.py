"""Shared RAG configuration, server defaults, security origins, and data paths."""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

APP_NAME = "Let's Talk"
APP_TAGLINE = "Intelligent Professional Assistant."

DEFAULT_API_HOST = "bavatini-api"
DEFAULT_FRONTEND_HOST = "bavatini-lets-talk"
DEFAULT_API_BIND_HOST = "127.0.0.1"
DEFAULT_API_PORT = 8001
DEFAULT_STREAMLIT_PORT = 8501
DEFAULT_MAX_UPLOAD_MB = 50
DEFAULT_FRONTEND_MAX_UPLOAD_MB = 200
DEFAULT_LLM_MAX_RETRIES = 0
DEFAULT_OCR_VISION_DETAIL = "auto"
DEFAULT_OCR_REASONING_EFFORT = "none"
DEFAULT_OCR_MAX_CHUNKS = 25
DEFAULT_OCR_PDF_TEXT_FIRST = True

_VALID_OCR_VISION_DETAILS = ("low", "auto", "high")
_VALID_OCR_REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high")
_TRUE_BOOL_VALUES = ("1", "true", "yes", "on")
_FALSE_BOOL_VALUES = ("0", "false", "no", "off")


def _parse_port(env_name: str, default: int) -> int:
    raw = os.environ.get(env_name, "").strip()
    if not raw:
        return default
    try:
        port = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{env_name} must be an integer between 1 and 65535, got {raw!r}"
        ) from exc
    if not (1 <= port <= 65535):
        raise ValueError(
            f"{env_name} must be an integer between 1 and 65535, got {raw!r}"
        )
    return port


def get_api_host() -> str:
    return os.environ.get("API_HOST", "").strip() or DEFAULT_API_HOST


def get_api_bind_host() -> str:
    return os.environ.get("API_BIND_HOST", "").strip() or DEFAULT_API_BIND_HOST


def get_frontend_host() -> str:
    return os.environ.get("FRONTEND_HOST", "").strip() or DEFAULT_FRONTEND_HOST


def get_api_port() -> int:
    return _parse_port("API_PORT", DEFAULT_API_PORT)


def get_streamlit_port() -> int:
    return _parse_port("STREAMLIT_PORT", DEFAULT_STREAMLIT_PORT)


def get_max_upload_mb() -> int:
    raw = os.environ.get("MAX_UPLOAD_MB", "").strip()
    if not raw:
        return DEFAULT_MAX_UPLOAD_MB
    try:
        limit_mb = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"MAX_UPLOAD_MB must be an integer between 1 and 200, got {raw!r}"
        ) from exc
    if not (1 <= limit_mb <= 200):
        raise ValueError(
            f"MAX_UPLOAD_MB must be an integer between 1 and 200, got {raw!r}"
        )
    return limit_mb


def get_frontend_max_upload_mb() -> int:
    raw = os.environ.get("FRONTEND_MAX_UPLOAD_MB", "").strip()
    if not raw:
        return max(DEFAULT_FRONTEND_MAX_UPLOAD_MB, get_max_upload_mb())
    try:
        limit_mb = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"FRONTEND_MAX_UPLOAD_MB must be an integer between 1 and 1000, got {raw!r}"
        ) from exc
    if not (1 <= limit_mb <= 1000):
        raise ValueError(
            f"FRONTEND_MAX_UPLOAD_MB must be an integer between 1 and 1000, got {raw!r}"
        )
    return limit_mb


def get_llm_max_retries() -> int:
    raw = os.environ.get("LLM_MAX_RETRIES", "").strip()
    if not raw:
        return DEFAULT_LLM_MAX_RETRIES
    try:
        retries = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"LLM_MAX_RETRIES must be an integer between 0 and 5, got {raw!r}"
        ) from exc
    if not (0 <= retries <= 5):
        raise ValueError(
            f"LLM_MAX_RETRIES must be an integer between 0 and 5, got {raw!r}"
        )
    return retries


def get_ocr_vision_detail() -> str:
    raw = os.environ.get("OCR_VISION_DETAIL", "").strip().lower()
    if not raw:
        return DEFAULT_OCR_VISION_DETAIL
    if raw not in _VALID_OCR_VISION_DETAILS:
        raise ValueError(
            f"OCR_VISION_DETAIL must be one of {_VALID_OCR_VISION_DETAILS}, got {raw!r}"
        )
    return raw


def get_ocr_reasoning_effort() -> str | None:
    raw = os.environ.get("OCR_REASONING_EFFORT", "").strip().lower()
    if not raw:
        return DEFAULT_OCR_REASONING_EFFORT
    if raw in ("off", "default"):
        return None
    if raw not in _VALID_OCR_REASONING_EFFORTS:
        raise ValueError(
            f"OCR_REASONING_EFFORT must be one of {_VALID_OCR_REASONING_EFFORTS}, 'off', or 'default', got {raw!r}"
        )
    return raw


def get_ocr_max_chunks() -> int:
    raw = os.environ.get("OCR_MAX_CHUNKS", "").strip()
    if not raw:
        return DEFAULT_OCR_MAX_CHUNKS
    try:
        max_chunks = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"OCR_MAX_CHUNKS must be an integer between 1 and 200, got {raw!r}"
        ) from exc
    if not (1 <= max_chunks <= 200):
        raise ValueError(
            f"OCR_MAX_CHUNKS must be an integer between 1 and 200, got {raw!r}"
        )
    return max_chunks


def get_ocr_pdf_text_first() -> bool:
    raw = os.environ.get("OCR_PDF_TEXT_FIRST", "").strip().lower()
    if not raw:
        return DEFAULT_OCR_PDF_TEXT_FIRST
    if raw in _TRUE_BOOL_VALUES:
        return True
    if raw in _FALSE_BOOL_VALUES:
        return False
    raise ValueError(
        f"OCR_PDF_TEXT_FIRST must be a boolean value, got {raw!r}"
    )


def get_api_url() -> str:
    explicit = os.environ.get("API_URL", "").strip().rstrip("/")
    if explicit:
        return explicit
    return f"http://{get_api_host()}:{get_api_port()}"


def get_frontend_url() -> str:
    explicit = os.environ.get("FRONTEND_URL", "").strip().rstrip("/")
    if explicit:
        return explicit
    return f"http://{get_frontend_host()}:{get_streamlit_port()}"


def get_cors_origins() -> list[str]:
    raw = os.environ.get("CORS_ALLOW_ORIGINS", "").strip()
    if raw:
        return [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]
    port = get_streamlit_port()
    origins = [
        get_frontend_url(),
        f"http://localhost:{port}",
        f"http://127.0.0.1:{port}",
    ]
    return list(dict.fromkeys(origins))


API_HOST = get_api_host()
API_BIND_HOST = get_api_bind_host()
FRONTEND_HOST = get_frontend_host()
API_PORT = get_api_port()
STREAMLIT_PORT = get_streamlit_port()
API_URL = get_api_url()
FRONTEND_URL = get_frontend_url()
MAX_UPLOAD_MB = get_max_upload_mb()
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
FRONTEND_MAX_UPLOAD_MB = get_frontend_max_upload_mb()

DATA_DIR = BASE_DIR / "data"
DATASET_DIR = DATA_DIR / "dataset"
FAQ_DATASET_DIR = DATASET_DIR / "faq"
SYSTEM_DATASET_DIR = DATASET_DIR / "system"
EDGE_CASES_FILE = SYSTEM_DATASET_DIR / "edge_cases.json"
POLICIES_FILE = SYSTEM_DATASET_DIR / "policies.json"
SUGGESTIONS_FILE = SYSTEM_DATASET_DIR / "suggestions.json"
POLICY_PROPOSALS_FILE = DATA_DIR / "policy_proposals.jsonl"
EDGE_CASE_PROPOSALS_FILE = DATA_DIR / "edge_case_proposals.jsonl"
UPLOAD_DIR = DATA_DIR / "uploads"
UPLOAD_DB_PATH = DATA_DIR / "manual_uploads.sqlite3"
UPLOAD_AUDIT_FILE = DATA_DIR / "upload_audit.jsonl"
PROMPTS_DIR = DATA_DIR / "prompts"
INDEX_DIR = DATA_DIR / "index_store"
REVIEW_FILE = DATA_DIR / "review_queue.jsonl"
FEEDBACK_FILE = DATA_DIR / "feedback.jsonl"
LLM_USAGE_LOG_FILE = DATA_DIR / "llm_usage.jsonl"
LEARNED_DOCUMENT = FAQ_DATASET_DIR / "product" / "reviewed_answers.txt"
CHROMA_PATH = str(INDEX_DIR / "chroma_db")
CHUNKS_PATH = INDEX_DIR / "chunks.pkl"
CHECKSUM_PATH = INDEX_DIR / "dataset_checksum.txt"
COLLECTION_NAME = "lets-talk"

CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOP_K_RETRIEVE = 8
HYBRID_CANDIDATE_K = 20
RRF_K = 60
TOP_K = 4
MIN_RERANK_SCORE = -9.0
PROMPT_VERSION = "cooking"
TEMPERATURE = 0.0
MAX_TOKENS = 4000
RETRY_MAX_TOKENS = 6000

INDEX_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)
