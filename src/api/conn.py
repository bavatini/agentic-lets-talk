"""FastAPI backend application assembling modular domain routers."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routers import datasets, housekeeper, query, tts
from src.api.tts_service import get_tts_provider
from src.core.issue_logging import get_issue_logger
from src.core.settings import REVIEW_FILE, get_cors_origins
from src.documents.ocr import extract_dataset_document
from src.documents.store import ManualUploadStore
from src.rag.engine import get_engine
from src.rag.feedback import queue_for_review
from src.rag.observability import log_query

LOG_FILE = Path(__file__).resolve().parents[2] / "data" / "query_log.jsonl"
issue_logger = get_issue_logger()
upload_store = ManualUploadStore()

# Re-export router schemas and helpers for backward compatibility
ALLOWED_UPLOAD_TYPES = datasets.ALLOWED_UPLOAD_TYPES
MAX_UPLOAD_BYTES = datasets.MAX_UPLOAD_BYTES
QueryRequest = query.QueryRequest
QueryResponse = query.QueryResponse
ImportReviewRequest = datasets.ImportReviewRequest
BatchImportReviewRequest = datasets.BatchImportReviewRequest
UpdateImportExtractedRequest = datasets.UpdateImportExtractedRequest
HousekeeperCleanRequest = housekeeper.HousekeeperCleanRequest
TTSRequest = tts.TTSRequest
_content_disposition_inline = datasets._content_disposition_inline


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        get_engine()
    except Exception as exc:
        issue_logger.error("API startup failed: %s", type(exc).__name__)
        raise
    yield


app = FastAPI(
    title="Bavatini Intelligent Professional Assistant",
    description="Support connection APIs for Let's Talk documentation.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_request_issues(request, call_next):
    try:
        response = await call_next(request)
    except Exception as exc:
        issue_logger.error("API request failed: %s", type(exc).__name__)
        raise
    if response.status_code >= 400:
        issue_logger.error("API request returned HTTP %s", response.status_code)
    return response


app.include_router(query.router)
app.include_router(datasets.router)
app.include_router(housekeeper.router)
app.include_router(tts.router)
