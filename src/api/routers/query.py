"""Query, health, and category API routes."""

import time
from typing import Optional

from fastapi import APIRouter, HTTPException
from openai import APIConnectionError, APIStatusError
from pydantic import BaseModel, Field

from src.core.settings import PROMPT_VERSION

router = APIRouter()


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500, description="User question")
    category: Optional[str] = None
    specialist: Optional[str] = Field(default=None, max_length=120)
    chat_id: Optional[str] = Field(default=None, max_length=120)


class QueryResponse(BaseModel):
    answer: str
    sources: list
    ok: bool
    confidence: float
    latency_ms: int
    file_attachment: Optional[dict] = None
    source_links: dict[str, dict] = Field(default_factory=dict)
    clarification_options: list[dict] = Field(default_factory=list)
    deleted_chat_ids: list[str] = Field(default_factory=list)
    deleted_chats: list[dict] = Field(default_factory=list)


@router.post("/query", response_model=QueryResponse, summary="Ask a question")
def query(req: QueryRequest):
    from src.api import conn

    engine = conn.get_engine()
    t0 = time.time()

    try:
        result = engine.query(
            req.question,
            category=req.category,
            specialist=req.specialist,
            chat_id=req.chat_id,
        )
    except APIConnectionError as e:
        conn.issue_logger.error("LLM API connection failed: %s", type(e).__name__)
        raise HTTPException(
            status_code=503,
            detail="The configured LLM API is unavailable. Check LLM_API_BASE_URL and network connectivity.",
        ) from e
    except APIStatusError as e:
        conn.issue_logger.error("LLM API returned HTTP %s", e.status_code)
        if e.status_code == 404:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"LLM model '{engine.model}' or API endpoint was not found. "
                    f"Check LLM_MODEL and LLM_API_BASE_URL. Provider message: {e.message}"
                ),
            ) from e
        raise HTTPException(
            status_code=502,
            detail=f"LLM API request failed: {e.message}",
        ) from e
    except Exception as e:
        conn.issue_logger.error("API query failed: %s", type(e).__name__)
        raise HTTPException(status_code=500, detail=str(e))

    ms = int((time.time() - t0) * 1000)

    if result.get("moderated"):
        conn.queue_for_review(conn.REVIEW_FILE, "[moderated input]", result)
    else:
        conn.log_query(conn.LOG_FILE, req.question, result, ms, engine.model, req.category)
        conn.queue_for_review(conn.REVIEW_FILE, req.question, result)

    return QueryResponse(**result, latency_ms=ms)


@router.get("/health", summary="Health check")
def health():
    from src.api import conn

    engine = conn.get_engine()
    return {
        "status": "ok",
        "model": engine.model,
        "chunks_indexed": len(engine.chunks),
        "prompt_version": PROMPT_VERSION,
    }


@router.get("/categories", summary="List available filter categories")
def categories(scope: str | None = None):
    from src.api import conn

    ordered_upload: list[str] = []
    seen_upload: set[str] = set()
    for item in conn.upload_store.list_imports():
        if item.get("status") == "rejected":
            continue
        category = (item.get("extracted") or {}).get("category")
        if category and category not in seen_upload:
            seen_upload.add(category)
            ordered_upload.append(category)

    disk_only: list[str] = []
    record_root = conn.upload_store.dataset_dir / "records"
    if record_root.exists():
        for entry in record_root.iterdir():
            if entry.is_dir() and entry.name and entry.name not in seen_upload:
                seen_upload.add(entry.name)
                disk_only.append(entry.name)
    disk_only.sort()
    ordered_upload.extend(disk_only)

    if scope in {"upload", "record", "records"}:
        return {"categories": ordered_upload}
    engine = conn.get_engine()
    indexed_categories = {
        chunk.get("category") for chunk in engine.chunks if chunk.get("category")
    }
    ordered = ordered_upload + sorted(indexed_categories - seen_upload)
    return {"categories": ordered or ["product", "features", "troubleshooting"]}
