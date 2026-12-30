"""Manual OCR upload, inline editing, HITL review, file preview, and audit routes."""

import asyncio
import contextlib
import hashlib
import inspect
import re
import threading
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from openai import APIConnectionError, APIStatusError
from pydantic import BaseModel, Field

from src.core.settings import MAX_UPLOAD_BYTES
from src.core.text_utils import fold_vietnamese
from src.documents.ocr import (
    ExtractedDatasetDocument,
    ExtractionCancelledError,
    extract_dataset_document,
)

router = APIRouter()

ALLOWED_UPLOAD_TYPES = {
    "image/png",
    "image/jpeg",
    "application/pdf",
    "text/plain",
    "text/csv",
    "text/markdown",
}
_EXTENSION_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".csv": "text/csv",
    ".md": "text/markdown",
}
_GENERIC_UPLOAD_TYPES = {
    "",
    "application/octet-stream",
    "text/x-markdown",
    "application/vnd.ms-excel",
}


class ImportReviewRequest(BaseModel):
    decision: str = Field(pattern="^(approve|reject)$")
    reviewer: str = Field(min_length=1, max_length=200)
    reason: str = Field(default="", max_length=2000)


class BatchImportReviewRequest(BaseModel):
    import_ids: list[str] = Field(min_length=1, max_length=200)
    decision: str = Field(pattern="^(approve|reject)$")
    reviewer: str = Field(min_length=1, max_length=200)
    reason: str = Field(default="", max_length=2000)


class UpdateImportExtractedRequest(BaseModel):
    extracted: ExtractedDatasetDocument
    editor: str = Field(default="reviewer", min_length=1, max_length=120)


def _normalize_upload_category(category: str) -> str:
    normalized_category = category.strip().casefold()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", normalized_category):
        raise HTTPException(
            status_code=422,
            detail="Category may contain only letters, digits, underscores, and hyphens.",
        )
    return normalized_category


def _resolve_upload_media_type(filename: str | None, content_type: str | None) -> str:
    raw = (content_type or "").split(";", 1)[0].strip().lower()
    if raw in ALLOWED_UPLOAD_TYPES:
        return raw
    if raw in _GENERIC_UPLOAD_TYPES and filename:
        return _EXTENSION_MEDIA_TYPES.get(
            Path(filename).suffix.lower(), raw or "application/octet-stream"
        )
    return raw or "application/octet-stream"


def _content_disposition_inline(filename: str) -> str:
    cleaned = re.sub(r'["\r\n]+', "_", filename or "document")
    ascii_name = re.sub(r"[^\x20-\x7e]+", "_", fold_vietnamese(cleaned))
    ascii_name = re.sub(r'["\r\n]+', "_", ascii_name) or "document"
    if cleaned == ascii_name:
        return f'inline; filename="{ascii_name}"'
    return f'inline; filename="{ascii_name}"; filename*=UTF-8\'\'{quote(cleaned, safe="")}'


async def _stage_uploaded_file(
    file: UploadFile,
    normalized_category: str,
    allow_duplicate: bool = True,
    request: Request | None = None,
) -> dict:
    from src.api import conn

    media_type = _resolve_upload_media_type(file.filename, file.content_type)
    if media_type not in ALLOWED_UPLOAD_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Upload PNG, JPEG, PDF, TXT, CSV, or Markdown files.",
        )
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if not content:
        raise HTTPException(status_code=422, detail="The uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        limit_mb = max(1, MAX_UPLOAD_BYTES // (1024 * 1024))
        raise HTTPException(
            status_code=413,
            detail=f"The upload exceeds {limit_mb} MB.",
        )

    if not allow_duplicate:
        content_sha256 = hashlib.sha256(content).hexdigest()
        duplicate = conn.upload_store.find_duplicate_by_sha256(
            content_sha256, normalized_category
        )
        if duplicate is not None:
            raise HTTPException(
                status_code=409,
                detail=(
                    f'Duplicate file: "{duplicate["filename"]}" is already '
                    f'{duplicate["status"]} as record "{duplicate["record_key"]}". '
                    'Enable "Replace existing" to re-extract.'
                ),
            )

    try:
        if request is not None and await request.is_disconnected():
            raise HTTPException(
                status_code=499,
                detail="Upload extraction cancelled by client.",
            )
        engine = conn.get_engine()
        ocr_gw = getattr(engine, "__dict__", {}).get("ocr_gateway")
        gateway = ocr_gw if ocr_gw is not None else engine.gateway
        cancel_event = threading.Event()
        watch_task: asyncio.Task | None = None
        if request is not None:
            async def _watch_disconnect() -> None:
                while not cancel_event.is_set():
                    await asyncio.sleep(0.25)
                    if await request.is_disconnected():
                        cancel_event.set()
                        return

            watch_task = asyncio.create_task(_watch_disconnect())

        extract_fn = conn.extract_dataset_document
        accepts_cancel = False
        try:
            params = inspect.signature(extract_fn).parameters
            accepts_cancel = "cancel_event" in params or any(
                param.kind == inspect.Parameter.VAR_KEYWORD
                for param in params.values()
            )
        except (TypeError, ValueError):
            accepts_cancel = False

        try:
            if accepts_cancel:
                extracted = await asyncio.to_thread(
                    extract_fn,
                    gateway,
                    file.filename or "upload",
                    media_type,
                    content,
                    normalized_category,
                    cancel_event=cancel_event,
                )
            else:
                extracted = await asyncio.to_thread(
                    extract_fn,
                    gateway,
                    file.filename or "upload",
                    media_type,
                    content,
                    normalized_category,
                )
        finally:
            cancel_event.set()
            if watch_task is not None:
                watch_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watch_task

        if request is not None and await request.is_disconnected():
            raise HTTPException(
                status_code=499,
                detail="Upload extraction cancelled by client.",
            )
        return conn.upload_store.create_import(
            file.filename or "upload",
            content,
            extracted,
            media_type=media_type,
        )
    except ExtractionCancelledError as exc:
        raise HTTPException(
            status_code=499,
            detail="Upload extraction cancelled by client.",
        ) from exc
    except HTTPException:
        raise
    except ValueError as exc:
        conn.issue_logger.error("Dataset OCR extraction failed: %s", type(exc).__name__)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (APIConnectionError, APIStatusError) as exc:
        conn.issue_logger.error("Dataset OCR provider call failed: %s", type(exc).__name__)
        raise HTTPException(
            status_code=502,
            detail="The OCR service is unavailable. Verify the configured Gemini API.",
        ) from exc
    except Exception as exc:
        conn.issue_logger.error("Dataset import failed: %s", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Unable to stage the upload.") from exc


@router.post(
    "/datasets/imports",
    summary="OCR and stage a manual dataset upload for HR review",
)
async def create_dataset_import(
    request: Request,
    file: UploadFile = File(...),
    category: str = Form(..., min_length=1, max_length=100),
    allow_duplicate: bool = Form(default=True),
):
    normalized_category = _normalize_upload_category(category)
    return await _stage_uploaded_file(
        file,
        normalized_category,
        allow_duplicate=allow_duplicate,
        request=request,
    )


@router.post(
    "/datasets/imports/batch",
    summary="OCR and stage multiple manual dataset uploads for review",
)
async def create_dataset_imports_batch(
    request: Request,
    files: list[UploadFile] = File(...),
    category: str = Form(..., min_length=1, max_length=100),
    allow_duplicate: bool = Form(default=True),
):
    if not files:
        raise HTTPException(status_code=422, detail="At least one file is required.")
    normalized_category = _normalize_upload_category(category)
    results: list[dict] = []
    succeeded = 0
    failed = 0
    for file in files:
        if await request.is_disconnected():
            raise HTTPException(
                status_code=499,
                detail="Upload extraction cancelled by client.",
            )
        filename = file.filename or "upload"
        try:
            staged = await _stage_uploaded_file(
                file,
                normalized_category,
                allow_duplicate=allow_duplicate,
                request=request,
            )
        except HTTPException as exc:
            failed += 1
            results.append(
                {
                    "filename": filename,
                    "ok": False,
                    "status_code": exc.status_code,
                    "error": exc.detail,
                }
            )
        else:
            succeeded += 1
            results.append({"filename": filename, "ok": True, "import": staged})
    return {
        "total": len(results),
        "succeeded": succeeded,
        "failed": failed,
        "results": results,
    }


@router.post(
    "/datasets/imports/review-batch",
    summary="Approve or reject multiple extracted dataset records",
)
def review_dataset_imports_batch(request: BatchImportReviewRequest):
    from src.api import conn

    unique_ids = list(dict.fromkeys(request.import_ids))
    results: list[dict] = []
    succeeded = 0
    failed = 0
    for import_id in unique_ids:
        try:
            reviewed = conn.upload_store.review(
                import_id,
                request.decision,
                request.reviewer,
                request.reason,
            )
        except KeyError:
            failed += 1
            results.append(
                {
                    "import_id": import_id,
                    "ok": False,
                    "status_code": 404,
                    "error": "Dataset import not found.",
                }
            )
        except ValueError as exc:
            failed += 1
            results.append(
                {
                    "import_id": import_id,
                    "ok": False,
                    "status_code": 409,
                    "error": str(exc),
                }
            )
        else:
            succeeded += 1
            results.append({"import_id": import_id, "ok": True, "import": reviewed})

    warning = None
    if request.decision == "approve" and succeeded > 0:
        try:
            conn.get_engine().refresh_knowledge()
        except Exception as exc:
            conn.issue_logger.error(
                "Approved dataset index refresh failed: %s", type(exc).__name__
            )
            warning = (
                "The import was approved, but the knowledge index could not be "
                "refreshed. It will refresh before the next question."
            )

    return {
        "decision": request.decision,
        "total": len(results),
        "succeeded": succeeded,
        "failed": failed,
        "results": results,
        "warning": warning,
    }


@router.get("/datasets/imports", summary="List manual dataset imports")
def list_dataset_imports(status: str | None = None):
    from src.api import conn

    if status and status not in {"pending", "approved", "rejected"}:
        raise HTTPException(status_code=422, detail="Invalid import status.")
    return {"imports": conn.upload_store.list_imports(status)}


@router.get("/datasets/imports/{import_id}", summary="Read a staged dataset import")
def get_dataset_import(import_id: str):
    from src.api import conn

    result = conn.upload_store.get_import(import_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Dataset import not found.")
    return result


@router.put(
    "/datasets/imports/{import_id}",
    summary="Update extracted content of a pending dataset import",
)
def update_dataset_import_extracted(
    import_id: str, request: UpdateImportExtractedRequest
):
    from src.api import conn

    normalized_category = _normalize_upload_category(request.extracted.category)
    updated_doc = request.extracted.model_copy(
        update={"category": normalized_category}
    )
    try:
        return conn.upload_store.update_extracted(
            import_id, updated_doc, request.editor
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Dataset import not found.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get(
    "/datasets/imports/{import_id}/file",
    summary="Serve the original uploaded file linked to an extracted record",
)
def get_dataset_import_file(import_id: str):
    from src.api import conn

    file_info = conn.upload_store.get_import_file(import_id)
    if file_info is None:
        raise HTTPException(status_code=404, detail="Uploaded file not found.")
    return FileResponse(
        path=file_info["original_path"],
        media_type=file_info["media_type"],
        headers={
            "Content-Disposition": _content_disposition_inline(file_info["filename"])
        },
    )


@router.post(
    "/datasets/imports/{import_id}/review",
    summary="Approve or reject an extracted dataset record",
)
def review_dataset_import(import_id: str, request: ImportReviewRequest):
    from src.api import conn

    try:
        result = conn.upload_store.review(
            import_id,
            request.decision,
            request.reviewer,
            request.reason,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Dataset import not found.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    if request.decision == "approve":
        try:
            conn.get_engine().refresh_knowledge()
        except Exception as exc:
            conn.issue_logger.error(
                "Approved dataset index refresh failed: %s", type(exc).__name__
            )
            result["warning"] = (
                "The import was approved, but the knowledge index could not be "
                "refreshed. It will refresh before the next question."
            )
    return result


@router.get("/datasets/metrics", summary="Read dataset ingestion metrics")
def dataset_metrics():
    from src.api import conn

    return conn.upload_store.metrics()


@router.get("/datasets/audit", summary="Read the dataset approval audit log")
def dataset_audit(limit: int = 100):
    from src.api import conn

    return {"events": conn.upload_store.list_audit_events(limit)}
