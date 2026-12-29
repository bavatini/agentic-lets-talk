"""Knowledge upload and approval popup."""

import copy
import getpass
import io
import math
import threading
import time
import uuid
from html import escape
from pathlib import Path

import requests
import streamlit as st

from src.core.settings import MAX_UPLOAD_BYTES, MAX_UPLOAD_MB
from src.frontend.components.ui import API_URL, issue_logger, show_api_error


@st.cache_data(ttl=15, show_spinner=False)
def _load_existing_categories() -> list[str]:
    try:
        response = requests.get(
            f"{API_URL}/categories",
            params={"scope": "upload"},
            timeout=2,
        )
        response.raise_for_status()
        raw_categories = response.json().get("categories", [])
    except (requests.RequestException, ValueError, AttributeError):
        return []
    seen: set[str] = set()
    categories: list[str] = []
    for item in raw_categories:
        if isinstance(item, str):
            cleaned = item.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                categories.append(cleaned)
    return categories


def _load_pending_imports() -> None:
    try:
        response = requests.get(
            f"{API_URL}/datasets/imports",
            params={"status": "pending"},
            timeout=15,
        )
        response.raise_for_status()
        st.session_state.pending_dataset_imports = response.json()["imports"]
    except requests.RequestException as exc:
        issue_logger.error(
            "Dataset review queue request failed: %s", type(exc).__name__
        )
        st.session_state.pending_dataset_imports = []
        st.error("Unable to load the review queue.")


def _remove_rejected_upload_results(rejected_items: list[dict]) -> None:
    if not rejected_items:
        return
    rejected_ids = {
        item.get("id") for item in rejected_items if item.get("id")
    }
    rejected_filenames = {
        item.get("filename") for item in rejected_items if item.get("filename")
    }
    rejected_keys = {
        item.get("record_key") for item in rejected_items if item.get("record_key")
    }
    existing = st.session_state.get("chat_upload_results", [])
    if not existing:
        return
    kept: list[dict] = []
    for entry in existing:
        entry_id = entry.get("import_id")
        if entry_id:
            if entry_id in rejected_ids:
                continue
        elif (
            entry.get("filename") in rejected_filenames
            or (
                entry.get("record_key")
                and entry.get("record_key") in rejected_keys
            )
        ):
            continue
        kept.append(entry)
    st.session_state.chat_upload_results = kept


def _submit_review(import_id: str, decision: str, reviewer: str) -> None:
    review_reason = st.session_state.get("dataset_review_reason", "")
    try:
        response = requests.post(
            f"{API_URL}/datasets/imports/{import_id}/review",
            json={
                "decision": decision,
                "reviewer": reviewer,
                "reason": review_reason,
            },
            timeout=180,
        )
    except requests.RequestException as exc:
        issue_logger.error(
            "Dataset review request failed: %s", type(exc).__name__
        )
        st.session_state.upload_review_notice = {
            "type": "error",
            "message": "Unable to submit the review.",
        }
        return
    if response.ok:
        result = response.json()
        current_pending = st.session_state.get("pending_dataset_imports", [])
        reviewed_items = [
            item for item in current_pending if item.get("id") == import_id
        ]
        remaining = [
            item for item in current_pending if item.get("id") != import_id
        ]
        st.session_state.pending_dataset_imports = remaining
        st.session_state.pop(f"extracted_record_{import_id}", None)
        st.session_state.pop(_edit_state_key(import_id), None)
        st.session_state.pop(_expander_open_key(import_id), None)
        st.session_state.pop(_select_import_key(import_id), None)
        st.session_state.pop("dataset_review_reason", None)
        if len(remaining) <= 1:
            st.session_state.pop("select_all_pending_imports", None)
            for rem in remaining:
                st.session_state.pop(_select_import_key(rem["id"]), None)
        if decision == "reject":
            _remove_rejected_upload_results(reviewed_items)
        if not remaining:
            st.session_state.chat_upload_results = []
            st.session_state.upload_file_nonce = (
                st.session_state.get("upload_file_nonce", 0) + 1
            )
        if decision == "approve":
            _load_existing_categories.clear()
        has_learning_prompt = bool(str(review_reason or "").strip())
        st.session_state.upload_review_notice = {
            "type": "warning" if result.get("warning") else "success",
            "message": result.get("warning")
            or (
                (
                    "Record approved, indexed, and learning prompt applied for future extractions."
                    if has_learning_prompt
                    else "Record approved and indexed."
                )
                if decision == "approve"
                else "Record rejected and uploaded file removed."
            ),
        }
    else:
        try:
            detail = response.json().get("detail")
        except (ValueError, AttributeError):
            detail = None
        st.session_state.upload_review_notice = {
            "type": "error",
            "message": detail or "Unable to review this record.",
        }


def _submit_batch_review(
    import_ids: list[str], decision: str, reviewer: str
) -> None:
    if not import_ids:
        return
    review_reason = st.session_state.get("dataset_review_reason", "")
    try:
        response = requests.post(
            f"{API_URL}/datasets/imports/review-batch",
            json={
                "import_ids": import_ids,
                "decision": decision,
                "reviewer": reviewer,
                "reason": review_reason,
            },
            timeout=180,
        )
    except requests.RequestException as exc:
        issue_logger.error(
            "Dataset batch review request failed: %s", type(exc).__name__
        )
        st.session_state.upload_review_notice = {
            "type": "error",
            "message": "Unable to submit the batch review.",
        }
        return
    if not response.ok:
        try:
            detail = response.json().get("detail")
        except (ValueError, AttributeError):
            detail = None
        st.session_state.upload_review_notice = {
            "type": "error",
            "message": detail or "Unable to review these records.",
        }
        return

    result = response.json()
    results = result.get("results", [])
    succeeded_ids = {item["import_id"] for item in results if item.get("ok")}
    failed_items = [item for item in results if not item.get("ok")]

    current_pending = st.session_state.get("pending_dataset_imports", [])
    reviewed_items = [
        item for item in current_pending if item.get("id") in succeeded_ids
    ]
    remaining = [
        item for item in current_pending if item.get("id") not in succeeded_ids
    ]
    st.session_state.pending_dataset_imports = remaining
    for import_id in succeeded_ids:
        st.session_state.pop(f"extracted_record_{import_id}", None)
        st.session_state.pop(_edit_state_key(import_id), None)
        st.session_state.pop(_expander_open_key(import_id), None)
        st.session_state.pop(_select_import_key(import_id), None)
    st.session_state.pop("dataset_review_reason", None)
    if len(remaining) <= 1:
        st.session_state.pop("select_all_pending_imports", None)
        for rem in remaining:
            st.session_state.pop(_select_import_key(rem["id"]), None)
    if decision == "reject" and succeeded_ids:
        _remove_rejected_upload_results(reviewed_items)
    if not remaining:
        st.session_state.chat_upload_results = []
        st.session_state.upload_file_nonce = (
            st.session_state.get("upload_file_nonce", 0) + 1
        )
    if decision == "approve" and succeeded_ids:
        _load_existing_categories.clear()

    if failed_items:
        reasons = "; ".join(
            item.get("error") or "Review failed." for item in failed_items
        )
        st.session_state.upload_review_notice = {
            "type": "warning" if succeeded_ids else "error",
            "message": (
                f"Processed {len(succeeded_ids)} of {len(results)} records "
                f"({len(failed_items)} failed): {reasons}"
            ),
        }
    elif result.get("warning"):
        st.session_state.upload_review_notice = {
            "type": "warning",
            "message": result["warning"],
        }
    else:
        has_learning_prompt = bool(str(review_reason or "").strip())
        st.session_state.upload_review_notice = {
            "type": "success",
            "message": (
                (
                    f"Approved and indexed {len(succeeded_ids)} record(s) and applied learning prompt for future extractions."
                    if has_learning_prompt
                    else f"Approved and indexed {len(succeeded_ids)} record(s)."
                )
                if decision == "approve"
                else f"Rejected {len(succeeded_ids)} record(s) and removed uploaded file(s)."
            ),
        }


def _build_extracting_status_html(
    filename: str,
    index: int,
    total: int,
    percent: int | None = None,
) -> str:
    safe_name = escape(filename)
    label = (
        f"Extracting ({index}/{total}): {safe_name}"
        if total > 1
        else f"Extracting {safe_name}"
    )
    if percent is None:
        raw_percent = int(round(((index - 1) / total) * 100)) if total > 0 else 0
    else:
        raw_percent = int(percent)
    clamped = max(0, min(100, raw_percent))
    return (
        '<div class="upload-extract-status" role="status" aria-live="polite">'
        f'<span class="upload-extract-label">{label}</span>'
        '<span class="upload-extract-dots" aria-hidden="true">'
        "<span></span><span></span><span></span>"
        "</span>"
        f'<span class="upload-extract-percent">{clamped}%</span>'
        "</div>"
    )


@st.cache_resource
def _extraction_job_store() -> dict[str, dict]:
    return {}


def _is_extraction_active() -> bool:
    return bool(
        st.session_state.get("upload_extraction_in_progress")
        or st.session_state.get("active_extraction_job_id")
    )


def _post_single_upload(
    file_name: str,
    file_bytes: bytes,
    file_type: str,
    upload_category: str,
    session=None,
) -> tuple[dict, bool, str | None]:
    poster = session.post if session is not None else requests.post
    try:
        response = poster(
            f"{API_URL}/datasets/imports",
            files={"file": (file_name, file_bytes, file_type)},
            data={"category": upload_category},
            timeout=900,
        )
    except requests.RequestException as exc:
        issue_logger.error(
            "Dataset upload request failed: %s", type(exc).__name__
        )
        error_msg = (
            "Extraction timed out while processing this document. "
            "Try again or split very large PDFs into smaller parts."
            if isinstance(exc, requests.Timeout)
            else "Unable to reach the dataset import service."
        )
        return {"filename": file_name, "error": error_msg}, False, None

    if response.ok:
        staged = response.json()
        staged_entry = {
            "filename": file_name,
            "record_key": staged.get("record_key", file_name),
            "changes": staged.get("changes", []),
        }
        staged_id = staged.get("id")
        if staged_id:
            staged_entry["import_id"] = staged_id
        return staged_entry, True, staged_id

    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    return (
        {
            "filename": file_name,
            "error": detail or "Dataset extraction failed.",
        },
        False,
        None,
    )


def _cleanup_cancelled_imports(import_ids: list[str], reviewer: str = "") -> int:
    unique_ids = list(dict.fromkeys(i for i in import_ids if i))
    if not unique_ids:
        return 0
    try:
        response = requests.post(
            f"{API_URL}/datasets/imports/review-batch",
            json={
                "import_ids": unique_ids,
                "decision": "reject",
                "reviewer": reviewer or getpass.getuser(),
                "reason": "Extraction cancelled by user",
            },
            timeout=30,
        )
    except requests.RequestException as exc:
        issue_logger.error(
            "Cancelled upload cleanup request failed: %s", type(exc).__name__
        )
        return 0
    if not response.ok:
        issue_logger.error(
            "Cancelled upload cleanup returned HTTP %s", response.status_code
        )
        return 0
    return len(unique_ids)


_PDF_SPLIT_TARGET_RATIO = 0.92


def _split_oversized_pdf_upload(
    file_name: str,
    file_bytes: bytes,
    file_type: str,
    max_bytes: int = MAX_UPLOAD_BYTES,
    cancel_event: threading.Event | None = None,
) -> tuple[list[dict], str | None]:
    """Split PDFs exceeding max_bytes into valid page-range PDF parts."""
    if len(file_bytes) <= max_bytes:
        return [{"name": file_name, "type": file_type, "bytes": file_bytes}], None

    limit_mb = max(1, max_bytes // (1024 * 1024))
    is_pdf = (file_type or "").lower() == "application/pdf" or file_name.lower().endswith(".pdf")
    if not is_pdf:
        return (
            [],
            f"Exceeds the {limit_mb} MB limit. Only PDF files larger than {limit_mb} MB can be split automatically.",
        )

    try:
        from pypdf import PdfReader, PdfWriter

        reader = PdfReader(io.BytesIO(file_bytes))
        total_pages = len(reader.pages)
    except Exception:
        return [], f"Unable to split PDF larger than {limit_mb} MB into parts."

    if total_pages <= 1:
        return (
            [],
            f"Single-page PDF exceeds the {limit_mb} MB limit and cannot be split by page.",
        )

    avg_page_bytes = max(1.0, len(file_bytes) / total_pages)
    est_pages = max(
        1,
        min(
            total_pages - 1,
            int((max_bytes * _PDF_SPLIT_TARGET_RATIO) // avg_page_bytes),
        ),
    )

    def _serialize_range(
        start_idx: int, end_idx: int
    ) -> tuple[list[tuple[int, int, bytes]], str | None]:
        if cancel_event is not None and cancel_event.is_set():
            return [], None
        writer = PdfWriter()
        for page_idx in range(start_idx, end_idx):
            writer.add_page(reader.pages[page_idx])
        buffer = io.BytesIO()
        writer.write(buffer)
        chunk_bytes = buffer.getvalue()
        if len(chunk_bytes) > max_bytes:
            if (end_idx - start_idx) > 1:
                mid = (start_idx + end_idx) // 2
                left, left_err = _serialize_range(start_idx, mid)
                if left_err or (cancel_event is not None and cancel_event.is_set()):
                    return [], left_err
                right, right_err = _serialize_range(mid, end_idx)
                if right_err or (cancel_event is not None and cancel_event.is_set()):
                    return [], right_err
                return left + right, None
            return (
                [],
                f"Page {start_idx + 1} alone exceeds the {limit_mb} MB limit and cannot be split further.",
            )
        return [(start_idx + 1, end_idx, chunk_bytes)], None

    raw_parts: list[tuple[int, int, bytes]] = []
    for start_idx in range(0, total_pages, est_pages):
        end_idx = min(start_idx + est_pages, total_pages)
        range_parts, err = _serialize_range(start_idx, end_idx)
        if cancel_event is not None and cancel_event.is_set():
            return [], None
        if err:
            return [], err
        raw_parts.extend(range_parts)

    path = Path(file_name)
    stem = path.stem or "document"
    suffix = path.suffix or ".pdf"
    total_parts = len(raw_parts)
    if total_parts == 1:
        return [{"name": file_name, "type": "application/pdf", "bytes": raw_parts[0][2]}], None

    parts = [
        {
            "name": f"{stem} (Part {part_idx} of {total_parts}, pp. {start_p}-{end_p}){suffix}",
            "type": "application/pdf",
            "bytes": part_bytes,
        }
        for part_idx, (start_p, end_p, part_bytes) in enumerate(raw_parts, start=1)
    ]
    return parts, None


def _extraction_worker(
    job_id: str,
    file_payloads: list[dict],
    upload_category: str,
    reviewer: str,
) -> None:
    store = _extraction_job_store()
    job = store.get(job_id)
    if not job:
        return
    session = job["session"]
    try:
        expanded_payloads: list[dict] = []
        for payload in file_payloads:
            if job["cancelled"].is_set():
                return
            if len(payload["bytes"]) > MAX_UPLOAD_BYTES:
                with job["lock"]:
                    job["current_filename"] = (
                        f"Splitting {payload['name']} into ≤{MAX_UPLOAD_MB} MB parts"
                    )
            parts, split_error = _split_oversized_pdf_upload(
                payload["name"],
                payload["bytes"],
                payload["type"],
                max_bytes=MAX_UPLOAD_BYTES,
                cancel_event=job["cancelled"],
            )
            if job["cancelled"].is_set():
                return
            if split_error:
                with job["lock"]:
                    job["results"].append(
                        {"filename": payload["name"], "error": split_error}
                    )
                continue
            expanded_payloads.extend(parts)

        total = len(expanded_payloads)
        with job["lock"]:
            job["total"] = max(1, total)
        for index, payload in enumerate(expanded_payloads, start=1):
            if job["cancelled"].is_set():
                break
            start_pct = int(round(((index - 1) / total) * 100)) if total > 0 else 0
            end_pct = int(round((index / total) * 100)) if total > 0 else 100
            with job["lock"]:
                job["current_index"] = index
                job["current_filename"] = payload["name"]
                job["current_size"] = len(payload["bytes"])
                job["current_started_at"] = time.monotonic()
                job["last_pct"] = start_pct
            entry, ok, staged_id = _post_single_upload(
                payload["name"],
                payload["bytes"],
                payload["type"],
                upload_category,
                session=session,
            )
            if job["cancelled"].is_set():
                if staged_id:
                    _cleanup_cancelled_imports([staged_id], reviewer)
                break
            with job["lock"]:
                job["results"].append(entry)
                if staged_id:
                    job["staged_import_ids"].append(staged_id)
                if ok:
                    job["succeeded"] = True
                job["last_pct"] = end_pct
    finally:
        try:
            session.close()
        except Exception:
            pass
        if job["cancelled"].is_set():
            with job["lock"]:
                leftover_ids = list(job["staged_import_ids"])
                job["staged_import_ids"].clear()
            if leftover_ids:
                _cleanup_cancelled_imports(leftover_ids, reviewer)
        job["complete"].set()
        if job["cancelled"].is_set():
            store.pop(job_id, None)


def _start_extraction_job(uploaded_files: list, upload_category: str) -> str:
    file_payloads = [
        {
            "name": uploaded_file.name,
            "type": uploaded_file.type or "application/octet-stream",
            "bytes": uploaded_file.getvalue(),
        }
        for uploaded_file in uploaded_files
    ]
    job_id = uuid.uuid4().hex
    reviewer = getpass.getuser()
    first = file_payloads[0] if file_payloads else {"name": "", "bytes": b""}
    job = {
        "lock": threading.Lock(),
        "cancelled": threading.Event(),
        "complete": threading.Event(),
        "session": requests.Session(),
        "total": len(file_payloads),
        "current_index": 1,
        "current_filename": first["name"],
        "current_size": len(first["bytes"]),
        "current_started_at": time.monotonic(),
        "last_pct": 0,
        "results": [],
        "staged_import_ids": [],
        "succeeded": False,
    }
    _extraction_job_store()[job_id] = job
    st.session_state["active_extraction_job_id"] = job_id
    st.session_state["upload_extraction_in_progress"] = True
    st.session_state.pop("confirm_cancel_extraction", None)
    st.session_state.latest_upload_category = upload_category
    threading.Thread(
        target=_extraction_worker,
        args=(job_id, file_payloads, upload_category, reviewer),
        daemon=True,
    ).start()
    return job_id


def _finish_extraction_job(job_id: str, upload_category: str = "") -> None:
    job = _extraction_job_store().pop(job_id, None)
    st.session_state.pop("active_extraction_job_id", None)
    st.session_state.pop("confirm_cancel_extraction", None)
    st.session_state["upload_extraction_in_progress"] = False
    if not job or job["cancelled"].is_set():
        return
    with job["lock"]:
        results = list(job["results"])
        succeeded = bool(job["succeeded"])
    st.session_state.chat_upload_results = results
    if succeeded:
        if upload_category:
            st.session_state.latest_upload_category = upload_category
        _load_existing_categories.clear()
        st.session_state.upload_file_nonce = (
            st.session_state.get("upload_file_nonce", 0) + 1
        )
        _load_pending_imports()


def _request_cancel_extraction() -> None:
    st.session_state["confirm_cancel_extraction"] = True


def _dismiss_cancel_extraction() -> None:
    st.session_state["confirm_cancel_extraction"] = False


def _cancel_extraction() -> None:
    job_id = st.session_state.pop("active_extraction_job_id", None)
    st.session_state.pop("confirm_cancel_extraction", None)
    st.session_state["upload_extraction_in_progress"] = False
    store = _extraction_job_store()
    job = store.get(job_id) if job_id else None
    if job is not None:
        job["cancelled"].set()
        try:
            job["session"].close()
        except Exception:
            pass
        with job["lock"]:
            staged_ids = list(job["staged_import_ids"])
            job["staged_import_ids"].clear()
        if staged_ids:
            _cleanup_cancelled_imports(staged_ids, getpass.getuser())
        if job["complete"].is_set():
            store.pop(job_id, None)
    st.session_state.chat_upload_results = []
    st.session_state.upload_file_nonce = (
        st.session_state.get("upload_file_nonce", 0) + 1
    )
    _load_pending_imports()
    st.session_state.upload_review_notice = {
        "type": "warning",
        "message": "Extraction cancelled and uploaded files removed.",
    }


@st.fragment(run_every=0.2)
def _render_extraction_progress() -> None:
    job_id = st.session_state.get("active_extraction_job_id")
    if not job_id:
        st.session_state["upload_extraction_in_progress"] = False
        st.rerun(scope="app")
        return
    job = _extraction_job_store().get(job_id)
    if not job:
        st.session_state.pop("active_extraction_job_id", None)
        st.session_state["upload_extraction_in_progress"] = False
        st.rerun(scope="app")
        return
    if job["complete"].is_set():
        _finish_extraction_job(
            job_id, st.session_state.get("upload_category", "")
        )
        st.rerun(scope="app")
        return
    with job["lock"]:
        total = max(1, int(job["total"]))
        index = max(1, min(total, int(job["current_index"])))
        filename = str(job["current_filename"])
        size_bytes = int(job["current_size"])
        started_at = float(job["current_started_at"])
        last_pct = int(job["last_pct"])
    start_pct = ((index - 1) / total) * 100.0
    end_pct = (index / total) * 100.0
    tau = max(12.0, min(180.0, size_bytes / (150 * 1024)))
    in_flight = min(0.95, 1.0 - math.exp(-(time.monotonic() - started_at) / tau))
    computed_pct = min(
        99, int(round(start_pct + (end_pct - start_pct) * in_flight))
    )
    pct = max(last_pct, computed_pct)
    with job["lock"]:
        if pct > job["last_pct"]:
            job["last_pct"] = pct
    with st.container(key="upload_extract_inline_row"):
        st.markdown(
            _build_extracting_status_html(filename, index, total, pct),
            unsafe_allow_html=True,
        )
        if not st.session_state.get("confirm_cancel_extraction"):
            st.button(
                "Cancel",
                key="cancel_dataset_extraction",
                type="secondary",
                help="Cancel extraction and remove uploaded files",
                on_click=_request_cancel_extraction,
            )
    if st.session_state.get("confirm_cancel_extraction"):
        with st.container(key="upload_extract_cancel_confirm_row"):
            st.markdown(
                '<span class="upload-cancel-confirm-text">Cancel extraction?</span>',
                unsafe_allow_html=True,
            )
            st.button(
                "Yes, cancel",
                key="confirm_cancel_dataset_extraction",
                type="secondary",
                help="Confirm cancelling extraction and removing uploaded files",
                on_click=_cancel_extraction,
            )
            st.button(
                "Keep",
                key="dismiss_cancel_dataset_extraction",
                type="secondary",
                help="Keep extracting",
                on_click=_dismiss_cancel_extraction,
            )


def _extract_uploaded_files(
    uploaded_files: list,
    upload_category: str,
    status_slot,
) -> list[dict]:
    results: list[dict] = []
    total = len(uploaded_files)
    succeeded = False
    with status_slot.container():
        status_text = st.empty()
        for index, uploaded_file in enumerate(uploaded_files, start=1):
            start_pct = ((index - 1) / total) * 100 if total > 0 else 0.0
            end_pct = (index / total) * 100 if total > 0 else 100.0
            last_pct = int(round(start_pct))
            status_text.markdown(
                _build_extracting_status_html(
                    uploaded_file.name, index, total, last_pct
                ),
                unsafe_allow_html=True,
            )
            file_bytes = uploaded_file.getvalue()
            file_type = uploaded_file.type or "application/octet-stream"
            file_name = uploaded_file.name
            outcome: dict = {}

            def _post_upload() -> None:
                outcome["result"] = _post_single_upload(
                    file_name, file_bytes, file_type, upload_category
                )

            worker = threading.Thread(target=_post_upload, daemon=True)
            started_at = time.monotonic()
            worker.start()
            tau = max(12.0, min(180.0, len(file_bytes) / (150 * 1024)))
            while worker.is_alive():
                worker.join(timeout=0.2)
                if not worker.is_alive():
                    break
                in_flight = min(
                    0.95, 1.0 - math.exp(-(time.monotonic() - started_at) / tau)
                )
                pct = min(
                    99,
                    int(round(start_pct + (end_pct - start_pct) * in_flight)),
                )
                if pct > last_pct:
                    last_pct = pct
                    status_text.markdown(
                        _build_extracting_status_html(
                            file_name, index, total, pct
                        ),
                        unsafe_allow_html=True,
                    )

            entry, ok, _staged_id = outcome["result"]
            if ok:
                succeeded = True
            results.append(entry)
            final_pct = int(round(end_pct))
            status_text.markdown(
                _build_extracting_status_html(
                    file_name, index, total, final_pct
                ),
                unsafe_allow_html=True,
            )
        status_text.empty()

    st.session_state.chat_upload_results = results
    if succeeded:
        st.session_state.latest_upload_category = upload_category
        _load_existing_categories.clear()
        st.session_state.upload_file_nonce = (
            st.session_state.get("upload_file_nonce", 0) + 1
        )
        _load_pending_imports()
    return results


def _start_extraction() -> None:
    st.session_state["upload_extraction_in_progress"] = True


def _render_staging_form():
    with st.container(key="upload_staging_section"):
        existing_categories = _load_existing_categories()
        latest_category = st.session_state.get("latest_upload_category")
        current_category = st.session_state.get("upload_category")
        category_options: list[str] = []
        for candidate in [
            latest_category,
            *existing_categories,
            current_category,
        ]:
            if isinstance(candidate, str):
                cleaned = candidate.strip()
                if cleaned and cleaned not in category_options:
                    category_options.append(cleaned)
        if not category_options:
            category_options.append("upload")
        default_category = (
            latest_category
            or (existing_categories[0] if existing_categories else "upload")
        )
        default_index = (
            category_options.index(default_category)
            if default_category in category_options
            else 0
        )
        upload_category = (
            st.selectbox(
                "Category",
                options=category_options,
                index=default_index,
                key="upload_category",
                placeholder="Select or type a category",
                help=(
                    "Search an existing category or type a new one "
                    "(letters, digits, underscores, and hyphens only)."
                ),
                accept_new_options=True,
            )
            or ""
        ).strip()
        file_nonce = st.session_state.get("upload_file_nonce", 0)
        is_job_running = bool(st.session_state.get("active_extraction_job_id"))
        uploaded_files = (
            st.file_uploader(
                "Upload sources for the new knowledge",
                type=["png", "jpg", "jpeg", "pdf", "txt", "csv", "md"],
                accept_multiple_files=True,
                disabled=is_job_running,
                help=(
                    f"PDFs larger than {MAX_UPLOAD_MB} MB are automatically split "
                    f"into ≤{MAX_UPLOAD_MB} MB page-range parts before extraction."
                ),
                key=f"dataset_upload_file_{file_nonce}",
            )
            or []
        )
        extract_label = (
            f"Extract ({len(uploaded_files)})"
            if len(uploaded_files) > 1
            else "Extract"
        )
        is_extracting = _is_extraction_active()
        with st.container(key="upload_primary_actions"):
            extract_clicked = st.button(
                extract_label,
                disabled=(
                    is_extracting or not uploaded_files or not upload_category
                ),
                use_container_width=True,
                key="stage_dataset_upload",
                on_click=_start_extraction,
            )
            refresh_clicked = st.button(
                "Refresh",
                disabled=is_extracting,
                use_container_width=True,
                key="refresh_pending_reviews",
            )
        status_slot = st.empty()
    return (
        extract_clicked or is_extracting,
        refresh_clicked,
        uploaded_files,
        upload_category,
        status_slot,
    )


_MAX_EDIT_HISTORY = 50


def _edit_state_key(import_id: str) -> str:
    return f"extracted_edit_state_{import_id}"


def _expander_open_key(import_id: str) -> str:
    return f"extracted_record_open_{import_id}"


def _select_import_key(import_id: str) -> str:
    return f"select_import_{import_id}"


def _toggle_select_all_imports(import_ids: list[str]) -> None:
    checked = bool(st.session_state.get("select_all_pending_imports", True))
    for item_id in import_ids:
        st.session_state[_select_import_key(item_id)] = checked


def _normalize_extracted_dict(
    extracted: dict, fallback_record_key: str = ""
) -> dict:
    raw = copy.deepcopy(extracted or {})
    effective_raw = raw.get("effective_date")
    effective_date = (
        str(effective_raw).strip() if effective_raw not in (None, "") else None
    )
    sections: list[dict[str, str]] = []
    for section in raw.get("sections") or []:
        if isinstance(section, dict):
            sections.append(
                {
                    "heading": str(section.get("heading") or ""),
                    "content": str(section.get("content") or ""),
                }
            )
    qa_pairs: list[dict[str, str]] = []
    for pair in raw.get("qa_pairs") or []:
        if isinstance(pair, dict):
            qa_pairs.append(
                {
                    "question": str(pair.get("question") or ""),
                    "answer": str(pair.get("answer") or ""),
                }
            )
    return {
        "record_key": str(raw.get("record_key") or fallback_record_key or ""),
        "title": str(raw.get("title") or ""),
        "category": str(raw.get("category") or ""),
        "effective_date": effective_date,
        "summary": str(raw.get("summary") or ""),
        "sections": sections,
        "qa_pairs": qa_pairs,
    }


def _enter_edit_mode(
    import_id: str, extracted: dict, fallback_record_key: str = ""
) -> None:
    snapshot = _normalize_extracted_dict(extracted, fallback_record_key)
    st.session_state[_expander_open_key(import_id)] = True
    st.session_state[_edit_state_key(import_id)] = {
        "editing": True,
        "history": [snapshot],
        "index": 0,
        "version": 0,
        "error": None,
    }


def _snapshot_from_widgets(
    import_id: str, base_snapshot: dict, version: int
) -> dict:
    prefix = f"edit_{import_id}_v{version}"

    def _read(suffix: str, fallback: str) -> str:
        key = f"{prefix}_{suffix}"
        if key in st.session_state:
            return str(st.session_state[key] or "")
        return fallback

    effective_raw = _read(
        "effective_date", base_snapshot.get("effective_date") or ""
    ).strip()
    sections = [
        {
            "heading": _read(f"sec_h_{i}", section.get("heading", "")),
            "content": _read(f"sec_c_{i}", section.get("content", "")),
        }
        for i, section in enumerate(base_snapshot.get("sections", []))
    ]
    qa_pairs = [
        {
            "question": _read(f"qa_q_{i}", pair.get("question", "")),
            "answer": _read(f"qa_a_{i}", pair.get("answer", "")),
        }
        for i, pair in enumerate(base_snapshot.get("qa_pairs", []))
    ]
    return {
        "record_key": _read("record_key", base_snapshot.get("record_key", "")),
        "title": _read("title", base_snapshot.get("title", "")),
        "category": _read("category", base_snapshot.get("category", "")),
        "effective_date": effective_raw or None,
        "summary": _read("summary", base_snapshot.get("summary", "")),
        "sections": sections,
        "qa_pairs": qa_pairs,
    }


def _record_edit_snapshot(import_id: str) -> None:
    state = st.session_state.get(_edit_state_key(import_id))
    if not state or not state.get("editing"):
        return
    index = state["index"]
    current = state["history"][index]
    snapshot = _snapshot_from_widgets(import_id, current, state["version"])
    if snapshot != current:
        history = state["history"][: index + 1]
        history.append(snapshot)
        if len(history) > _MAX_EDIT_HISTORY:
            history = history[-_MAX_EDIT_HISTORY:]
        state["history"] = history
        state["index"] = len(history) - 1
        state["error"] = None


def _undo_edit(import_id: str) -> None:
    state = st.session_state.get(_edit_state_key(import_id))
    if not state or not state.get("editing"):
        return
    _record_edit_snapshot(import_id)
    if state["index"] > 0:
        state["index"] -= 1
        state["version"] += 1
        state["error"] = None


def _redo_edit(import_id: str) -> None:
    state = st.session_state.get(_edit_state_key(import_id))
    if not state or not state.get("editing"):
        return
    if state["index"] < len(state["history"]) - 1:
        state["index"] += 1
        state["version"] += 1
        state["error"] = None


def _cancel_edit(import_id: str) -> None:
    st.session_state[_expander_open_key(import_id)] = True
    st.session_state.pop(_edit_state_key(import_id), None)


def _save_extracted_edit(import_id: str, reviewer: str) -> None:
    state = st.session_state.get(_edit_state_key(import_id))
    if not state or not state.get("editing"):
        return
    _record_edit_snapshot(import_id)
    draft = state["history"][state["index"]]
    title = draft.get("title", "").strip()
    record_key = draft.get("record_key", "").strip()
    category = draft.get("category", "").strip()
    if not title or not record_key or not category:
        state["error"] = "Title, Record, and Category are required."
        return
    cleaned_sections = [
        {
            "heading": s.get("heading", "").strip(),
            "content": s.get("content", "").strip(),
        }
        for s in draft.get("sections", [])
        if s.get("heading", "").strip() or s.get("content", "").strip()
    ]
    if not cleaned_sections or any(
        not s["heading"] or not s["content"] for s in cleaned_sections
    ):
        state["error"] = (
            "At least one section with both a heading and content is required."
        )
        return
    cleaned_qa = [
        {
            "question": q.get("question", "").strip(),
            "answer": q.get("answer", "").strip(),
        }
        for q in draft.get("qa_pairs", [])
        if q.get("question", "").strip()
    ]
    effective_date = (draft.get("effective_date") or "").strip() or None
    payload = {
        "record_key": record_key,
        "title": title,
        "category": category,
        "effective_date": effective_date,
        "summary": draft.get("summary", "").strip(),
        "sections": cleaned_sections,
        "qa_pairs": cleaned_qa,
    }
    try:
        response = requests.put(
            f"{API_URL}/datasets/imports/{import_id}",
            json={"extracted": payload, "editor": reviewer},
            timeout=60,
        )
    except requests.RequestException as exc:
        issue_logger.error(
            "Dataset edit request failed: %s", type(exc).__name__
        )
        state["error"] = "Unable to save the edited record."
        return
    if not response.ok:
        try:
            detail = response.json().get("detail")
        except (ValueError, AttributeError):
            detail = None
        state["error"] = detail or "Unable to save the edited record."
        return

    updated_import = response.json()
    st.session_state["pending_dataset_imports"] = [
        updated_import if item.get("id") == import_id else item
        for item in st.session_state.get("pending_dataset_imports", [])
    ]
    st.session_state[_expander_open_key(import_id)] = True
    st.session_state.pop(_edit_state_key(import_id), None)
    st.session_state["upload_review_notice"] = {
        "type": "success",
        "message": "Extracted record updated.",
    }


def _render_extracted_record_details(selected: dict, reviewer: str = "") -> None:
    import_id = selected["id"]
    extracted = selected["extracted"]
    edit_state = st.session_state.get(_edit_state_key(import_id))
    is_editing = bool(edit_state and edit_state.get("editing"))
    active_reviewer = reviewer or getpass.getuser()

    with st.container(key=f"extracted_edit_toolbar_{import_id}"):
        if not is_editing:
            st.button(
                "Edit",
                key=f"edit_extracted_{import_id}",
                help="Edit extracted content",
                on_click=_enter_edit_mode,
                args=(import_id, extracted, selected.get("record_key", "")),
            )
        else:
            st.markdown(
                '<span class="extracted-edit-mode-marker" aria-hidden="true"></span>',
                unsafe_allow_html=True,
            )
            st.button(
                "↶",
                key=f"undo_extracted_{import_id}",
                help="Undo",
                disabled=edit_state["index"] <= 0,
                on_click=_undo_edit,
                args=(import_id,),
            )
            st.button(
                "↷",
                key=f"redo_extracted_{import_id}",
                help="Redo",
                disabled=edit_state["index"] >= len(edit_state["history"]) - 1,
                on_click=_redo_edit,
                args=(import_id,),
            )
            st.button(
                "Cancel",
                key=f"cancel_extracted_{import_id}",
                help="Cancel editing",
                on_click=_cancel_edit,
                args=(import_id,),
            )
            st.button(
                "Save",
                key=f"save_extracted_{import_id}",
                help="Save changes",
                on_click=_save_extracted_edit,
                args=(import_id, active_reviewer),
            )

    if selected.get("filename"):
        file_url = f"{API_URL}/datasets/imports/{import_id}/file"
        st.link_button(
            f"Original file ({selected['filename']})", file_url
        )

    if is_editing:
        if edit_state.get("error"):
            st.error(edit_state["error"])
        draft = edit_state["history"][edit_state["index"]]
        version = edit_state["version"]
        prefix = f"edit_{import_id}_v{version}"
        st.text_input(
            "Title",
            value=draft.get("title", ""),
            key=f"{prefix}_title",
            on_change=_record_edit_snapshot,
            args=(import_id,),
        )
        st.text_input(
            "Record",
            value=draft.get("record_key", ""),
            key=f"{prefix}_record_key",
            on_change=_record_edit_snapshot,
            args=(import_id,),
        )
        st.text_input(
            "Category",
            value=draft.get("category", ""),
            key=f"{prefix}_category",
            on_change=_record_edit_snapshot,
            args=(import_id,),
        )
        st.text_input(
            "Effective date",
            value=draft.get("effective_date") or "",
            key=f"{prefix}_effective_date",
            on_change=_record_edit_snapshot,
            args=(import_id,),
        )
        st.text_area(
            "Summary",
            value=draft.get("summary", ""),
            height=90,
            key=f"{prefix}_summary",
            on_change=_record_edit_snapshot,
            args=(import_id,),
        )
        for index, section in enumerate(draft.get("sections", [])):
            st.text_input(
                f"Section {index + 1} heading",
                value=section.get("heading", ""),
                key=f"{prefix}_sec_h_{index}",
                on_change=_record_edit_snapshot,
                args=(import_id,),
            )
            st.text_area(
                f"Section {index + 1} content",
                value=section.get("content", ""),
                height=140,
                key=f"{prefix}_sec_c_{index}",
                on_change=_record_edit_snapshot,
                args=(import_id,),
            )
        if draft.get("qa_pairs"):
            st.markdown("**Questions and answers**")
            for index, pair in enumerate(draft.get("qa_pairs", [])):
                st.text_input(
                    f"Question {index + 1}",
                    value=pair.get("question", ""),
                    key=f"{prefix}_qa_q_{index}",
                    on_change=_record_edit_snapshot,
                    args=(import_id,),
                )
                st.text_area(
                    f"Answer {index + 1}",
                    value=pair.get("answer", ""),
                    height=90,
                    key=f"{prefix}_qa_a_{index}",
                    on_change=_record_edit_snapshot,
                    args=(import_id,),
                )
        return

    record_name = selected.get("record_key") or extracted.get("record_key", "")
    changes = selected.get("changes") or []
    if selected.get("current"):
        if changes:
            st.warning(
                f'Will replace existing approved record "{record_name}" '
                f"({len(changes)} field change(s)) on approval."
            )
            st.markdown("**Changes (old → new)**")
            for change in changes:
                field = str(change.get("field") or "")
                before = _preview_change_value(change.get("before"))
                after = _preview_change_value(change.get("after"))
                st.markdown(f"- **{field}:** `{before}` → `{after}`")
        else:
            st.warning(
                f'Matches existing approved record "{record_name}" '
                "with no content differences."
            )

    st.markdown(f"**Title:** {extracted.get('title', '')}")
    if record_name:
        st.markdown(f"**Record:** {record_name}")
    st.markdown(f"**Category:** {extracted.get('category', '')}")
    if extracted.get("effective_date"):
        st.markdown(f"**Effective date:** {extracted['effective_date']}")
    if extracted.get("summary"):
        st.markdown(f"**Summary:** {extracted['summary']}")
    for section in extracted.get("sections", []):
        st.markdown(f"**{section.get('heading', 'Section')}**")
        st.write(section.get("content", ""))
    if extracted.get("qa_pairs"):
        st.markdown("**Questions and answers**")
        for index, pair in enumerate(extracted["qa_pairs"], start=1):
            question = (pair.get("question") or "").strip()
            answer_lines = [
                line.strip()
                for line in (pair.get("answer") or "").splitlines()
                if line.strip()
            ]
            suffix = "  \n" + "  \n".join(answer_lines) if answer_lines else ""
            st.markdown(f"**Question {index}:** {question}{suffix}")


def _preview_change_value(value, limit: int = 160) -> str:
    if value is None or value == "" or value == []:
        return "(empty)"
    text = str(value).replace("\n", " ").strip()
    if len(text) > limit:
        return f"{text[:limit].rstrip()}…"
    return text


_LEARNING_PROMPT_LABEL = "Learning prompt for future extractions (optional)"


def _render_review_queue(review_slot) -> None:
    pending_imports = st.session_state.get("pending_dataset_imports", [])
    if not pending_imports:
        review_slot.caption("No pending integrations.")
        return

    ordered_imports = sorted(
        pending_imports,
        key=lambda item: item.get("created_at", ""),
        reverse=True,
    )
    reviewer = getpass.getuser()
    if len(ordered_imports) == 1:
        selected = ordered_imports[0]
        is_editing = bool(
            (st.session_state.get(_edit_state_key(selected["id"])) or {}).get(
                "editing"
            )
        )
        expander_label = (
            "Extracted record (replaces existing)"
            if selected.get("current")
            else "Extracted record"
        )
        with review_slot.container(key=f"upload_review_card_{selected['id']}"):
            with st.expander(
                expander_label,
                expanded=is_editing
                or bool(
                    st.session_state.get(_expander_open_key(selected["id"]), False)
                ),
                key=f"extracted_record_{selected['id']}",
            ):
                _render_extracted_record_details(selected, reviewer)
            st.caption(f"Reviewing as **{reviewer}**")
            st.text_area(
                _LEARNING_PROMPT_LABEL,
                placeholder=(
                    "e.g., Learn this standard, Apply this template, "
                    "Learn and Apply this template..."
                ),
                help=(
                    "Optional instruction saved when approving so future OCR "
                    "extractions in this category learn and apply this standard "
                    "or template."
                ),
                key="dataset_review_reason",
                height=70,
            )
            with st.container(key=f"upload_review_actions_{selected['id']}"):
                st.button(
                    "Approve",
                    type="primary",
                    disabled=is_editing,
                    use_container_width=True,
                    key=f"approve_import_{selected['id']}",
                    on_click=_submit_review,
                    args=(selected["id"], "approve", reviewer),
                )
                st.button(
                    "Reject",
                    use_container_width=True,
                    key=f"reject_import_{selected['id']}",
                    on_click=_submit_review,
                    args=(selected["id"], "reject", reviewer),
                )
        return

    import_ids = [item["id"] for item in ordered_imports]
    for item_id in import_ids:
        st.session_state.setdefault(_select_import_key(item_id), True)
    selected_ids = [
        item_id
        for item_id in import_ids
        if bool(st.session_state.get(_select_import_key(item_id), True))
    ]
    all_selected = len(selected_ids) == len(import_ids)
    st.session_state["select_all_pending_imports"] = all_selected
    selected_editing = any(
        (st.session_state.get(_edit_state_key(item_id)) or {}).get("editing")
        for item_id in selected_ids
    )
    with review_slot.container(key="upload_review_queue"):
        st.caption(
            f"{len(ordered_imports)} pending integrations · Reviewing as **{reviewer}**"
        )
        st.text_area(
            _LEARNING_PROMPT_LABEL,
            placeholder=(
                "e.g., Learn this standard, Apply this template, "
                "Learn and Apply this template..."
            ),
            help=(
                "Optional instruction saved when approving so future OCR "
                "extractions in this category learn and apply this standard "
                "or template."
            ),
            key="dataset_review_reason",
            height=70,
        )
        with st.container(key="upload_review_select_bar"):
            st.checkbox(
                f"Select all ({len(selected_ids)}/{len(ordered_imports)} selected)",
                key="select_all_pending_imports",
                on_change=_toggle_select_all_imports,
                args=(import_ids,),
            )
        with st.container(key="upload_review_actions_batch"):
            st.button(
                f"Approve ({len(selected_ids)})",
                type="primary",
                disabled=(not selected_ids or selected_editing),
                use_container_width=True,
                key="approve_all_imports",
                on_click=_submit_batch_review,
                args=(selected_ids, "approve", reviewer),
            )
            st.button(
                f"Reject ({len(selected_ids)})",
                disabled=not selected_ids,
                use_container_width=True,
                key="reject_all_imports",
                on_click=_submit_batch_review,
                args=(selected_ids, "reject", reviewer),
            )
        for item in ordered_imports:
            item_editing = bool(
                (st.session_state.get(_edit_state_key(item["id"])) or {}).get(
                    "editing"
                )
            )
            with st.container(key=f"upload_review_card_{item['id']}"):
                label = (
                    item.get("filename")
                    or item.get("record_key")
                    or item["extracted"].get("title")
                    or item["id"]
                )
                item_label = (
                    f"Extracted record — {label} — replaces existing"
                    if item.get("current")
                    else f"Extracted record — {label}"
                )
                st.checkbox(
                    f"Select {label}",
                    key=_select_import_key(item["id"]),
                    label_visibility="collapsed",
                )
                with st.expander(
                    item_label,
                    expanded=item_editing
                    or bool(
                        st.session_state.get(_expander_open_key(item["id"]), False)
                    ),
                    key=f"extracted_record_{item['id']}",
                ):
                    _render_extracted_record_details(item, reviewer)


def render_upload_popup() -> None:
    with st.container(key="knowledge_upload_drawer"):
        st.markdown(
            '<div class="knowledge-upload-drawer-heading">'
            "<span>Upload Document</span>"
            "</div>",
            unsafe_allow_html=True,
        )
        is_extracting = _is_extraction_active()
        if st.button(
            "×",
            key="close_knowledge_upload_drawer",
            help="Close knowledge uploads",
            type="secondary",
            disabled=is_extracting,
        ):
            if st.session_state.get("active_extraction_job_id"):
                _cancel_extraction()
            st.session_state.pop("confirm_cancel_extraction", None)
            st.session_state["upload_extraction_in_progress"] = False
            st.session_state.upload_file_nonce = (
                st.session_state.get("upload_file_nonce", 0) + 1
            )
            st.session_state.knowledge_upload_open = False
            st.rerun()
        notice_slot = st.empty()
        if "pending_dataset_imports" not in st.session_state:
            _load_pending_imports()
        notice = st.session_state.pop("upload_review_notice", None)
        staged_results = st.session_state.get("chat_upload_results", [])
        staged_errors = [item for item in staged_results if item.get("error")]
        if notice or staged_errors:
            with notice_slot.container(key="upload_drawer_notice"):
                if notice:
                    if notice["type"] == "error":
                        st.error(notice["message"])
                    elif notice["type"] == "warning":
                        st.warning(notice["message"])
                    else:
                        st.success(notice["message"])
                for item in staged_errors:
                    st.error(f"{item['filename']}: {item['error']}")
        else:
            notice_slot.markdown(
                '<div class="knowledge-upload-drawer-subtitle">'
                "Only approved documents integrate into the records."
                "</div>",
                unsafe_allow_html=True,
            )
        (
            extract_clicked,
            refresh_clicked,
            uploaded_files,
            upload_category,
            status_slot,
        ) = _render_staging_form()
        review_slot = st.empty()
        if refresh_clicked:
            _load_existing_categories.clear()
            st.session_state.chat_upload_results = []
            with status_slot:
                _load_pending_imports()
        active_job_id = st.session_state.get("active_extraction_job_id")
        if extract_clicked and not active_job_id:
            if uploaded_files and upload_category:
                review_slot.empty()
                try:
                    active_job_id = _start_extraction_job(
                        uploaded_files, upload_category
                    )
                except Exception:
                    st.session_state.pop("active_extraction_job_id", None)
                    st.session_state["upload_extraction_in_progress"] = False
                    raise
                job = _extraction_job_store().get(active_job_id)
                if job is not None:
                    job["complete"].wait(0.05)
                if job is None or job["complete"].is_set():
                    _finish_extraction_job(active_job_id, upload_category)
                    st.rerun()
                with status_slot.container():
                    _render_extraction_progress()
                return
            st.session_state["upload_extraction_in_progress"] = False
            st.rerun()
        elif active_job_id:
            review_slot.empty()
            with status_slot.container():
                _render_extraction_progress()
            return
        _render_review_queue(review_slot)


def render_upload_surfaces() -> None:
    with st.container(key="open_upload_popup"):
        if st.button(
            "+",
            key="open_upload_panel_action",
        ):
            next_open = not st.session_state.get(
                "knowledge_upload_open", False
            )
            st.session_state.knowledge_upload_open = next_open
            if next_open:
                st.session_state.specialist_menu_open = False
            st.rerun()
    if st.session_state.get("knowledge_upload_open", False):
        render_upload_popup()
