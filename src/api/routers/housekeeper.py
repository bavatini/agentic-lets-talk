"""Housekeeper audit and retention API routes."""

from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.housekeeper.parser import ALLOWED_SCOPES as HOUSEKEEPER_SCOPES

router = APIRouter()


class HousekeeperCleanRequest(BaseModel):
    scope: str = Field(default="all")
    category: Optional[str] = None
    limit: Optional[int] = Field(default=None, ge=1, le=500)
    older_than_days: Optional[float] = Field(default=None, gt=0)
    keep_latest: Optional[int] = Field(default=None, ge=0, le=500)
    dry_run: bool = True
    compact: bool = True
    actor: str = Field(default="api", min_length=1, max_length=120)
    reason: str = Field(default="", max_length=500)


@router.get("/housekeeper/audit", summary="Audit oldest local data and records")
def housekeeper_audit(
    scope: str = "all",
    category: Optional[str] = None,
    limit: Optional[int] = None,
    older_than_days: Optional[float] = None,
    before: Optional[str] = None,
    keep_latest: Optional[int] = None,
):
    from src.api import conn

    if scope not in HOUSEKEEPER_SCOPES:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid scope. Must be one of: {', '.join(sorted(HOUSEKEEPER_SCOPES))}.",
        )
    if limit is not None and not (1 <= limit <= 500):
        raise HTTPException(status_code=422, detail="limit must be between 1 and 500.")
    if older_than_days is not None and older_than_days <= 0:
        raise HTTPException(status_code=422, detail="older_than_days must be greater than 0.")
    if keep_latest is not None and not (0 <= keep_latest <= 500):
        raise HTTPException(status_code=422, detail="keep_latest must be between 0 and 500.")
    older_than_hours = older_than_days * 24.0 if older_than_days is not None else None
    return conn.get_engine().housekeeper.audit(
        scope=scope,
        category=category,
        limit=limit,
        older_than_hours=older_than_hours,
        before=before,
        keep_latest=keep_latest,
    )


@router.post("/housekeeper/clean", summary="Dry-run or clean oldest local data and records")
def housekeeper_clean(req: HousekeeperCleanRequest):
    from src.api import conn

    if req.scope not in HOUSEKEEPER_SCOPES:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid scope. Must be one of: {', '.join(sorted(HOUSEKEEPER_SCOPES))}.",
        )
    older_than_hours = req.older_than_days * 24.0 if req.older_than_days is not None else None
    return conn.get_engine().housekeeper.clean(
        scope=req.scope,
        category=req.category,
        limit=req.limit,
        older_than_hours=older_than_hours,
        keep_latest=req.keep_latest,
        dry_run=req.dry_run,
        actor=req.actor,
        reason=req.reason,
        compact=req.compact,
    )
