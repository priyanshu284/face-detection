"""Detection history, feedback, and summary statistics endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request

from app.schemas.detection import (
    FeedbackRequest,
    HistoryItem,
    HistoryListResponse,
    StatsResponse,
)

router = APIRouter(prefix="/api", tags=["history"])


@router.get("/history", response_model=HistoryListResponse)
def list_history(
    request: Request,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=12, ge=1, le=50),
    verdict: str | None = Query(default=None),
    search: str | None = Query(default=None),
) -> HistoryListResponse:
    repository = request.app.state.repository
    items, total = repository.list_items(
        page=page,
        page_size=page_size,
        verdict=verdict,
        search=search,
    )
    return HistoryListResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        storage_backend=repository.backend,
    )


@router.get("/history/{record_id}", response_model=HistoryItem)
def get_history_item(request: Request, record_id: str) -> HistoryItem:
    item = request.app.state.repository.get_by_id(record_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Detection record not found.")
    return item


@router.patch("/history/{record_id}/feedback", response_model=HistoryItem)
def update_feedback(
    request: Request, record_id: str, payload: FeedbackRequest
) -> HistoryItem:
    updated = request.app.state.repository.update_feedback(record_id, payload.feedback)
    if updated is None:
        raise HTTPException(status_code=404, detail="Detection record not found.")
    return updated


@router.delete("/history/{record_id}")
def delete_history_item(request: Request, record_id: str) -> dict[str, bool]:
    deleted = request.app.state.repository.delete_one(record_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Detection record not found.")
    return {"deleted": True}


@router.delete("/history")
def clear_history(request: Request) -> dict[str, int]:
    deleted_count = request.app.state.repository.clear_all()
    return {"deleted_count": deleted_count}


@router.get("/stats", response_model=StatsResponse)
def get_stats(request: Request) -> StatsResponse:
    detector = request.app.state.detector
    return request.app.state.repository.get_stats(model_mode=detector.inference_mode)
