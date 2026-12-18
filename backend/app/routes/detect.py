"""Detection and health check endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from app.config import settings
from app.ml.preprocessing import ImageValidationError
from app.schemas.detection import DetectionResult, HealthResponse

router = APIRouter(prefix="/api", tags=["detection"])


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    detector = request.app.state.detector
    repository = request.app.state.repository
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        storage_backend=repository.backend,
        mongo_configured=bool(settings.mongo_uri),
        pytorch_available=detector.pytorch_available,
        weights_loaded=detector.weights_loaded,
        model_arch=settings.model_arch,
        inference_mode=detector.inference_mode,
        heatmap_method=detector.heatmap_method,
        device=detector.device_name,
    )


@router.post("/detect", response_model=DetectionResult)
async def detect_image(request: Request, file: UploadFile = File(...)) -> DetectionResult:
    filename = file.filename or "upload.jpg"
    ext = Path(filename).suffix.lower()
    content_type = (file.content_type or "").lower()

    if content_type and content_type not in settings.allowed_content_types:
        if ext not in settings.allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail="Unsupported file type. Please upload a JPG, PNG, or WEBP image.",
            )

    raw_bytes = await file.read()
    detector = request.app.state.detector
    repository = request.app.state.repository

    try:
        result = detector.predict_image(
            data=raw_bytes,
            filename=filename,
            content_type=content_type or "application/octet-stream",
            storage_backend=repository.backend,
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    repository.save(result)
    return result
