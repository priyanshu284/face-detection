"""Pydantic schemas for detection, history, feedback, and research endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

VerdictLabel = Literal["likely_ai_generated", "likely_real", "inconclusive"]
ConfidenceBand = Literal["high", "moderate", "low"]
InferenceMode = Literal["fine_tuned_pytorch", "pretrained_backbone_only", "forensic_fallback"]
HeatmapMethod = Literal["grad_cam", "forensic_frequency_map"]
FeedbackLabel = Literal["correct", "incorrect", "uncertain"]


class ImageMetadata(BaseModel):
    filename: str
    content_type: str
    file_size_bytes: int
    width: int
    height: int
    aspect_ratio: float
    format: str
    color_mode: str
    sha256: str
    has_exif: bool
    exif_summary: dict[str, str] = Field(default_factory=dict)


class ForensicSignal(BaseModel):
    name: str
    score: float = Field(ge=0.0, le=1.0, description="Normalized 0..1 signal toward AI-likeness")
    raw_value: str
    interpretation: str


class ModelInfo(BaseModel):
    architecture: str
    inference_mode: InferenceMode
    mode_label: str
    heatmap_method: HeatmapMethod
    weights_loaded: bool
    device: str
    input_size: int
    ai_threshold: float
    real_threshold: float


class DetectionResult(BaseModel):
    id: str
    media_type: Literal["image"] = "image"
    created_at: str
    verdict: VerdictLabel
    verdict_label: str
    confidence_score: float = Field(ge=0.0, le=1.0)
    confidence_band: ConfidenceBand
    probabilities: dict[str, float]
    explanation: str
    limitations_note: str
    latency_ms: float
    metadata: ImageMetadata
    forensic_signals: list[ForensicSignal]
    model_info: ModelInfo
    thumbnail_base64: str
    original_preview_base64: str
    heatmap_base64: str
    overlay_base64: str
    user_feedback: FeedbackLabel | None = None
    storage_backend: str


class HistoryItem(BaseModel):
    id: str
    media_type: Literal["image"] = "image"
    created_at: str
    filename: str
    verdict: VerdictLabel
    verdict_label: str
    confidence_score: float
    confidence_band: ConfidenceBand
    probabilities: dict[str, float]
    explanation: str
    latency_ms: float
    width: int
    height: int
    format: str
    file_size_bytes: int
    sha256: str
    has_exif: bool
    model_arch: str
    inference_mode: InferenceMode
    heatmap_method: HeatmapMethod
    thumbnail_base64: str
    user_feedback: FeedbackLabel | None = None
    forensic_signals: list[ForensicSignal] = Field(default_factory=list)


class HistoryListResponse(BaseModel):
    items: list[HistoryItem]
    total: int
    page: int
    page_size: int
    storage_backend: str


class FeedbackRequest(BaseModel):
    feedback: FeedbackLabel


class StatsResponse(BaseModel):
    total_scans: int
    likely_ai_count: int
    likely_real_count: int
    inconclusive_count: int
    average_confidence: float
    average_latency_ms: float
    feedback_counts: dict[str, int]
    storage_backend: str
    model_mode: InferenceMode


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    storage_backend: str
    mongo_configured: bool
    pytorch_available: bool
    weights_loaded: bool
    model_arch: str
    inference_mode: InferenceMode
    heatmap_method: HeatmapMethod
    device: str
