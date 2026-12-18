"""Unified AI Image Detector supporting PyTorch CNN + Grad-CAM and transparent fallback."""

from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from app.config import Settings
from app.ml.forensics import compute_forensic_analysis, overlay_heatmap_on_image
from app.ml.gradcam import GradCAM
from app.ml.preprocessing import pil_to_data_url, preprocess_uploaded_image, resize_for_preview
from app.schemas.detection import (
    ConfidenceBand,
    DetectionResult,
    HeatmapMethod,
    InferenceMode,
    ModelInfo,
    VerdictLabel,
)

logger = logging.getLogger(__name__)

LIMITATIONS_TEXT = (
    "Detection is probabilistic, not definitive proof. Results can vary across unseen "
    "image generators (e.g., Midjourney, Flux, SDXL), heavy JPEG compression, screenshots, "
    "or post-processing filters. Use highlighted regions as visual hints rather than forensic certainty."
)


def _resolve_verdict(
    prob_ai: float,
    ai_threshold: float,
    real_threshold: float,
) -> tuple[VerdictLabel, str, float, ConfidenceBand]:
    if prob_ai >= ai_threshold:
        verdict: VerdictLabel = "likely_ai_generated"
        label = "Likely AI-generated"
        confidence = prob_ai
    elif prob_ai <= real_threshold:
        verdict = "likely_real"
        label = "Likely real photograph"
        confidence = 1.0 - prob_ai
    else:
        verdict = "inconclusive"
        label = "Inconclusive / Uncertain"
        confidence = max(prob_ai, 1.0 - prob_ai)

    if confidence >= 0.80:
        band: ConfidenceBand = "high"
    elif confidence >= 0.62:
        band = "moderate"
    else:
        band = "low"

    return verdict, label, round(confidence, 4), band


def _build_explanation(
    verdict: VerdictLabel,
    prob_ai: float,
    inference_mode: InferenceMode,
    heatmap_method: HeatmapMethod,
    top_signal_names: list[str],
) -> str:
    pct_ai = round(prob_ai * 100, 1)
    pct_real = round((1.0 - prob_ai) * 100, 1)
    signals_phrase = ", ".join(top_signal_names[:2]) if top_signal_names else "visual texture patterns"
    map_label = "Grad-CAM activation map" if heatmap_method == "grad_cam" else "forensic frequency saliency map"

    if inference_mode == "forensic_fallback":
        prefix = "Using the lightweight forensic baseline (PyTorch weights not loaded yet), "
    elif inference_mode == "pretrained_backbone_only":
        prefix = (
            "Using an ImageNet-pretrained backbone combined with forensic cues "
            "(fine-tuned CIFAKE/GenImage weights not found yet), "
        )
    else:
        prefix = "The fine-tuned deep learning classifier evaluated this image and "

    if verdict == "likely_ai_generated":
        return (
            f"{prefix}assigned {pct_ai}% probability to AI-generated vs {pct_real}% to real. "
            f"Key contributing indicators included {signals_phrase}. Inspect the {map_label} "
            "to see which image regions influenced the assessment."
        )
    if verdict == "likely_real":
        return (
            f"{prefix}assigned {pct_real}% probability to a real photograph vs {pct_ai}% to AI-generated. "
            f"Natural image patterns were observed alongside {signals_phrase}. Review the {map_label} "
            "to inspect the areas contributing most to this estimate."
        )
    return (
        f"{prefix}returned a borderline estimate ({pct_ai}% AI-generated vs {pct_real}% real), "
        "falling inside the uncertainty band. Heavy editing, compression, or an unseen generator "
        f"can cause mixed signals around {signals_phrase}."
    )


class ImageDetector:
    """Modular image detector interface designed so future video frame analysis can reuse it."""

    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg
        self.pytorch_available = False
        self.weights_loaded = False
        self.device_name = "cpu"
        self.inference_mode: InferenceMode = "forensic_fallback"
        self.heatmap_method: HeatmapMethod = "forensic_frequency_map"
        self.model: Any = None
        self.gradcam: GradCAM | None = None
        self._transform: Any = None
        self._load_runtime()

    def _load_runtime(self) -> None:
        try:
            import torch
            import torchvision.models as models
            import torchvision.transforms as transforms
        except ImportError:
            logger.info("PyTorch not installed; running in transparent forensic fallback mode.")
            return

        self.pytorch_available = True
        if self.cfg.inference_device == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(self.cfg.inference_device)
        self.device_name = str(device)

        weights_file: Path = self.cfg.weights_path
        has_weights = weights_file.exists() and weights_file.is_file()

        try:
            if self.cfg.model_arch == "resnet50":
                backbone = models.resnet50(
                    weights=None if has_weights else models.ResNet50_Weights.DEFAULT
                )
                in_features = backbone.fc.in_features
                backbone.fc = torch.nn.Sequential(
                    torch.nn.Dropout(p=0.3),
                    torch.nn.Linear(in_features, 2),
                )
                target_layer = backbone.layer4[-1]
            else:
                backbone = models.efficientnet_b0(
                    weights=None if has_weights else models.EfficientNet_B0_Weights.DEFAULT
                )
                in_features = backbone.classifier[1].in_features
                backbone.classifier = torch.nn.Sequential(
                    torch.nn.Dropout(p=0.3),
                    torch.nn.Linear(in_features, 2),
                )
                target_layer = backbone.features[-1]

            if has_weights:
                checkpoint = torch.load(weights_file, map_location=device, weights_only=True)
                state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
                backbone.load_state_dict(state_dict, strict=True)
                self.weights_loaded = True
                self.inference_mode = "fine_tuned_pytorch"
                self.heatmap_method = "grad_cam"
                logger.info("Loaded fine-tuned %s weights from %s", self.cfg.model_arch, weights_file)
            else:
                self.inference_mode = "pretrained_backbone_only"
                self.heatmap_method = "grad_cam"
                logger.info(
                    "No fine-tuned weights at %s; loaded pretrained %s backbone for Grad-CAM demo.",
                    weights_file,
                    self.cfg.model_arch,
                )

            backbone.to(device)
            backbone.eval()
            self.model = backbone
            self.gradcam = GradCAM(backbone, target_layer)
            self._transform = transforms.Compose(
                [
                    transforms.Resize((self.cfg.image_size, self.cfg.image_size)),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    ),
                ]
            )
        except Exception as exc:
            logger.warning("Failed to initialize PyTorch model (%s); falling back to forensics.", exc)
            self.model = None
            self.gradcam = None
            self.weights_loaded = False
            self.inference_mode = "forensic_fallback"
            self.heatmap_method = "forensic_frequency_map"

    @property
    def mode_label(self) -> str:
        if self.inference_mode == "fine_tuned_pytorch":
            return f"Fine-tuned {self.cfg.model_arch} (PyTorch)"
        if self.inference_mode == "pretrained_backbone_only":
            return f"Pretrained {self.cfg.model_arch} + Forensic Baseline (Train weights for full accuracy)"
        return "Forensic Heuristic Baseline (Install PyTorch & train weights for CNN inference)"

    def predict_image(
        self,
        data: bytes,
        filename: str,
        content_type: str,
        storage_backend: str,
    ) -> DetectionResult:
        started = time.perf_counter()

        prep = preprocess_uploaded_image(
            data=data,
            filename=filename,
            content_type=content_type,
            max_upload_mb=self.cfg.max_upload_mb,
            image_size=self.cfg.image_size,
        )

        preview_pil = resize_for_preview(prep.rgb_image, max_side=720)
        signals, heuristic_prob_ai, forensic_map = compute_forensic_analysis(
            preview_pil, prep.metadata
        )

        heatmap_norm = forensic_map
        prob_ai = heuristic_prob_ai

        if self.model is not None and self._transform is not None and self.gradcam is not None:
            import torch

            tensor = self._transform(prep.rgb_image).unsqueeze(0).to(self.device_name)
            with torch.no_grad():
                logits = self.model(tensor)
                probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

            model_prob_ai = float(probs[1])
            target_idx = 1 if model_prob_ai >= 0.5 else 0

            # Only trust raw classifier probabilities when fine-tuned weights are actually loaded
            if self.weights_loaded:
                prob_ai = round(model_prob_ai, 4)
            else:
                prob_ai = heuristic_prob_ai

            try:
                grad_tensor = tensor.clone().detach().requires_grad_(True)
                heatmap_norm = self.gradcam.generate(grad_tensor, target_index=target_idx)
            except Exception as exc:
                logger.warning("Grad-CAM failed (%s); falling back to forensic saliency map.", exc)
                heatmap_norm = forensic_map
                self.heatmap_method = "forensic_frequency_map"

        verdict, verdict_label, confidence, band = _resolve_verdict(
            prob_ai=prob_ai,
            ai_threshold=self.cfg.ai_likely_threshold,
            real_threshold=self.cfg.real_likely_threshold,
        )

        heatmap_pil, overlay_pil = overlay_heatmap_on_image(preview_pil, heatmap_norm, alpha=0.48)

        sorted_signals = sorted(
            signals,
            key=lambda s: abs(s.score - 0.5),
            reverse=True,
        )
        explanation = _build_explanation(
            verdict=verdict,
            prob_ai=prob_ai,
            inference_mode=self.inference_mode,
            heatmap_method=self.heatmap_method,
            top_signal_names=[s.name for s in sorted_signals],
        )

        latency_ms = round((time.perf_counter() - started) * 1000.0, 1)

        return DetectionResult(
            id=str(uuid.uuid4()),
            media_type="image",
            created_at=datetime.now(timezone.utc).isoformat(),
            verdict=verdict,
            verdict_label=verdict_label,
            confidence_score=confidence,
            confidence_band=band,
            probabilities={
                "ai_generated": round(prob_ai, 4),
                "real": round(1.0 - prob_ai, 4),
            },
            explanation=explanation,
            limitations_note=LIMITATIONS_TEXT,
            latency_ms=latency_ms,
            metadata=prep.metadata,
            forensic_signals=signals,
            model_info=ModelInfo(
                architecture=self.cfg.model_arch,
                inference_mode=self.inference_mode,
                mode_label=self.mode_label,
                heatmap_method=self.heatmap_method,
                weights_loaded=self.weights_loaded,
                device=self.device_name,
                input_size=self.cfg.image_size,
                ai_threshold=self.cfg.ai_likely_threshold,
                real_threshold=self.cfg.real_likely_threshold,
            ),
            thumbnail_base64=prep.thumbnail_base64,
            original_preview_base64=prep.original_preview_base64,
            heatmap_base64=pil_to_data_url(heatmap_pil, fmt="PNG"),
            overlay_base64=pil_to_data_url(overlay_pil, fmt="JPEG"),
            user_feedback=None,
            storage_backend=storage_backend,
        )

    def shutdown(self) -> None:
        if self.gradcam is not None:
            self.gradcam.close()
            self.gradcam = None
