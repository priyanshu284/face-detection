"""Research evaluation metrics endpoint reading live training outputs when available."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter

from app.config import settings

router = APIRouter(prefix="/api/research", tags=["research"])


@router.get("/metrics")
def get_research_metrics() -> dict[str, Any]:
    path = settings.metrics_path
    if not path.exists():
        return {
            "trained": False,
            "message": (
                "No training metrics found yet. Run ml/train_cifake.py or the Colab notebook "
                "ml/cifake_efficientnet_gradcam.ipynb to generate real benchmark results."
            ),
            "expected_path": str(path),
            "metrics": None,
        }

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return {
            "trained": True,
            "message": "Loaded evaluation metrics from the latest training run.",
            "expected_path": str(path),
            "metrics": payload,
        }
    except Exception as exc:
        return {
            "trained": False,
            "message": f"Unable to parse metrics file: {exc}",
            "expected_path": str(path),
            "metrics": None,
        }
