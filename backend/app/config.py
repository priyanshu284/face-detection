"""Environment-driven configuration for the AI Image Detection API."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_dotenv_if_present() -> None:
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path)
    except ImportError:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip())


_load_dotenv_if_present()


def _parse_origins(raw: str) -> list[str]:
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


@dataclass(frozen=True)
class Settings:
    app_name: str = "AI Image Detector API"
    app_version: str = "1.0.0"

    mongo_uri: str = field(default_factory=lambda: os.getenv("MONGO_URI", "").strip())
    mongo_db_name: str = field(
        default_factory=lambda: os.getenv("MONGO_DB_NAME", "ai_image_detector").strip()
    )
    sqlite_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("SQLITE_PATH", str(BASE_DIR / "data" / "history.db"))
        )
    )

    model_arch: str = field(
        default_factory=lambda: os.getenv("MODEL_ARCH", "efficientnet_b0").strip().lower()
    )
    weights_path: Path = field(
        default_factory=lambda: Path(
            os.getenv("WEIGHTS_PATH", str(BASE_DIR / "weights" / "best_model.pt"))
        )
        if Path(os.getenv("WEIGHTS_PATH", "")).is_absolute()
        else BASE_DIR / os.getenv("WEIGHTS_PATH", "weights/best_model.pt")
    )
    image_size: int = field(default_factory=lambda: int(os.getenv("IMAGE_SIZE", "224")))
    inference_device: str = field(
        default_factory=lambda: os.getenv("INFERENCE_DEVICE", "auto").strip().lower()
    )

    ai_likely_threshold: float = field(
        default_factory=lambda: float(os.getenv("AI_LIKELY_THRESHOLD", "0.60"))
    )
    real_likely_threshold: float = field(
        default_factory=lambda: float(os.getenv("REAL_LIKELY_THRESHOLD", "0.40"))
    )

    max_upload_mb: int = field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_MB", "10")))
    allowed_content_types: tuple[str, ...] = (
        "image/jpeg",
        "image/png",
        "image/webp",
    )
    allowed_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")

    cors_origins: list[str] = field(
        default_factory=lambda: _parse_origins(
            os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
        )
    )

    metrics_path: Path = field(
        default_factory=lambda: BASE_DIR.parent / "ml" / "outputs" / "metrics.json"
    )


settings = Settings()
