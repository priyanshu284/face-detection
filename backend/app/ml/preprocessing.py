"""Image validation, metadata extraction, resizing, and preview encoding."""

from __future__ import annotations

import base64
import hashlib
import io
from dataclasses import dataclass

from PIL import ExifTags, Image, ImageOps, UnidentifiedImageError

from app.schemas.detection import ImageMetadata

SAFE_EXIF_TAGS = {
    "Make",
    "Model",
    "Software",
    "DateTime",
    "DateTimeOriginal",
    "Orientation",
    "ColorSpace",
    "ExposureTime",
    "FNumber",
    "ISOSpeedRatings",
    "FocalLength",
}


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails type, size, or decoding checks."""


@dataclass
class PreprocessedImage:
    rgb_image: Image.Image
    model_image: Image.Image
    metadata: ImageMetadata
    thumbnail_base64: str
    original_preview_base64: str


def _encode_image_data_url(img: Image.Image, fmt: str = "JPEG", quality: int = 86) -> str:
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG", optimize=True)
        mime = "image/png"
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _extract_exif_summary(raw_img: Image.Image) -> tuple[bool, dict[str, str]]:
    summary: dict[str, str] = {}
    try:
        exif = raw_img.getexif()
    except Exception:
        return False, summary

    if not exif:
        return False, summary

    for tag_id, value in exif.items():
        tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
        if tag_name not in SAFE_EXIF_TAGS:
            continue
        text = str(value).strip()
        if text:
            summary[tag_name] = text[:100]

    return len(exif) > 0, summary


def resize_for_preview(img: Image.Image, max_side: int = 768) -> Image.Image:
    preview = img.copy()
    preview.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return preview


def preprocess_uploaded_image(
    data: bytes,
    filename: str,
    content_type: str,
    max_upload_mb: int,
    image_size: int = 224,
) -> PreprocessedImage:
    """Validate, decode, extract metadata, and prepare previews for inference."""
    max_bytes = max_upload_mb * 1024 * 1024
    if not data:
        raise ImageValidationError("Uploaded file is empty.")
    if len(data) > max_bytes:
        raise ImageValidationError(
            f"File exceeds the maximum allowed size of {max_upload_mb} MB."
        )

    sha256 = hashlib.sha256(data).hexdigest()

    try:
        raw_img = Image.open(io.BytesIO(data))
        raw_img.load()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ImageValidationError(
            "Unable to decode image. Please upload a valid JPG, PNG, or WEBP file."
        ) from exc

    detected_format = (raw_img.format or "UNKNOWN").upper()
    if detected_format not in {"JPEG", "PNG", "WEBP"}:
        raise ImageValidationError(
            f"Unsupported image format '{detected_format}'. Allowed formats: JPG, PNG, WEBP."
        )

    has_exif, exif_summary = _extract_exif_summary(raw_img)
    color_mode = raw_img.mode

    # Respect EXIF orientation before resizing or inference
    oriented = ImageOps.exif_transpose(raw_img)
    rgb_image = oriented.convert("RGB")
    width, height = rgb_image.size

    if width < 16 or height < 16:
        raise ImageValidationError("Image dimensions are too small (minimum 16x16 pixels).")

    model_image = rgb_image.resize((image_size, image_size), Image.Resampling.BICUBIC)
    preview_image = resize_for_preview(rgb_image, max_side=720)
    thumb_image = resize_for_preview(rgb_image, max_side=200)

    metadata = ImageMetadata(
        filename=filename or "uploaded_image",
        content_type=content_type or f"image/{detected_format.lower()}",
        file_size_bytes=len(data),
        width=width,
        height=height,
        aspect_ratio=round(width / max(height, 1), 3),
        format=detected_format,
        color_mode=color_mode,
        sha256=sha256,
        has_exif=has_exif,
        exif_summary=exif_summary,
    )

    return PreprocessedImage(
        rgb_image=rgb_image,
        model_image=model_image,
        metadata=metadata,
        thumbnail_base64=_encode_image_data_url(thumb_image, fmt="JPEG", quality=78),
        original_preview_base64=_encode_image_data_url(preview_image, fmt="JPEG", quality=88),
    )


def pil_to_data_url(img: Image.Image, fmt: str = "PNG") -> str:
    return _encode_image_data_url(img, fmt=fmt, quality=88)
