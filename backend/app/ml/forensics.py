"""Deterministic image forensic signals and frequency-based saliency heatmap.

Used alongside PyTorch inference to enrich explainability, and as a transparent
fallback when PyTorch or fine-tuned weights are not yet available.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from app.schemas.detection import ForensicSignal, ImageMetadata


def _clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def apply_turbo_like_colormap(norm_map: np.ndarray) -> np.ndarray:
    """Map a normalized [0, 1] 2D float array to an RGB uint8 heatmap without matplotlib."""
    x = np.clip(norm_map, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255.0).astype(np.uint8)


def overlay_heatmap_on_image(
    base_image: Image.Image,
    heatmap_norm: np.ndarray,
    alpha: float = 0.45,
) -> tuple[Image.Image, Image.Image]:
    """Return (heatmap_pil, overlay_pil) resized to match base_image."""
    w, h = base_image.size
    heat_resized = Image.fromarray((np.clip(heatmap_norm, 0.0, 1.0) * 255.0).astype(np.uint8))
    heat_resized = heat_resized.resize((w, h), Image.Resampling.BILINEAR)
    heat_arr = np.asarray(heat_resized, dtype=np.float32) / 255.0

    heat_rgb = apply_turbo_like_colormap(heat_arr)
    base_arr = np.asarray(base_image.convert("RGB"), dtype=np.float32)

    # Stronger blending on higher activation areas for cleaner visual interpretability
    weight = (alpha * (0.25 + 0.75 * heat_arr))[..., None]
    overlay_arr = np.clip((1.0 - weight) * base_arr + weight * heat_rgb.astype(np.float32), 0, 255)
    return Image.fromarray(heat_rgb), Image.fromarray(overlay_arr.astype(np.uint8))


def _laplacian_map(gray: np.ndarray) -> np.ndarray:
    """Compute a 2D discrete Laplacian residual map using pure NumPy."""
    padded = np.pad(gray, pad_width=1, mode="edge")
    lap = (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - 4.0 * gray
    )
    return np.abs(lap)


def compute_forensic_analysis(
    preview_image: Image.Image,
    metadata: ImageMetadata,
) -> tuple[list[ForensicSignal], float, np.ndarray]:
    """Compute forensic indicators, a heuristic AI-likeness score [0,1], and a saliency map."""
    arr = np.asarray(preview_image.convert("RGB"), dtype=np.float32) / 255.0
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]

    # 1. High-frequency residual variance (natural photos typically retain richer sensor grain)
    lap = _laplacian_map(gray)
    hf_energy = float(np.mean(lap))
    # Very smooth (low hf_energy) images lean slightly toward synthetic generation
    smoothness_score = _clamp01(1.0 - (hf_energy - 0.012) / 0.055)

    # 2. Local texture consistency via block standard deviation spread
    h, w = gray.shape
    block = max(8, min(h, w) // 20)
    bh, bw = h // block, w // block
    if bh >= 2 and bw >= 2:
        cropped = gray[: bh * block, : bw * block].reshape(bh, block, bw, block)
        block_stds = cropped.std(axis=(1, 3))
        texture_cv = float(block_stds.std() / (block_stds.mean() + 1e-6))
    else:
        texture_cv = 0.5
    texture_score = _clamp01(1.0 - (texture_cv - 0.35) / 0.95)

    # 3. FFT high-frequency spectral balance
    fft_size = 256
    fft_img = np.asarray(
        preview_image.convert("L").resize((fft_size, fft_size), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    fft_shift = np.fft.fftshift(np.fft.fft2(fft_img - fft_img.mean()))
    mag = np.log1p(np.abs(fft_shift))
    yy, xx = np.ogrid[:fft_size, :fft_size]
    radius = np.sqrt((yy - fft_size / 2.0) ** 2 + (xx - fft_size / 2.0) ** 2)
    low_band = float(mag[(radius >= 4) & (radius < fft_size * 0.15)].mean())
    high_band = float(mag[(radius >= fft_size * 0.28) & (radius < fft_size * 0.48)].mean())
    hf_ratio = high_band / (low_band + 1e-6)
    # Typical ratios hover around 0.48 - 0.78; extreme drop or anomaly raises suspicion
    spectral_score = _clamp01((0.68 - hf_ratio) / 0.30) if hf_ratio < 0.68 else _clamp01(
        (hf_ratio - 0.80) / 0.25
    )

    # 4. RGB channel correlation (synthetic generators sometimes over-correlate or saturate)
    r_flat = arr[..., 0].ravel()
    g_flat = arr[..., 1].ravel()
    b_flat = arr[..., 2].ravel()
    with np.errstate(invalid="ignore"):
        rg_corr = float(np.corrcoef(r_flat, g_flat)[0, 1]) if r_flat.std() > 1e-4 and g_flat.std() > 1e-4 else 0.95
        gb_corr = float(np.corrcoef(g_flat, b_flat)[0, 1]) if g_flat.std() > 1e-4 and b_flat.std() > 1e-4 else 0.95
    mean_corr = float(np.nan_to_num((rg_corr + gb_corr) / 2.0, nan=0.9))
    color_corr_score = _clamp01((mean_corr - 0.86) / 0.14)

    # 5. Camera EXIF metadata absence (weak indicator only — social media strips EXIF too)
    has_camera_info = any(k in metadata.exif_summary for k in ("Make", "Model", "ExposureTime", "ISOSpeedRatings"))
    exif_score = 0.20 if has_camera_info else (0.52 if metadata.has_exif else 0.64)

    signals = [
        ForensicSignal(
            name="High-Frequency Smoothness",
            score=round(smoothness_score, 3),
            raw_value=f"Laplacian mean {hf_energy:.4f}",
            interpretation=(
                "Unusually smooth micro-texture relative to typical camera sensor grain."
                if smoothness_score > 0.6
                else "Micro-texture energy is within typical photographic range."
            ),
        ),
        ForensicSignal(
            name="Local Texture Uniformity",
            score=round(texture_score, 3),
            raw_value=f"Patch CV {texture_cv:.2f}",
            interpretation=(
                "High uniformity across image regions can appear in diffusion-synthesized surfaces."
                if texture_score > 0.6
                else "Natural variation in sharpness and detail across patches."
            ),
        ),
        ForensicSignal(
            name="Frequency Spectrum Balance",
            score=round(spectral_score, 3),
            raw_value=f"HF/LF ratio {hf_ratio:.2f}",
            interpretation=(
                "Elevated deviation between low- and high-frequency Fourier energy."
                if spectral_score > 0.58
                else "Spectral falloff resembles standard natural image statistics."
            ),
        ),
        ForensicSignal(
            name="Color Channel Coupling",
            score=round(color_corr_score, 3),
            raw_value=f"Mean RGB corr {mean_corr:.2f}",
            interpretation=(
                "Strong inter-channel correlation suggests smooth synthetic shading."
                if color_corr_score > 0.65
                else "Balanced channel independence across RGB components."
            ),
        ),
        ForensicSignal(
            name="Camera Metadata Signal",
            score=round(exif_score, 3),
            raw_value="Camera EXIF present" if has_camera_info else ("Partial EXIF" if metadata.has_exif else "No EXIF"),
            interpretation=(
                "Contains camera capture tags (note: EXIF can be spoofed or stripped)."
                if has_camera_info
                else "No camera capture EXIF found. Common for AI outputs, screenshots, and web downloads."
            ),
        ),
    ]

    # Weighted heuristic probability centered reasonably so images aren't overconfidently mislabeled
    heuristic_prob = _clamp01(
        0.30 * smoothness_score
        + 0.22 * texture_score
        + 0.24 * spectral_score
        + 0.14 * color_corr_score
        + 0.10 * exif_score
    )

    # Build a normalized forensic saliency map combining residual anomaly and local variance deviation
    lap_smooth = lap.copy()
    # Simple 5x5 box smoothing using integral-style cumulative sum
    for _ in range(2):
        p = np.pad(lap_smooth, 2, mode="edge")
        acc = np.zeros_like(lap_smooth)
        for dy in range(5):
            for dx in range(5):
                acc += p[dy : dy + h, dx : dx + w]
        lap_smooth = acc / 25.0

    # Emphasize regions whose residual differs sharply from median image noise
    median_val = float(np.median(lap_smooth))
    deviation = np.abs(lap_smooth - median_val)
    p98 = float(np.percentile(deviation, 98)) + 1e-6
    saliency_map = np.clip(deviation / p98, 0.0, 1.0)

    # Blend gentle high-contrast edge salience so visual highlights remain interpretable
    p95_lap = float(np.percentile(lap_smooth, 95)) + 1e-6
    combined_map = np.clip(0.65 * saliency_map + 0.35 * np.clip(lap_smooth / p95_lap, 0.0, 1.0), 0.0, 1.0)

    return signals, round(heuristic_prob, 4), combined_map
