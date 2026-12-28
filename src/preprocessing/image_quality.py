"""Image validation, quality checks, and OpenCV preprocessing for SmartInspect AI."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps


@dataclass
class QualityReport:
    valid: bool
    width: int
    height: int
    channels: int
    file_size_mb: float
    blur_score: float
    mean_luma: float
    glare_pct: float
    warnings: list[str]
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_image_exif_safe(path: Path) -> np.ndarray:
    """Load an image as a BGR numpy array with EXIF orientation normalized.

    Phase 2 verified 264/299 DataCluster mobile camera photos carry non-default EXIF
    orientation tags; normalizing prevents rotated/misaligned bounding boxes.
    """
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        rgb = np.array(img, dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def decode_image_bytes_exif_safe(raw_bytes: bytes) -> np.ndarray:
    """Decode raw uploaded image bytes into a BGR numpy array with EXIF orientation fixed."""
    from io import BytesIO

    with Image.open(BytesIO(raw_bytes)) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        rgb = np.array(img, dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def validate_image_quality(
    bgr: np.ndarray | None,
    file_size_mb: float = 0.0,
    min_width: int = 224,
    min_height: int = 224,
    max_file_size_mb: float = 20.0,
    blur_laplacian_warn: float = 60.0,
    dark_mean_luma_warn: float = 30.0,
    bright_mean_luma_warn: float = 235.0,
    glare_saturation_pct_warn: float = 25.0,
) -> QualityReport:
    """Run hard integrity checks and soft visual quality checks on a BGR image."""
    errors: list[str] = []
    warnings: list[str] = []

    if file_size_mb > max_file_size_mb:
        errors.append(f"File size {file_size_mb:.2f} MB exceeds limit ({max_file_size_mb:.1f} MB).")

    if bgr is None or bgr.size == 0 or bgr.ndim != 3:
        errors.append("Image could not be decoded as a valid 3-channel image.")
        return QualityReport(
            valid=False,
            width=0,
            height=0,
            channels=0,
            file_size_mb=round(file_size_mb, 3),
            blur_score=0.0,
            mean_luma=0.0,
            glare_pct=0.0,
            warnings=warnings,
            errors=errors,
        )

    h, w, c = bgr.shape
    if w < min_width or h < min_height:
        errors.append(f"Resolution {w}x{h} is below minimum {min_width}x{min_height}.")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_luma = float(np.mean(gray))
    glare_pct = float(100.0 * np.mean(gray >= 250))

    if blur_score < blur_laplacian_warn:
        warnings.append(
            f"Image appears blurry (Laplacian variance={blur_score:.1f} < {blur_laplacian_warn:.1f}); "
            "fine hairline scratches/cracks may be missed."
        )
    if mean_luma < dark_mean_luma_warn:
        warnings.append(f"Image is underexposed (mean luminance={mean_luma:.1f} < {dark_mean_luma_warn:.1f}).")
    elif mean_luma > bright_mean_luma_warn:
        warnings.append(f"Image is overexposed (mean luminance={mean_luma:.1f} > {bright_mean_luma_warn:.1f}).")
    if glare_pct > glare_saturation_pct_warn:
        warnings.append(
            f"High specular glare detected ({glare_pct:.1f}% near-saturated pixels > {glare_saturation_pct_warn:.1f}%)."
        )

    return QualityReport(
        valid=len(errors) == 0,
        width=w,
        height=h,
        channels=c,
        file_size_mb=round(file_size_mb, 3),
        blur_score=round(blur_score, 2),
        mean_luma=round(mean_luma, 2),
        glare_pct=round(glare_pct, 2),
        warnings=warnings,
        errors=errors,
    )


def preprocess_for_inspection(
    bgr: np.ndarray,
    apply_clahe: bool = True,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid: tuple[int, int] = (8, 8),
    denoise: bool = False,
) -> np.ndarray:
    """Apply gentle OpenCV enhancement suitable for surface crack/scratch inspection.

    Uses LAB-space CLAHE on luminance only so color balance is preserved while local
    contrast on subtle glass scratches and hairline cracks is improved.
    """
    out = bgr.copy()
    if denoise:
        out = cv2.fastNlMeansDenoisingColored(out, None, 3, 3, 7, 21)
    if apply_clahe:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=clahe_tile_grid)
        l_eq = clahe.apply(l_ch)
        out = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    return out
