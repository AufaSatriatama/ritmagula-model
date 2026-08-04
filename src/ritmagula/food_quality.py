"""Defensive image decoding and deterministic food-photo quality checks."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFile, UnidentifiedImageError

from .schemas import FoodQuality


MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
MIN_SIDE = 224
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


class ImageQualityError(ValueError):
    pass


@dataclass(frozen=True)
class DecodedImage:
    image: Image.Image
    quality: FoodQuality


def _blur_score(gray: np.ndarray) -> float:
    # Variance of a discrete Laplacian; no OpenCV dependency in the API image.
    center = gray[1:-1, 1:-1]
    laplacian = (
        -4.0 * center
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(np.var(laplacian)) if laplacian.size else 0.0


def decode_and_assess(payload: bytes, declared_mime: str | None = None) -> DecodedImage:
    if not payload:
        raise ImageQualityError("empty image")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise ImageQualityError("image exceeds the 10 MB upload limit")
    previous_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    try:
        with Image.open(io.BytesIO(payload)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(payload)) as source:
            image_format = (source.format or "").upper()
            if image_format not in ALLOWED_FORMATS:
                raise ImageQualityError(f"unsupported image format: {image_format or 'unknown'}")
            expected_mimes = {
                "JPEG": {"image/jpeg", "image/jpg"},
                "PNG": {"image/png"},
                "WEBP": {"image/webp"},
            }
            if declared_mime and declared_mime.lower() not in expected_mimes[image_format]:
                raise ImageQualityError("declared MIME type does not match image signature")
            width, height = source.size
            if width * height > MAX_IMAGE_PIXELS:
                raise ImageQualityError("decoded image exceeds the 20 megapixel safety limit")
            rgb = source.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise ImageQualityError("decompression bomb rejected") from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ImageQualityError("corrupt or invalid image") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_limit

    # Quality computations use a bounded thumbnail and never retain source bytes.
    sample = rgb.copy()
    sample.thumbnail((768, 768), Image.Resampling.BILINEAR)
    gray = np.asarray(sample.convert("L"), dtype=np.float32)
    luminance = float(np.mean(gray))
    blur = _blur_score(gray)
    flags: list[str] = []
    if min(width, height) < MIN_SIDE:
        flags.append("resolution_too_low")
    if max(width, height) / max(min(width, height), 1) > 4:
        flags.append("extreme_aspect_ratio")
    if luminance < 35:
        flags.append("too_dark")
    elif luminance > 225:
        flags.append("too_bright")
    if blur < 25:
        flags.append("too_blurry")
    return DecodedImage(
        image=rgb,
        quality=FoodQuality(
            passed=not flags,
            width_px=width,
            height_px=height,
            format=image_format,
            blur_score=round(blur, 3),
            mean_luminance=round(luminance, 3),
            flags=flags,
        ),
    )
