from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

import ritmagula.food_quality as food_quality
from ritmagula.food_quality import ImageQualityError, decode_and_assess


def _encode(array: np.ndarray, image_format: str = "JPEG") -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array.astype(np.uint8)).save(buffer, format=image_format)
    return buffer.getvalue()


def test_valid_image_signature_and_metrics() -> None:
    rng = np.random.default_rng(7)
    payload = _encode(rng.integers(20, 235, size=(320, 480, 3)))
    decoded = decode_and_assess(payload, "image/jpeg")
    assert decoded.quality.width_px == 480
    assert decoded.quality.height_px == 320
    assert decoded.quality.format == "JPEG"
    assert decoded.quality.passed


def test_fake_mime_is_rejected() -> None:
    payload = _encode(np.full((300, 300, 3), 120), "PNG")
    with pytest.raises(ImageQualityError, match="MIME"):
        decode_and_assess(payload, "image/jpeg")


def test_corrupt_image_is_rejected() -> None:
    with pytest.raises(ImageQualityError, match="corrupt"):
        decode_and_assess(b"not a picture", "image/jpeg")


def test_flat_image_fails_blur_gate() -> None:
    payload = _encode(np.full((300, 300, 3), 120))
    result = decode_and_assess(payload, "image/jpeg")
    assert "too_blurry" in result.quality.flags


def test_decompression_bomb_is_rejected(monkeypatch) -> None:
    monkeypatch.setattr(food_quality, "MAX_IMAGE_PIXELS", 100)
    payload = _encode(np.full((20, 20, 3), 120), "PNG")
    with pytest.raises(ImageQualityError, match="decompression bomb"):
        decode_and_assess(payload, "image/png")
