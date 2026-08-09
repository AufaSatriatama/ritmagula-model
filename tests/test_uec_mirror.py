from __future__ import annotations

import io

import pytest
from PIL import Image

from scripts.prepare_uec_mirror import validate_pair


def _encoded(size: tuple[int, int], image_format: str, value: int = 20) -> bytes:
    buffer = io.BytesIO()
    mode = "RGB" if image_format == "JPEG" else "L"
    Image.new(mode, size, value).save(buffer, format=image_format)
    return buffer.getvalue()


def test_uec_transport_pair_requires_jpeg_png_and_matching_dimensions() -> None:
    image = _encoded((64, 48), "JPEG")
    mask = _encoded((64, 48), "PNG", 1)
    assert validate_pair(image, mask) == ("JPEG", "PNG")
    with pytest.raises(ValueError, match="dimensions"):
        validate_pair(image, _encoded((32, 48), "PNG", 1))


def test_uec_transport_pair_rejects_corruption() -> None:
    with pytest.raises(ValueError, match="corrupt"):
        validate_pair(b"not-an-image", _encoded((64, 48), "PNG", 1))

