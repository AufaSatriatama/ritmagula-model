from __future__ import annotations

import numpy as np

from ritmagula.food_engine import encode_binary_mask_rle


def test_binary_rle_round_trip_contract() -> None:
    mask = np.array([[0, 0, 1], [1, 0, 1]], dtype=np.uint8)
    encoded = encode_binary_mask_rle(mask)
    values: list[int] = []
    bit = 0
    for count in encoded.counts:
        values.extend([bit] * count)
        bit = 1 - bit
    restored = np.asarray(values, dtype=np.uint8).reshape(encoded.size)
    assert np.array_equal(restored, mask)
