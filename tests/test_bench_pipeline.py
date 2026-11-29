from __future__ import annotations

import numpy as np

from backend.vision import resize_frame
from scripts.bench_pipeline import Config, synthetic_frames
from backend.web.payload import encode_preview


def test_synthetic_sequence_is_deterministic_and_has_expected_size():
    first = synthetic_frames(2)
    second = synthetic_frames(2)

    assert [f.index for f in first] == [0, 1]
    assert first[0].image.shape == (720, 1280, 3)
    assert np.array_equal(first[0].image, second[0].image)
    assert not np.array_equal(first[0].image, first[1].image)


def test_resize_frame_preserves_capture_identity_and_aspect_ratio():
    original = synthetic_frames(1)[0]

    resized = resize_frame(original, 960)

    assert resized.image.shape == (540, 960, 3)
    assert (resized.index, resized.timestamp) == (original.index, original.timestamp)
    assert resized.width / resized.height == original.width / original.height
    assert Config(960, 640, 70, False).pose_width == 960


def test_explicit_jpeg_optimize_off_preserves_default_encoding():
    image = synthetic_frames(1)[0].image

    default = encode_preview(image, width=640, quality=70)
    optimize_off = encode_preview(image, width=640, quality=70, optimize=False)

    assert optimize_off["base64"] == default["base64"]
