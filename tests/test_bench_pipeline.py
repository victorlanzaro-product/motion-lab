from __future__ import annotations

import time

import numpy as np
import pytest

import scripts.bench_pipeline as bench_pipeline
from backend.camera import CameraEngine
from backend.vision import PoseSnapshot
from scripts.bench_pipeline import (
    Config,
    capture_live,
    eligible_verdicts,
    resize_for_benchmark,
    run_config,
    synthetic_frames,
)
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

    resized = resize_for_benchmark(original, 960)

    assert resized.image.shape == (540, 960, 3)
    assert (resized.index, resized.timestamp) == (original.index, original.timestamp)
    assert resized.width / resized.height == original.width / original.height
    assert Config(960, 640, 70, False).pose_width == 960


def test_explicit_jpeg_optimize_off_preserves_default_encoding():
    image = synthetic_frames(1)[0].image

    default = encode_preview(image, width=640, quality=70)
    optimize_off = encode_preview(image, width=640, quality=70, optimize=False)

    assert optimize_off["base64"] == default["base64"]


class FakeVideoCapture:
    def __init__(self, _config):
        self.index = 0
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        time.sleep(0.002)
        image = np.full((24, 32, 3), self.index % 255, dtype=np.uint8)
        self.index += 1
        return True, image

    def get(self, _prop):
        return 0.0

    def set(self, *_args):
        return True

    def release(self):
        self.released = True


def _fake_camera_factory(_config):
    capture = FakeVideoCapture(_config)
    return CameraEngine(capture_factory=lambda _cfg: capture)


@pytest.mark.parametrize("mode", ["sync", "latest_thread"])
def test_live_capture_uses_fake_capture_and_preserves_frame_pairing(mode):
    result = capture_live(
        camera_index=4,
        seconds=0.04,
        mode=mode,
        max_frames=5,
        camera_factory=_fake_camera_factory,
    )

    assert result.frames_read >= 2
    assert 1 <= len(result.frames) <= 5
    assert [frame.index for frame in result.frames] == sorted(
        frame.index for frame in result.frames
    )
    assert [frame.timestamp for frame in result.frames] == sorted(
        frame.timestamp for frame in result.frames
    )
    for frame in result.frames:
        assert np.all(frame.image == frame.index % 255)
    assert len(result.read_ms) >= 2


def test_live_benchmark_suppresses_timing_when_person_detection_is_low(monkeypatch, tmp_path):
    class EmptyDetector:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def detect(self, frame):
            return PoseSnapshot.empty(frame.index, frame.timestamp, 0.25, frame.width / frame.height)

    monkeypatch.setattr(bench_pipeline, "PoseDetector", EmptyDetector)
    result = run_config(
        Config(1280, 640, 70, False),
        synthetic_frames(2, width=64, height=48),
        repeats=1,
        model_path=tmp_path / "unused.task",
        require_detection=True,
    )

    assert result["detection_rate"] == 0
    assert result["accepted"] is False
    assert result["refusal_reason"]
    assert "pose_ms" not in result
    assert eligible_verdicts([result]) == []


def test_verdicts_include_only_pairs_above_detection_gate():
    baseline = {
        "pose_width": 1280,
        "preview_width": 640,
        "jpeg_quality": 70,
        "jpeg_optimize": False,
        "capture_mode": "sync",
        "accepted": True,
        "detection_rate": 0.9,
        "total_ms": {"median": 20.0},
    }
    smaller_pose = {**baseline, "pose_width": 960, "total_ms": {"median": 18.0}}

    assert len(eligible_verdicts([baseline, smaller_pose])) == 1
    smaller_pose["detection_rate"] = 0.79
    smaller_pose["accepted"] = False
    assert eligible_verdicts([baseline, smaller_pose]) == []
