from __future__ import annotations

import numpy as np
import pytest

from backend.camera.select import CameraSelectionError, select_camera


class FakeClock:
    def __init__(self, step: float = 0.01) -> None:
        self.value = 0.0
        self.step = step

    def __call__(self) -> float:
        value = self.value
        self.value += self.step
        return value


class FakeCapture:
    def __init__(self, frames: list[np.ndarray], *, opened: bool = True) -> None:
        self.frames = frames
        self.opened = opened
        self.read_count = 0
        self.released = False

    def isOpened(self) -> bool:
        return self.opened

    def read(self):
        if not self.frames:
            return False, None
        frame = self.frames[self.read_count % len(self.frames)]
        self.read_count += 1
        return True, frame.copy()

    def release(self) -> None:
        self.released = True


def detailed_frame(value: int, flip: bool = False) -> np.ndarray:
    base = np.indices((16, 16)).sum(axis=0) % 2
    pixels = np.where(base == int(flip), value + 25, value - 25).astype(np.uint8)
    return np.repeat(pixels[..., None], 3, axis=2)


def test_select_camera_chooses_best_live_camera_and_releases_every_capture():
    captures = {
        0: FakeCapture([np.zeros((16, 16, 3), dtype=np.uint8)]),
        1: FakeCapture([detailed_frame(110)]),  # bright but frozen
        2: FakeCapture([], opened=False),
        3: FakeCapture([detailed_frame(130), detailed_frame(150, flip=True)]),
    }

    result = select_camera(
        max_index=3,
        opener=captures.__getitem__,
        duration=0.08,
        clock=FakeClock(),
        sleep=lambda _seconds: None,
    )

    assert result.index == 3
    assert result.diagnostic.usable
    assert result.diagnostic.mean_brightness > 100
    assert result.diagnostic.variance > 1
    assert "brilho médio" in result.explanation
    assert [item.reason for item in result.diagnostics] == [
        "black or nearly black frames",
        "frozen stream (frames did not change)",
        "could not open",
        "usable live stream",
    ]
    assert all(capture.released for capture in captures.values())


def test_all_bad_cameras_raise_with_per_index_diagnostics_and_release():
    captures = {
        0: FakeCapture([np.zeros((8, 8, 3), dtype=np.uint8)]),
        1: FakeCapture([], opened=False),
    }

    with pytest.raises(CameraSelectionError, match="No usable camera") as error:
        select_camera(
            max_index=1,
            opener=captures.__getitem__,
            duration=0.05,
            clock=FakeClock(),
            sleep=lambda _seconds: None,
        )

    assert [item.index for item in error.value.diagnostics] == [0, 1]
    assert all(capture.released for capture in captures.values())
