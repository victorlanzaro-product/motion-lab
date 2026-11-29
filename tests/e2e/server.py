"""In-process Live Studio server with synthetic camera and scripted pose data."""

from __future__ import annotations

import socket
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import uvicorn

from backend.camera import CameraConfig, CameraEngine
from backend.vision import PoseDetector, PoseLandmark
from backend.web import WebConfig, create_app
from backend.web.pipeline import PipelineRunner


class FakeCapture:
    """Endless solid-color frames; the test never opens a physical camera."""

    def __init__(self, size: tuple[int, int] = (640, 360), delay: float = 0.025):
        self.size = size
        self.delay = delay
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802
        return True

    def read(self):
        time.sleep(self.delay)
        width, height = self.size
        return True, np.full((height, width, 3), (45, 105, 170), dtype=np.uint8)

    def get(self, _prop: int) -> float:
        return 0.0

    def set(self, *_args) -> bool:
        return True

    def release(self) -> None:
        self.released = True


class ScriptedLandmarker:
    """Switchable pose shapes drive real guidance, gesture, and action logic."""

    def __init__(self):
        self._lock = threading.Lock()
        self._phase = "ready"

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self._phase = phase

    def detect_for_video(self, _image, _timestamp_ms: int):
        with self._lock:
            phase = self._phase
        if phase == "no_body":
            return SimpleNamespace(pose_landmarks=[], pose_world_landmarks=[])

        points = [
            SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=0.95, presence=0.95)
            for _ in range(33)
        ]
        positions = {
            PoseLandmark.LEFT_SHOULDER: (0.60, 0.40),
            PoseLandmark.RIGHT_SHOULDER: (0.40, 0.40),
            PoseLandmark.LEFT_ELBOW: (0.66, 0.58),
            PoseLandmark.RIGHT_ELBOW: (0.34, 0.58),
            PoseLandmark.LEFT_WRIST: (0.72, 0.76),
            PoseLandmark.RIGHT_WRIST: (0.28, 0.76),
            PoseLandmark.LEFT_PINKY: (0.74, 0.74),
            PoseLandmark.RIGHT_PINKY: (0.26, 0.74),
            PoseLandmark.LEFT_INDEX: (0.72, 0.72),
            PoseLandmark.RIGHT_INDEX: (0.28, 0.72),
            PoseLandmark.LEFT_THUMB: (0.70, 0.74),
            PoseLandmark.RIGHT_THUMB: (0.30, 0.74),
        }
        if phase == "partial_bottom":
            positions[PoseLandmark.LEFT_WRIST] = (0.72, 0.99)
        elif phase == "arm_raised":
            positions[PoseLandmark.LEFT_ELBOW] = (0.65, 0.29)
            positions[PoseLandmark.LEFT_WRIST] = (0.68, 0.16)
        for landmark, (x, y) in positions.items():
            points[int(landmark)] = SimpleNamespace(
                x=x, y=y, z=0.0, visibility=0.95, presence=0.95
            )
        return SimpleNamespace(pose_landmarks=[points], pose_world_landmarks=[points])

    def close(self) -> None:
        pass


class LiveStudioServer:
    def __init__(self, url: str, server: uvicorn.Server, thread: threading.Thread,
                 landmarker: ScriptedLandmarker):
        self.url = url
        self.server = server
        self.thread = thread
        self.landmarker = landmarker

    def set_phase(self, phase: str) -> None:
        self.landmarker.set_phase(phase)


@pytest.fixture
def live_server(tmp_path: Path):
    """Start real FastAPI/WebSocket and pipeline code on a free loopback port."""
    landmarker = ScriptedLandmarker()
    captures: list[FakeCapture] = []

    def camera_factory(config: WebConfig) -> CameraEngine:
        capture = FakeCapture()
        captures.append(capture)
        return CameraEngine(config=config.camera, capture_factory=lambda _cfg: capture)

    def detector_factory(_config: WebConfig) -> PoseDetector:
        return PoseDetector(landmarker_factory=lambda _cfg: landmarker)

    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    config = WebConfig(
        camera=CameraConfig(width=640, height=360),
        preview_width=480,
        allowed_origins=(url,),
        idle_seconds=0.15,
        actions_enabled=True,
        actions=replace(WebConfig().actions, warmup_seconds=0.25, pending_seconds=2.0),
        guidance=replace(WebConfig().guidance, stable_seconds=1.0),
        gesture=replace(WebConfig().gesture, hold_seconds=0.08, cooldown_seconds=0.2),
        dataset_path=tmp_path / "never-written.csv",
        experience_dir=tmp_path / "no-experience-dist",
    )
    runner = PipelineRunner(config, camera_factory=camera_factory, detector_factory=detector_factory)
    frontend_dir = Path(__file__).resolve().parents[2] / "frontend"
    # A scratch frontend override is used only for the TDZ regression check.
    import os
    frontend_dir = Path(os.environ.get("ML_E2E_FRONTEND_DIR", frontend_dir))
    app = create_app(runner=runner, frontend_dir=frontend_dir)

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 8
    while not server.started and time.monotonic() < deadline:
        if not thread.is_alive():
            raise RuntimeError("uvicorn exited before startup")
        time.sleep(0.02)
    if not server.started:
        server.should_exit = True
        thread.join(timeout=3)
        raise RuntimeError("uvicorn startup timed out")
    instance = LiveStudioServer(url, server, thread, landmarker)
    try:
        yield instance
    finally:
        server.should_exit = True
        thread.join(timeout=5)
        if thread.is_alive():
            runner.stop()
            thread.join(timeout=2)
