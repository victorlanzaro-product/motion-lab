"""Optional MediaPipe Hand Landmarker adapter.

The detector is explicitly opened by its caller, runs synchronously in VIDEO
mode, and returns only normalized landmark values. It never retains a frame or
any pixels. MediaPipe handedness assumes mirrored selfie input: this project
feeds RAW unmirrored frames, so the reported label is opposite the person's
anatomical hand (reported ``Left`` means anatomical right, and vice versa).
The raw MediaPipe label is preserved; callers that need anatomical sides must
swap it. Coordinates are not mirrored.
"""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Optional

import cv2

from backend.camera import Frame

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_PATH = Path("models/hand_landmarker.task")

# MediaPipe Hands topology (21 landmarks, wrist to fingertips).
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def anatomical_side(mediapipe_label: Optional[str]) -> Optional[str]:
    """Convert MP's mirrored-input label to person side for raw camera frames.

    MediaPipe reports ``Left`` for a hand on the left of an assumed mirrored
    selfie image. Our camera frames are raw/unmirrored, so those labels must be
    swapped to represent the person's anatomical side on the wire.
    """
    if not isinstance(mediapipe_label, str):
        return None
    return {"left": "right", "right": "left"}.get(mediapipe_label.lower())


class HandModelError(RuntimeError):
    """Raised when the optional hand model is unavailable or unusable."""


def ensure_model(path: Path = DEFAULT_MODEL_PATH, url: str = MODEL_URL) -> Path:
    """Download the official task model on explicit request, never on import."""
    path = Path(path)
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading hand model to {path} ...")
    try:
        urllib.request.urlretrieve(url, path)  # noqa: S310 - fixed, hardcoded https URL
    except OSError as exc:
        raise HandModelError(f"Could not download the hand model from {url}: {exc}") from exc
    return path


@dataclass(frozen=True)
class HandConfig:
    model_path: Path = DEFAULT_MODEL_PATH
    num_hands: int = 2
    min_hand_detection_confidence: float = 0.5
    min_hand_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    def __post_init__(self) -> None:
        if not 1 <= self.num_hands <= 2:
            raise ValueError("num_hands must be 1 or 2")


@dataclass(frozen=True)
class HandLandmark:
    """One normalized point from MediaPipe's 21-point hand topology."""

    x: float
    y: float
    z: float


@dataclass(frozen=True)
class DetectedHand:
    """One hand; ``side`` preserves MediaPipe's handedness label verbatim."""

    side: Optional[str]
    score: float
    points: Mapping[int, HandLandmark]


@dataclass(frozen=True)
class HandsSnapshot:
    frame_index: int
    timestamp: float
    hands: tuple[DetectedHand, ...] = ()
    inference_ms: float = 0.0

    @property
    def detected(self) -> bool:
        return bool(self.hands)

    @classmethod
    def empty(cls, frame_index: int, timestamp: float, inference_ms: float = 0.0):
        return cls(frame_index, timestamp, (), inference_ms)


def _build_landmarker(config: HandConfig):
    """Import MediaPipe lazily so this optional layer has no import-time cost."""
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python import vision

    if not Path(config.model_path).exists():
        raise HandModelError(
            f"Hand model not found at {config.model_path}. Run ensure_model() once."
        )
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(config.model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=config.num_hands,
        min_hand_detection_confidence=config.min_hand_detection_confidence,
        min_hand_presence_confidence=config.min_hand_presence_confidence,
        min_tracking_confidence=config.min_tracking_confidence,
    )
    return vision.HandLandmarker.create_from_options(options)


def _make_mp_image(rgb):
    import mediapipe as mp

    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


@dataclass
class HandDetector:
    """Frame in, plain Python snapshot out. A factory seam keeps tests offline."""

    config: HandConfig = field(default_factory=HandConfig)
    landmarker_factory: Callable[[HandConfig], object] = _build_landmarker
    image_factory: Callable[[object], object] = _make_mp_image
    _landmarker: Optional[object] = field(default=None, init=False, repr=False)
    _last_timestamp_ms: int = field(default=-1, init=False)

    def open(self) -> "HandDetector":
        if self._landmarker is None:
            self._landmarker = self.landmarker_factory(self.config)
        return self

    def close(self) -> None:
        landmarker = self._landmarker
        self._landmarker = None
        if landmarker is not None and hasattr(landmarker, "close"):
            landmarker.close()

    def __enter__(self) -> "HandDetector":
        return self.open()

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _timestamp_ms(self, frame: Frame) -> int:
        stamp = int(frame.timestamp * 1000)
        if stamp <= self._last_timestamp_ms:
            stamp = self._last_timestamp_ms + 1
        self._last_timestamp_ms = stamp
        return stamp

    def detect(self, frame: Frame) -> HandsSnapshot:
        if self._landmarker is None:
            self.open()
        rgb = cv2.cvtColor(frame.image, cv2.COLOR_BGR2RGB)
        image = self.image_factory(rgb)
        started = time.perf_counter()
        result = self._landmarker.detect_for_video(image, self._timestamp_ms(frame))
        inference_ms = (time.perf_counter() - started) * 1000

        hands = []
        landmark_sets = getattr(result, "hand_landmarks", ()) or ()
        handedness_sets = getattr(result, "handedness", ()) or ()
        for index, landmarks in enumerate(landmark_sets[: self.config.num_hands]):
            categories = handedness_sets[index] if index < len(handedness_sets) else ()
            category = categories[0] if categories else None
            side = getattr(category, "category_name", None)
            score = float(getattr(category, "score", 0.0))
            points = {
                point_index: HandLandmark(float(point.x), float(point.y), float(point.z))
                for point_index, point in enumerate(landmarks[:21])
            }
            hands.append(DetectedHand(side=side, score=score, points=points))
        if not hands:
            return HandsSnapshot.empty(frame.index, frame.timestamp, inference_ms)
        return HandsSnapshot(frame.index, frame.timestamp, tuple(hands), inference_ms)
