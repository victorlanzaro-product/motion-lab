"""Hand tracking tests use synthetic landmarks and a fake VIDEO landmarker."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from backend.camera.capture import Frame
from backend.features.hand_features import extract, extract_hand
from backend.gestures.hand_gestures import HandGestureConfig, HandGestureEngine
from backend.vision.hand_detector import HandConfig, HandDetector


FINGERS = {
    "thumb": (2, 3, 4, -0.04),
    "index": (5, 6, 8, -0.025),
    "middle": (9, 10, 12, 0.0),
    "ring": (13, 14, 16, 0.025),
    "pinky": (17, 18, 20, 0.05),
}


def hand_points(extended=(), scale=1.0, pinch=False):
    """Create normalized screen points with controllable finger extension."""
    coords = [(0.0, 0.0, 0.0) for _ in range(21)]
    coords[0] = (0.0, 0.0, 0.0)
    coords[9] = (0.0, 0.10, 0.0)  # wrist -> middle MCP defines palm scale
    for name, (mcp, pip, tip, x) in FINGERS.items():
        if name == "thumb":
            coords[mcp] = (x, 0.07, 0.0)
            coords[pip] = (x - 0.025, 0.04, 0.0)
            coords[tip] = (x - 0.05, -0.04 if name in extended else 0.09, 0.0)
        else:
            coords[mcp] = (x, 0.12, 0.0)
            coords[pip] = (x, 0.04, 0.0)
            coords[tip] = (x, -0.05 if name in extended else 0.18, 0.0)
    if pinch:
        coords[4] = (-0.005, 0.12, 0.0)
        coords[8] = (0.005, 0.12, 0.0)
    return {i: SimpleNamespace(x=x * scale, y=y * scale, z=z * scale) for i, (x, y, z) in enumerate(coords)}


def make_features(extended=(), *, score=0.95, scale=1.0, pinch=False, points=None):
    hand = SimpleNamespace(
        side="Right",
        score=score,
        points=points if points is not None else hand_points(extended, scale, pinch),
    )
    return extract_hand(hand)


def frame_features(index, timestamp, hand=None):
    snapshot = SimpleNamespace(
        frame_index=index,
        timestamp=timestamp,
        hands=() if hand is None else (SimpleNamespace(
            side=hand.side,
            score=hand.score,
            points={
                i: SimpleNamespace(x=p.x, y=p.y, z=p.z)
                for i, p in hand.points.items()
            },
        ),),
    )
    return extract(snapshot)


def gesture_for(hand, name, *, frames=4, fps=30):
    engine = HandGestureEngine(HandGestureConfig(hold_seconds=0.05, cooldown_seconds=5.0))
    events = []
    for index in range(frames):
        events.extend(engine.update(frame_features(index, index / fps, hand)))
    return [event for event in events if event.name == name]


@pytest.mark.parametrize(
    ("extended", "pinch", "expected"),
    [
        (("thumb", "index", "middle", "ring", "pinky"), False, "open_palm"),
        ((), False, "fist"),
        (("thumb", "index", "middle", "ring", "pinky"), True, "pinch"),
        (("index",), False, "point"),
        (("thumb",), False, "thumbs_up"),
    ],
)
def test_each_gesture_has_a_synthetic_positive(extended, pinch, expected):
    hand = make_features(extended, pinch=pinch)
    events = gesture_for(hand, expected)
    assert len(events) == 1
    assert events[0].side == "left"  # MP Right maps to anatomical left on raw frames


@pytest.mark.parametrize(
    ("extended", "pinch", "not_expected"),
    [
        ((), False, "open_palm"),
        (("thumb", "index", "middle", "ring", "pinky"), False, "fist"),
        (("index",), False, "pinch"),
        (("thumb", "index"), False, "point"),
        (("thumb",), False, "point"),
        (("thumb", "index"), False, "thumbs_up"),
    ],
)
def test_gestures_reject_nonmatching_hand_shapes(extended, pinch, not_expected):
    assert gesture_for(make_features(extended, pinch=pinch), not_expected) == []


def test_features_are_scale_invariant_and_openness_is_bounded():
    small = make_features(("index", "middle"), scale=0.5)
    large = make_features(("index", "middle"), scale=2.0)
    assert small.extensions == large.extensions
    assert small.pinch_distance == pytest.approx(large.pinch_distance)
    assert small.openness == pytest.approx(large.openness)
    assert small.openness == 0.4
    assert 0.0 <= small.openness <= 1.0


def test_pinch_hysteresis_holds_inside_dead_band_and_releases_at_upper_edge():
    engine = HandGestureEngine(HandGestureConfig(hold_seconds=0.0, cooldown_seconds=0.0))
    close = make_features(("thumb", "index", "middle", "ring", "pinky"), pinch=True)
    # Build a distance in the hysteresis band while keeping the other joints fixed.
    points = dict(hand_points(("thumb", "index", "middle", "ring", "pinky")))
    points[4] = SimpleNamespace(x=-0.01, y=0.12, z=0.0)
    points[8] = SimpleNamespace(x=0.04, y=0.12, z=0.0)
    mid = make_features(("thumb", "index", "middle", "ring", "pinky"), points=points)
    far_points = dict(hand_points(("thumb", "index", "middle", "ring", "pinky")))
    far_points[8] = SimpleNamespace(x=0.05, y=-0.05, z=0.0)
    far = make_features(("thumb", "index", "middle", "ring", "pinky"), points=far_points)
    sequence = [close, mid, mid, far, close]
    fired = []
    for i, hand in enumerate(sequence):
        fired.extend(e.name for e in engine.update(frame_features(i, i * 0.1, hand)))
    assert fired.count("pinch") == 2  # mid holds the state; far releases it


def test_edge_hold_and_cooldown_are_frame_clocked():
    engine = HandGestureEngine(HandGestureConfig(hold_seconds=0.2, cooldown_seconds=5.0))
    hand = make_features(("thumb", "index", "middle", "ring", "pinky"))
    fired = []
    timeline = [(0.0, hand), (0.1, hand), (0.2, hand), (0.3, hand), (0.4, None),
                (0.5, hand), (0.6, hand), (0.7, hand), (0.8, hand)]
    for i, (t, value) in enumerate(timeline):
        fired.extend(e.name for e in engine.update(frame_features(i, t, value)))
    assert fired.count("open_palm") == 1


def test_missing_hand_and_low_score_never_fire_and_cancel_pending_hold():
    engine = HandGestureEngine(HandGestureConfig(hold_seconds=0.1, min_score=0.6))
    low = make_features(("thumb", "index", "middle", "ring", "pinky"), score=0.2)
    good = make_features(("thumb", "index", "middle", "ring", "pinky"))
    assert engine.update(frame_features(0, 0.0, good)) == []
    assert engine.update(frame_features(1, 0.2, None)) == []
    assert engine.update(frame_features(2, 0.3, low)) == []
    assert engine.update(frame_features(3, 0.4, good)) == []
    event = engine.update(frame_features(4, 0.51, good))
    assert [e.name for e in event] == ["open_palm"]


class FakeLandmarker:
    def __init__(self, result):
        self.result = result
        self.timestamps = []
        self.closed = False

    def detect_for_video(self, _image, timestamp):
        self.timestamps.append(timestamp)
        return self.result

    def close(self):
        self.closed = True


def make_frame(index, timestamp):
    return Frame(np.zeros((32, 48, 3), dtype=np.uint8), index=index, timestamp=timestamp)


def test_detector_maps_fake_result_without_model_download_or_camera():
    landmarks = [SimpleNamespace(x=i / 20, y=i / 30, z=-i / 100) for i in range(21)]
    result = SimpleNamespace(
        hand_landmarks=[landmarks],
        handedness=[[SimpleNamespace(category_name="Right", score=0.91)]],
    )
    fake = FakeLandmarker(result)
    detector = HandDetector(
        landmarker_factory=lambda _config: fake,
        image_factory=lambda image: image,
    )
    with detector:
        snapshot = detector.detect(make_frame(12, 1.0))
        detector.detect(make_frame(13, 1.0001))
    assert snapshot.detected
    assert snapshot.frame_index == 12
    assert snapshot.hands[0].side == "Right"  # raw MP label, not anatomical remap
    assert snapshot.hands[0].score == pytest.approx(0.91)
    assert len(snapshot.hands[0].points) == 21
    assert snapshot.hands[0].points[20].x == pytest.approx(1.0)
    assert fake.timestamps == [1000, 1001]
    assert fake.closed


def test_detector_returns_empty_snapshot_when_fake_has_no_hands():
    fake = FakeLandmarker(SimpleNamespace(hand_landmarks=[], handedness=[]))
    detector = HandDetector(
        landmarker_factory=lambda _config: fake,
        image_factory=lambda image: image,
    )
    snapshot = detector.detect(make_frame(4, 2.0))
    assert not snapshot.detected
    assert snapshot.hands == ()


def test_detector_config_never_requests_more_than_two_hands():
    with pytest.raises(ValueError, match="1 or 2"):
        HandConfig(num_hands=3)

