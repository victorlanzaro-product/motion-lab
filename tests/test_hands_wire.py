"""Hand wire shape and launcher flag tests; no camera or network service."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from backend.features.hand_features import HandFrameFeatures, extract
from backend.gestures.hand_gestures import HandGestureConfig, HandGestureEngine
from backend.vision.hand_detector import (
    HAND_CONNECTIONS,
    DetectedHand,
    HandLandmark,
    HandsSnapshot,
    anatomical_side,
)
from backend.web.payload import hands_payload, hello_message


def test_raw_mediapipe_labels_convert_to_anatomical_sides():
    assert anatomical_side("Right") == "left"
    assert anatomical_side("Left") == "right"
    assert anatomical_side(None) is None
    assert anatomical_side("unknown") is None


def test_hand_wire_keeps_raw_coordinates_and_serializes_21_points():
    points = {
        index: HandLandmark(x=index / 100, y=index / 200, z=0.0)
        for index in range(21)
    }
    features = extract(
        HandsSnapshot(
            frame_index=4,
            timestamp=1.5,
            hands=(DetectedHand("Right", 0.98765, points),),
        )
    )

    payload = hands_payload(features)
    assert len(payload) == 1
    hand = payload[0]
    assert hand["side"] == "left"
    assert hand["score"] == 0.988
    assert set(hand["points"]) == {str(index) for index in range(21)}
    assert hand["points"]["15"] == {"x": 0.15, "y": 0.075}
    assert hand["pinch"] is not None
    assert hand["openness"] == 1.0


def test_no_detected_hands_serializes_as_an_empty_list():
    assert hands_payload(HandFrameFeatures(5, 1.0)) == []


def test_hand_gestures_use_anatomical_side_in_merged_event_convention():
    points = {index: HandLandmark(0.5, 0.5, 0.0) for index in range(21)}
    points[9] = HandLandmark(0.5, 0.6, 0.0)
    features = extract(
        HandsSnapshot(7, 2.0, (DetectedHand("Right", 0.99, points),))
    )
    events = HandGestureEngine(
        HandGestureConfig(hold_seconds=0.0, cooldown_seconds=0.0)
    ).update(features)
    assert [event.name for event in events] == ["fist", "pinch"]
    assert {event.side for event in events} == {"left"}


def test_hello_advertises_hand_topology_and_combined_gesture_names():
    assert hello_message()["hands_enabled"] is False
    hello = hello_message(hands_enabled=True)
    assert hello["hands_enabled"] is True
    assert hello["hand_connections"] == [list(edge) for edge in HAND_CONNECTIONS]
    assert len(hello["hand_connections"]) == 21
    assert {"open_palm", "fist", "pinch", "point", "thumbs_up"} <= set(
        hello["hand_gesture_names"]
    )


@pytest.mark.parametrize(("flags", "expected"), [(["--hands"], True), ([], False)])
def test_hello_web_hands_flag_sets_web_config(monkeypatch, flags, expected):
    import scripts.hello_web as hello_web

    observed = {}
    monkeypatch.setattr(hello_web, "ensure_model", lambda _path: None)
    monkeypatch.setattr(hello_web.uvicorn, "run", lambda _app, **_kwargs: None)
    monkeypatch.setattr(sys, "argv", ["hello_web.py", *flags, "--port", "8128"])
    original = hello_web.create_app

    def capture_config(config):
        observed["config"] = config
        return original(config)

    monkeypatch.setattr(hello_web, "create_app", capture_config)
    assert hello_web.main() == 0
    assert observed["config"].hands_enabled is expected


@pytest.mark.parametrize(("args", "expected"), [([], True), (["--no-hands"], False)])
def test_experience_hands_default_and_no_hands_flag(monkeypatch, tmp_path, args, expected):
    import scripts.experience as experience

    from backend.web import WebConfig

    observed = {}
    monkeypatch.setattr(experience, "ensure_model", lambda: None)
    monkeypatch.setattr(experience, "prepare_experience", lambda **_kwargs: tmp_path)
    monkeypatch.setattr(experience, "check_port_available", lambda *_args: None)
    monkeypatch.setattr(experience, "open_experience", lambda _url: None)

    def capture_app(config, frontend_dir):
        observed["config"] = config
        return SimpleNamespace(frontend_dir=frontend_dir)

    monkeypatch.setattr(experience, "get_web_components", lambda: (WebConfig, capture_app))
    monkeypatch.setattr(experience.uvicorn, "run", lambda *_args, **_kwargs: None)

    argv = ["--camera", "1", "--port", "8129", "--no-build", *args]
    assert experience.main(argv) == 0
    assert observed["config"].hands_enabled is expected
