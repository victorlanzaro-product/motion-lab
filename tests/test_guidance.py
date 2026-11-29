"""Sprint 19 guidance contract tests using synthetic pose snapshots only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.features.features import FrameFeatures
from backend.vision.landmarks import ARM_LANDMARKS, Point, PoseLandmark, PoseSnapshot
from backend.web.guidance import GuidanceConfig, GuidanceTracker
from backend.web.payload import hello_message


CONTRACT = json.loads(
    (Path(__file__).resolve().parents[1] / "docs/sprints/19-calibration.contract.json")
    .read_text(encoding="utf-8")
)


def make_snapshot(
    timestamp: float = 0.0,
    *,
    absent: tuple[PoseLandmark, ...] = (),
    visibility: dict[PoseLandmark, float] | None = None,
    coordinates: dict[PoseLandmark, tuple[float, float]] | None = None,
) -> PoseSnapshot:
    visibility = visibility or {}
    coordinates = coordinates or {}
    points = {
        int(landmark): Point(
            *coordinates.get(landmark, (0.5, 0.5)),
            z=0.0,
            visibility=visibility.get(landmark, 0.9),
            presence=0.9,
        )
        for landmark in ARM_LANDMARKS
        if landmark not in absent
    }
    return PoseSnapshot(0, timestamp, points, {})


def make_features(timestamp: float, shoulder_width: float | None) -> FrameFeatures:
    return FrameFeatures(frame_index=0, timestamp=timestamp, shoulder_width=shoulder_width)


def run_contract_example(name: str) -> dict:
    expected = CONTRACT["examples"][name]
    tracker = GuidanceTracker()

    if name == "no_body":
        return tracker.update(PoseSnapshot.empty(0, 0.0), make_features(0.0, None), 30.0)
    if name == "partial_left_arm_out":
        snapshot = make_snapshot(
            absent=(PoseLandmark.LEFT_ELBOW, PoseLandmark.LEFT_WRIST),
            coordinates={PoseLandmark.RIGHT_WRIST: (0.99, 0.5)},
        )
        return tracker.update(snapshot, make_features(0.0, 0.21), 30.0)
    if name == "too_far":
        return tracker.update(make_snapshot(), make_features(0.0, 0.09), 30.0)
    if name == "too_close":
        snapshot = make_snapshot(coordinates={PoseLandmark.LEFT_SHOULDER: (0.5, 0.01)})
        return tracker.update(snapshot, make_features(0.0, 0.52), 30.0)

    target = {"ready_warming": 0.4, "ready_stable": 1.2, "ready_degraded": 1.5}[name]
    fps = 8.0 if name == "ready_degraded" else 30.0
    # Seed at t=0, then keep all intervals below max_gap until the target.
    tracker.update(make_snapshot(0.0), make_features(0.0, 0.24), fps)
    elapsed = 0.0
    while elapsed < target:
        elapsed = min(target, round(elapsed + 0.2, 10))
        result = tracker.update(make_snapshot(elapsed), make_features(elapsed, 0.24), fps)
    return result


@pytest.mark.parametrize("name", CONTRACT["examples"])
def test_contract_examples_match_field_by_field(name):
    actual = run_contract_example(name)
    expected = CONTRACT["examples"][name]
    assert list(actual) == list(expected)
    for field, value in expected.items():
        assert actual[field] == value, f"{name}.{field}: {actual[field]!r} != {value!r}"


def test_partial_precedes_too_close():
    tracker = GuidanceTracker()
    snapshot = make_snapshot(absent=(PoseLandmark.LEFT_WRIST,))
    result = tracker.update(snapshot, make_features(0.0, 0.8), 30.0)
    assert result["state"] == "partial"
    assert result["missing_joints"] == ["LEFT_WRIST"]


def test_edges_use_raw_unmirrored_coordinates():
    tracker = GuidanceTracker()
    snapshot = make_snapshot(coordinates={PoseLandmark.LEFT_WRIST: (0.99, 0.5)})
    result = tracker.update(snapshot, make_features(0.0, 0.24), 30.0)
    assert result["edges"] == ["right"]


def test_edge_only_partial_has_no_missing_joints():
    tracker = GuidanceTracker()
    snapshot = make_snapshot(coordinates={PoseLandmark.LEFT_WRIST: (0.99, 0.5)})
    result = tracker.update(snapshot, make_features(0.0, 0.24), 30.0)
    assert result["state"] == "partial"
    assert result["missing_joints"] == []
    assert result["edges"] == ["right"]


def test_too_far_precedes_edge_only_partial():
    tracker = GuidanceTracker()
    snapshot = make_snapshot(coordinates={PoseLandmark.LEFT_WRIST: (0.99, 0.5)})
    result = tracker.update(snapshot, make_features(0.0, 0.09), 30.0)
    assert result["state"] == "too_far"
    assert result["missing_joints"] == []
    assert result["edges"] == ["right"]


def test_missing_shoulder_width_with_detected_pose_is_partial():
    tracker = GuidanceTracker()
    result = tracker.update(make_snapshot(), make_features(0.0, None), 30.0)
    assert result["state"] == "partial"
    assert result["missing_joints"] == []
    assert result["shoulder_width"] is None


def test_multiple_edges_are_reported_in_contract_order():
    tracker = GuidanceTracker()
    snapshot = make_snapshot(coordinates={
        PoseLandmark.LEFT_SHOULDER: (0.5, 0.01),
        PoseLandmark.LEFT_ELBOW: (0.5, 0.99),
        PoseLandmark.LEFT_WRIST: (0.01, 0.5),
        PoseLandmark.RIGHT_SHOULDER: (0.99, 0.5),
    })
    result = tracker.update(snapshot, make_features(0.0, 0.24), 30.0)
    assert result["state"] == "partial"
    assert result["edges"] == ["top", "bottom", "left", "right"]


def test_edges_include_low_visibility_joints():
    tracker = GuidanceTracker(visibility_threshold=0.5)
    snapshot = make_snapshot(
        visibility={PoseLandmark.LEFT_WRIST: 0.49},
        coordinates={PoseLandmark.LEFT_WRIST: (0.99, 0.5)},
    )
    result = tracker.update(snapshot, make_features(0.0, 0.24), 30.0)
    assert result["state"] == "partial"
    assert result["missing_joints"] == ["LEFT_WRIST"]
    assert result["edges"] == ["right"]


def test_too_far_state_still_reports_edges():
    tracker = GuidanceTracker()
    snapshot = make_snapshot(coordinates={PoseLandmark.RIGHT_WRIST: (0.01, 0.5)})
    result = tracker.update(snapshot, make_features(0.0, 0.09), 30.0)
    assert result["state"] == "too_far"
    assert result["edges"] == ["left"]


def test_ready_time_is_timestamp_based_and_resets_after_gap():
    tracker = GuidanceTracker(GuidanceConfig(max_gap=0.3))
    for timestamp in (0.0, 0.2, 0.4):
        result = tracker.update(make_snapshot(timestamp), make_features(timestamp, 0.24), 30.0)
    assert result["ready_seconds"] == 0.4
    result = tracker.update(make_snapshot(0.71), make_features(0.71, 0.24), 30.0)
    assert result["ready_seconds"] == 0.0


def test_ready_time_resets_when_leaving_ready():
    tracker = GuidanceTracker()
    for timestamp in (0.0, 0.2):
        tracker.update(make_snapshot(timestamp), make_features(timestamp, 0.24), 30.0)
    away = make_snapshot(0.25, coordinates={PoseLandmark.LEFT_WRIST: (0.99, 0.5)})
    tracker.update(away, make_features(0.25, 0.24), 30.0)
    returned = tracker.update(make_snapshot(0.3), make_features(0.3, 0.24), 30.0)
    assert returned["state"] == "ready"
    assert returned["ready_seconds"] == 0.0


def test_stable_flips_at_exact_threshold():
    tracker = GuidanceTracker(GuidanceConfig(stable_seconds=0.4))
    for timestamp in (0.0, 0.2, 0.4):
        result = tracker.update(make_snapshot(timestamp), make_features(timestamp, 0.24), 30.0)
    assert result["ready_seconds"] == 0.4
    assert result["stable"] is True


@pytest.mark.parametrize(("fps", "stream"), [(10.0, "ok"), (9.99, "degraded")])
def test_fps_stream_boundary(fps, stream):
    result = GuidanceTracker().update(
        make_snapshot(), make_features(0.0, 0.24), fps
    )
    assert result["stream"] == stream


def test_reset_clears_ready_timer():
    tracker = GuidanceTracker()
    for timestamp in (0.0, 0.2):
        tracker.update(make_snapshot(timestamp), make_features(timestamp, 0.24), 30.0)
    tracker.reset()
    result = tracker.update(make_snapshot(0.4), make_features(0.4, 0.24), 30.0)
    assert result["ready_seconds"] == 0.0


def test_low_visibility_joint_is_missing():
    tracker = GuidanceTracker(visibility_threshold=0.5)
    snapshot = make_snapshot(visibility={PoseLandmark.LEFT_WRIST: 0.49})
    result = tracker.update(snapshot, make_features(0.0, 0.24), 30.0)
    assert result["state"] == "partial"
    assert result["missing_joints"] == ["LEFT_WRIST"]


def test_no_body_never_yields_idle():
    result = GuidanceTracker().update(
        PoseSnapshot.empty(0, 0.0), make_features(0.0, None), 30.0
    )
    assert result["state"] == "no_body"
    assert result["state"] != "idle"
    assert result["missing_joints"] == []
    assert result["edges"] == []
    assert result["shoulder_width"] is None


def test_custom_guidance_config_is_sent_in_hello():
    config = GuidanceConfig(stable_seconds=2.5, min_fps=15.0)
    hello = hello_message(guidance_config=config)
    assert hello["guidance"] == {
        "version": 1,
        "stable_seconds": 2.5,
        "min_fps": 15.0,
    }
