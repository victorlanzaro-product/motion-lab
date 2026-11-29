from backend.vision.landmarks import (
    BODY_CONNECTIONS,
    BODY_LANDMARKS,
    Point,
    PoseSnapshot,
)
from backend.features import FrameFeatures, MotionState
from backend.features.velocity import Trail
from backend.web.payload import body_payload, frame_message, hello_message


def test_body_payload_matches_contract_partial_example_and_excludes_face_detail():
    points = {
        0: Point(0.51234, 0.23124, 0, 0.9876),
        1: Point(0.1, 0.2, 0, 1),
        10: Point(0.3, 0.4, 0, 1),
        11: Point(0.60124, 0.40234, 0, 0.9812),
        15: Point(0.70124, 0.68234, 0, 0.8812),
        25: Point(0.565, 0.97, 0, 0.21),
    }
    snapshot = PoseSnapshot(120, 4.0, points, {})
    assert body_payload(snapshot) == {
        "0": {"x": 0.5123, "y": 0.2312, "v": 0.988},
        "11": {"x": 0.6012, "y": 0.4023, "v": 0.981},
        "15": {"x": 0.7012, "y": 0.6823, "v": 0.881},
        "25": {"x": 0.565, "y": 0.97, "v": 0.21},
    }
    assert body_payload(PoseSnapshot.empty(121, 4.1)) == {}


def test_hello_advertises_contract_body_and_gesture_order():
    hello = hello_message()
    assert hello["body_landmarks"] == [int(lm) for lm in BODY_LANDMARKS]
    assert hello["body_landmarks"] == [0, *range(11, 33)]
    assert all(index not in hello["body_landmarks"] for index in range(1, 11))
    assert hello["body_connections"] == [[int(a), int(b)] for a, b in BODY_CONNECTIONS]
    assert hello["experience_version"] == 1
    assert hello["gesture_names"] == [
        "arm_raised", "wave", "arms_crossed", "arms_open", "both_arms_up",
        "swipe_left", "swipe_right", "clap",
    ]


def test_frame_body_is_present_and_empty_when_pose_is_absent():
    snapshot = PoseSnapshot(1, 0.1, {0: Point(0.51234, 0.23124, 0, 0.99)}, {})
    def build(snapshot):
        return frame_message(
            snapshot=snapshot,
            features=FrameFeatures(snapshot.frame_index, snapshot.timestamp),
            motion=MotionState(snapshot.frame_index, snapshot.timestamp),
            preview={"format": "jpeg"},
            fps=30,
            trails={"left": Trail(), "right": Trail()},
            guidance={},
        )

    assert build(snapshot)["body"] == {"0": {"x": 0.5123, "y": 0.2312, "v": 0.99}}
    assert build(PoseSnapshot.empty(2, 0.2))["body"] == {}

