from backend.features import ArmMotion, Direction, FrameFeatures, MotionState
from backend.features import MotionConfig, MotionTracker, extract
from backend.gestures import GestureConfig, GestureEngine
from backend.vision.landmarks import Point, PoseSnapshot


def update(engine, t, index, **kwargs):
    left_vx = kwargs.pop("_left_vx", None)
    right_vx = kwargs.pop("_right_vx", None)
    features = FrameFeatures(frame_index=index, timestamp=t, **kwargs)
    motion = MotionState(
        frame_index=index,
        timestamp=t,
        left=ArmMotion(velocity_x=left_vx, direction=Direction.UNKNOWN),
        right=ArmMotion(velocity_x=right_vx, direction=Direction.UNKNOWN),
    )
    return engine.update(features, motion)


def test_both_arms_up_requires_hold_and_both_joints():
    engine = GestureEngine(GestureConfig(hold_seconds=0.1))
    assert update(engine, 0, 0, left_wrist_above_shoulder=True, right_wrist_above_shoulder=True) == []
    fired = update(engine, 0.11, 1, left_wrist_above_shoulder=True, right_wrist_above_shoulder=True)
    assert [e.name for e in fired].count("both_arms_up") == 1
    assert update(engine, 0.15, 2, left_wrist_above_shoulder=True, right_wrist_above_shoulder=True) == []
    missing = GestureEngine(GestureConfig(hold_seconds=0))
    assert "both_arms_up" not in [
        event.name for event in update(missing, 0, 0, left_wrist_above_shoulder=True, right_wrist_above_shoulder=None)
    ]


def test_both_arms_up_edge_cooldown_prevents_repeating_a_held_pose():
    engine = GestureEngine(GestureConfig(hold_seconds=0.0, cooldown_seconds=2.0))
    names = []
    for i, t in enumerate((0.0, 0.1, 0.2)):
        names.extend(
            event.name
            for event in update(
                engine,
                t,
                i,
                left_wrist_above_shoulder=True,
                right_wrist_above_shoulder=True,
            )
        )
    assert names.count("both_arms_up") == 1


def _swipe(positive_raw_x, *, speed=1.5, config=None):
    engine = GestureEngine(config or GestureConfig(swipe_speed_threshold=1.0))
    out = []
    # Warm a valid trajectory, then move by 0.3 shoulder widths in 0.2 s.
    for i, (t, x) in enumerate(((0.0, 0.0), (0.1, 0.02), (0.2, 0.3 if positive_raw_x else -0.3))):
        out.extend(update(engine, t, i, left_wrist_offset_x=x, _left_vx=(speed if positive_raw_x else -speed)))
    return engine, out


def test_mirrored_swipe_directions_follow_raw_coordinate_sign():
    _, left = _swipe(True)
    _, right = _swipe(False)
    assert [(e.name, e.side) for e in left] == [("swipe_left", "left")]
    assert [(e.name, e.side) for e in right] == [("swipe_right", "left")]


def test_swipe_screen_direction_is_derived_from_raw_landmark_coordinates():
    """Moving raw x down maps to screen-right after the client's mirror."""
    engine = GestureEngine(GestureConfig(swipe_speed_threshold=1.0))
    tracker = MotionTracker(MotionConfig(min_samples=4, min_span=0.08, window_seconds=0.4))
    fired = []
    for index in range(6):
        t = index * 0.1
        points = {
            11: Point(0.6, 0.4, 0, 1), 12: Point(0.4, 0.4, 0, 1),
            13: Point(0.65, 0.5, 0, 1), 14: Point(0.35, 0.5, 0, 1),
            15: Point(0.7 - index * 0.04, 0.6, 0, 1), 16: Point(0.3, 0.6, 0, 1),
        }
        features = extract(PoseSnapshot(index, t, points, {}))
        fired.extend(engine.update(features, tracker.update(features)))
    assert [(event.name, event.side) for event in fired] == [("swipe_right", "left")]


def test_swipe_speed_and_missing_joint_are_required():
    _, slow = _swipe(True, speed=0.5)
    assert slow == []
    engine = GestureEngine(GestureConfig(swipe_speed_threshold=0.1))
    update(engine, 0, 0, left_wrist_offset_x=0.0, _left_vx=1.0)
    update(engine, 0.1, 1, left_wrist_offset_x=None, _left_vx=1.0)
    assert update(engine, 0.2, 2, left_wrist_offset_x=0.3, _left_vx=1.0) == []


def test_swipe_is_edge_triggered_and_cooldown_applies():
    engine = GestureEngine(GestureConfig(swipe_speed_threshold=0.1, swipe_cooldown_seconds=0.8))
    out = []
    for i, (t, x) in enumerate(((0, 0), (.1, .01), (.2, .3), (.3, .31), (.4, .32))):
        out.extend(update(engine, t, i, left_wrist_offset_x=x, _left_vx=1.0))
    assert [event.name for event in out] == ["swipe_left"]
    update(engine, .5, 5, left_wrist_offset_x=None, _left_vx=None)
    for i, (t, x) in enumerate(((.6, 0), (.7, .01), (.8, .3)), start=6):
        out.extend(update(engine, t, i, left_wrist_offset_x=x, _left_vx=1.0))
    assert [event.name for event in out] == ["swipe_left"]


def test_clap_requires_fast_close_and_cooldown():
    config = GestureConfig(clap_cooldown_seconds=0.6)
    engine = GestureEngine(config)
    assert update(engine, 0, 0, wrist_distance=1.2) == []
    assert [e.name for e in update(engine, .2, 1, wrist_distance=.3)] == ["clap"]
    assert update(engine, .3, 2, wrist_distance=.3) == []
    update(engine, .4, 3, wrist_distance=1.2)
    assert update(engine, .6, 4, wrist_distance=.3) == []  # cooldown
    update(engine, 1.0, 5, wrist_distance=1.2)
    assert [e.name for e in update(engine, 1.2, 6, wrist_distance=.3)] == ["clap"]


def test_clap_too_slow_or_missing_wrist_does_not_fire():
    engine = GestureEngine()
    update(engine, 0, 0, wrist_distance=1.2)
    assert update(engine, .41, 1, wrist_distance=.3) == []
    update(engine, 1, 2, wrist_distance=1.2)
    assert update(engine, 1.1, 3, wrist_distance=None) == []
    assert update(engine, 1.2, 4, wrist_distance=.3) == []


def test_wave_is_emitted_with_default_schema_one_engine_settings():
    engine = GestureEngine()
    out = []
    for i, direction in enumerate((Direction.UP, Direction.DOWN, Direction.UP, Direction.DOWN)):
        t = i * 0.2
        features = FrameFeatures(frame_index=i, timestamp=t)
        motion = MotionState(frame_index=i, timestamp=t, left=ArmMotion(direction=direction))
        out.extend(engine.update(features, motion))
    assert [(event.name, event.side) for event in out] == [("wave", "left")]

