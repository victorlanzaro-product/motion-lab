"""Temporal hand gesture recognition with frame-clock holds and cooldowns."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from backend.features.hand_features import FINGER_ORDER, HandFeatures, HandFrameFeatures
from backend.vision.hand_detector import anatomical_side

GESTURE_NAMES = ("open_palm", "fist", "pinch", "point", "thumbs_up")


@dataclass(frozen=True)
class HandGestureConfig:
    hold_seconds: float = 0.25
    cooldown_seconds: float = 0.8
    min_score: float = 0.5
    pinch_enter: float = 0.35
    pinch_release: float = 0.55


@dataclass(frozen=True)
class HandGestureEvent:
    name: str
    side: Optional[str]
    frame_index: int
    timestamp: float


class _Hold:
    def __init__(self, duration: float) -> None:
        self.duration = duration
        self.started: Optional[float] = None

    def update(self, timestamp: float, active: bool) -> bool:
        if not active:
            self.started = None
            return False
        if self.started is None:
            self.started = timestamp
        return timestamp - self.started >= self.duration

    def reset(self) -> None:
        self.started = None


class _EdgeCooldown:
    def __init__(self, duration: float) -> None:
        self.duration = duration
        self.previous = False
        self.last_fired: Optional[float] = None

    def update(self, timestamp: float, stable: bool) -> bool:
        rising = stable and not self.previous
        self.previous = stable
        if not rising:
            return False
        if self.last_fired is not None and timestamp - self.last_fired < self.duration:
            return False
        self.last_fired = timestamp
        return True

    def reset(self) -> None:
        self.previous = False
        self.last_fired = None


class HandGestureEngine:
    """Consumes features in frame order; missing/low-confidence hands go silent."""

    def __init__(self, config: HandGestureConfig = HandGestureConfig()) -> None:
        if config.pinch_enter >= config.pinch_release:
            raise ValueError("pinch_enter must be less than pinch_release")
        self.config = config
        self._holds: dict[tuple[Optional[str], str], _Hold] = {}
        self._triggers: dict[tuple[Optional[str], str], _EdgeCooldown] = {}
        self._pinch_active: dict[Optional[str], bool] = {}

    def _state(self, side: Optional[str], name: str):
        key = (side, name)
        if key not in self._holds:
            self._holds[key] = _Hold(self.config.hold_seconds)
            self._triggers[key] = _EdgeCooldown(self.config.cooldown_seconds)
        return self._holds[key], self._triggers[key]

    def reset(self) -> None:
        for hold in self._holds.values():
            hold.reset()
        for trigger in self._triggers.values():
            trigger.reset()
        self._pinch_active.clear()

    @staticmethod
    def _conditions(hand: Optional[HandFeatures], pinch_active: bool) -> dict[str, bool]:
        if hand is None:
            return dict.fromkeys(GESTURE_NAMES, False)
        ext = hand.extensions
        all_known = all(ext.get(name) is not None for name in FINGER_ORDER)
        all_extended = all_known and all(ext[name] is True for name in FINGER_ORDER)
        all_flexed = all_known and all(ext[name] is False for name in FINGER_ORDER)
        point = (
            all_known
            and ext["index"] is True
            and all(ext[name] is False for name in ("thumb", "middle", "ring", "pinky"))
        )
        thumb_tip, thumb_mcp = hand.points.get(4), hand.points.get(2)
        thumb_points_up = thumb_tip is not None and thumb_mcp is not None and thumb_tip.y < thumb_mcp.y
        thumbs_up = (
            all_known
            and ext["thumb"] is True
            and all(ext[name] is False for name in ("index", "middle", "ring", "pinky"))
            and thumb_points_up
        )
        return {
            "open_palm": all_extended,
            "fist": all_flexed,
            "pinch": pinch_active,
            "point": point,
            "thumbs_up": thumbs_up,
        }

    def update(self, features: HandFrameFeatures) -> list[HandGestureEvent]:
        timestamp = features.timestamp
        by_side: dict[Optional[str], HandFeatures] = {}
        for hand in features.hands:
            side_key = anatomical_side(hand.side)
            if side_key is None:
                continue
            # Duplicate labels in one frame are not expected; avoid emitting
            # duplicate events if a malformed result contains them.
            by_side.setdefault(side_key, hand)

        sides = set(by_side) | set(self._pinch_active)
        sides.update(side for side, _ in self._holds)
        events: list[HandGestureEvent] = []
        for side in sides:
            hand = by_side.get(side)
            valid = hand is not None and hand.score >= self.config.min_score
            if valid and hand.pinch_distance is not None:
                distance = hand.pinch_distance
                if distance <= self.config.pinch_enter:
                    self._pinch_active[side] = True
                elif distance >= self.config.pinch_release:
                    self._pinch_active[side] = False
            else:
                self._pinch_active[side] = False

            conditions = self._conditions(hand if valid else None, self._pinch_active.get(side, False))
            for name in GESTURE_NAMES:
                hold, trigger = self._state(side, name)
                stable = hold.update(timestamp, conditions[name])
                if trigger.update(timestamp, stable):
                    events.append(
                        HandGestureEvent(name, side, features.frame_index, timestamp)
                    )
        return events
