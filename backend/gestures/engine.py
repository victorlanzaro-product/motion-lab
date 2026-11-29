"""Gesture Engine — sustained postures and motion patterns become discrete events.

Everything upstream describes *now*: a feature row is one frame, `MotionState`
is one frame's velocity. A gesture is a claim about a stretch of time — "the
arm has been up for a while", "the wrist swung back and forth three times" —
so this file adds the last piece of temporal state in the pipeline.

Three decisions carry it:

1. **A gesture fires once, not every frame it is true.** `wrist_above_shoulder`
   stays `True` for as long as you hold your arm up; broadcasting it verbatim
   would produce dozens of identical "arm raised" events per second. Every
   gesture here is edge-triggered — it fires the instant the condition becomes
   true — and then serves a `cooldown_seconds` refractory period before it can
   fire again, the same shape Sprint 09's Event Engine will need for anything
   with a cooldown.
2. **A posture must hold before it counts.** A single noisy frame where
   `wrists_crossed` flickers `True` is not a gesture. `_Debounce` requires the
   raw condition to stay true for `hold_seconds` before it is considered
   stable — the same "dead zone" idea Sprint 04 used for velocity, applied to
   a boolean instead of a float.
3. **Missing data never fires a gesture.** A `None` from the feature layer
   means "we don't know", but a gesture is a positive claim: "the user did
   this". The engine folds `None` into "condition not met" rather than
   guessing, so an occluded wrist stays silent instead of triggering on a
   guess.

`GestureEngine` is the only stateful thing meant to be shared across frames
here, aside from the small rolling window each wave detector keeps — the same
shape `features/velocity.py` uses (`MotionTracker` plus `SignalTrack`). Rules
in `rules.py` stay pure.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

from backend.features.features import FrameFeatures
from backend.features.velocity import Direction, MotionState
from backend.gestures.rules import arm_raised, arms_crossed, arms_open, both_arms_up
from backend.vision.landmarks import Side

#: Wire/attribute names for the two arms, in the order gestures report them.
SIDES: tuple[tuple[str, Side], ...] = (("left", Side.LEFT), ("right", Side.RIGHT))


@dataclass(frozen=True)
class GestureConfig:
    """Tuning for the temporal layer.

    Defaults favour a deliberate gesture over a twitch: raising an arm quickly
    and putting it straight back down does not count.
    """

    #: How long a posture must hold before it is considered real, not noise.
    hold_seconds: float = 0.6
    #: Minimum gap between two firings of the *same* gesture.
    cooldown_seconds: float = 1.5
    #: `wrist_distance` (shoulder widths) past which the arms count as "open".
    open_threshold: float = 2.4
    #: How far back a direction reversal still counts towards a wave.
    wave_window_seconds: float = 1.5
    #: Reversals needed inside the window to call it a wave.
    wave_min_reversals: int = 3
    #: Minimum horizontal wrist speed, in shoulder widths per second, for swipes.
    swipe_speed_threshold: float = 1.0
    #: Minimum horizontal displacement for a swipe, in shoulder widths.
    swipe_min_displacement: float = 0.25
    #: Maximum span between swipe start and end, in seconds.
    swipe_window_seconds: float = 0.5
    #: Refractory period for either swipe direction, in seconds.
    swipe_cooldown_seconds: float = 0.8
    #: Clap begins with wrists farther apart than this, in shoulder widths.
    clap_open_threshold: float = 1.0
    #: Clap ends with wrists closer than this, in shoulder widths.
    clap_closed_threshold: float = 0.35
    #: Maximum duration from open to closed wrists, in seconds.
    clap_window_seconds: float = 0.4
    #: Refractory period between claps, in seconds.
    clap_cooldown_seconds: float = 0.6


@dataclass(frozen=True)
class GestureEvent:
    """One fired gesture. `side` is `None` for two-handed postures."""

    name: str
    side: Optional[str]
    frame_index: int
    timestamp: float


class _Debounce:
    """Raw bool in, stable bool out: true only after holding for `seconds`.

    Falling is immediate — a moment of "arm down" cancels the attempt outright
    rather than being averaged away, so a real drop can never be smoothed into
    a still-active gesture.
    """

    def __init__(self, seconds: float) -> None:
        self._seconds = seconds
        self._true_since: Optional[float] = None

    def update(self, timestamp: float, value: bool) -> bool:
        if not value:
            self._true_since = None
            return False
        if self._true_since is None:
            self._true_since = timestamp
        return (timestamp - self._true_since) >= self._seconds

    def reset(self) -> None:
        self._true_since = None


class _EdgeCooldown:
    """Stable bool in, fire-this-frame bool out.

    Fires once per rising edge, then serves a `seconds` refractory period so
    the same gesture cannot repeat faster than that, no matter how choppy the
    input becomes.
    """

    def __init__(self, seconds: float) -> None:
        self._seconds = seconds
        self._previous = False
        self._last_fired: Optional[float] = None

    def update(self, timestamp: float, stable: bool) -> bool:
        rising = stable and not self._previous
        self._previous = stable
        if not rising:
            return False
        if self._last_fired is not None and timestamp - self._last_fired < self._seconds:
            return False
        self._last_fired = timestamp
        return True

    def reset(self) -> None:
        self._previous = False
        self._last_fired = None


class _WaveDetector:
    """Counts direction reversals in a rolling window — the swing in a wave.

    Deliberately blind to `STILL`/`UNKNOWN`: a brief pause mid-swing (the top
    or bottom of the arc, where velocity crosses zero) must not reset the
    count the way a genuine change of mind — stopping and never reversing —
    should.
    """

    def __init__(self, config: GestureConfig) -> None:
        self._config = config
        self._last_signal: Optional[Direction] = None
        self._reversals: Deque[float] = deque()

    def update(self, timestamp: float, direction: Direction) -> bool:
        if direction in (Direction.UP, Direction.DOWN):
            if self._last_signal is not None and direction is not self._last_signal:
                self._reversals.append(timestamp)
            self._last_signal = direction

        cutoff = timestamp - self._config.wave_window_seconds
        while self._reversals and self._reversals[0] < cutoff:
            self._reversals.popleft()
        return len(self._reversals) >= self._config.wave_min_reversals

    def reset(self) -> None:
        self._last_signal = None
        self._reversals.clear()


class _SwipeDetector:
    """Detect a fast horizontal wrist displacement using the frame clock.

    Raw coordinates are unmirrored. On the mirrored display raw x decreasing
    moves the hand to screen-right, so negative velocity emits `swipe_right`.
    """

    def __init__(self, config: GestureConfig) -> None:
        self._config = config
        self._samples: Deque[tuple[float, float]] = deque()

    def update(
        self,
        timestamp: float,
        offset: Optional[float],
        velocity: Optional[float],
        direction: int,
    ) -> bool:
        if offset is None or velocity is None or timestamp < (self._samples[-1][0] if self._samples else timestamp):
            self._samples.clear()
            if offset is None or velocity is None:
                return False
        self._samples.append((timestamp, offset))
        cutoff = timestamp - self._config.swipe_window_seconds
        while len(self._samples) > 1 and self._samples[0][0] < cutoff:
            self._samples.popleft()
        displacement = direction * (offset - self._samples[0][1])
        return (
            direction * velocity >= self._config.swipe_speed_threshold
            and displacement >= self._config.swipe_min_displacement
            and timestamp - self._samples[0][0] <= self._config.swipe_window_seconds
        )

    def reset(self) -> None:
        self._samples.clear()


class _ClapDetector:
    """Detect wrists closing from the open to closed threshold in time."""

    def __init__(self, config: GestureConfig) -> None:
        self._config = config
        self._open_since: Optional[float] = None

    def update(self, timestamp: float, distance: Optional[float]) -> bool:
        if distance is None:
            self._open_since = None
            return False
        if distance > self._config.clap_open_threshold:
            self._open_since = timestamp
            return False
        if distance < self._config.clap_closed_threshold and self._open_since is not None:
            elapsed = timestamp - self._open_since
            self._open_since = None
            return 0 <= elapsed <= self._config.clap_window_seconds
        if (
            self._open_since is not None
            and timestamp - self._open_since > self._config.clap_window_seconds
        ):
            self._open_since = None
        return False

    def reset(self) -> None:
        self._open_since = None


class GestureEngine:
    """Feed it `FrameFeatures` and `MotionState` in order; it answers what
    happened.

    Six gestures in V1: arm raised and wave, each per side, plus the
    two-handed postures arms crossed and arms open.
    """

    def __init__(self, config: GestureConfig = GestureConfig()) -> None:
        self.config = config
        self._holds = {
            "left_arm_raised": _Debounce(config.hold_seconds),
            "right_arm_raised": _Debounce(config.hold_seconds),
            "arms_crossed": _Debounce(config.hold_seconds),
            "arms_open": _Debounce(config.hold_seconds),
            "both_arms_up": _Debounce(config.hold_seconds),
        }
        self._triggers = {
            key: _EdgeCooldown(config.cooldown_seconds)
            for key in (
                "left_arm_raised",
                "right_arm_raised",
                "arms_crossed",
                "arms_open",
                "left_wave",
                "right_wave",
                "both_arms_up",
            )
        }
        for name in ("left", "right"):
            for direction in ("swipe_left", "swipe_right"):
                self._triggers[f"{name}_{direction}"] = _EdgeCooldown(
                    config.swipe_cooldown_seconds
                )
        self._triggers["clap"] = _EdgeCooldown(config.clap_cooldown_seconds)
        self._waves = {"left": _WaveDetector(config), "right": _WaveDetector(config)}
        self._swipes = {
            f"{name}_{direction}": _SwipeDetector(config)
            for name, _side in SIDES
            for direction in ("swipe_left", "swipe_right")
        }
        self._clap = _ClapDetector(config)

    def reset(self) -> None:
        """Drop all temporal state.

        Called when nobody is watching (mirrors `MotionTracker.reset()`): a
        gesture half-completed off-screen must not complete the instant a
        viewer reconnects, and — because the process clock keeps advancing
        while frames are not being fed in — a stale hold left un-reset would
        otherwise look like it had been held for the entire idle gap.
        """
        for hold in self._holds.values():
            hold.reset()
        for trigger in self._triggers.values():
            trigger.reset()
        for wave in self._waves.values():
            wave.reset()
        for swipe in self._swipes.values():
            swipe.reset()
        self._clap.reset()

    def update(self, features: FrameFeatures, motion: MotionState) -> list[GestureEvent]:
        t = features.timestamp
        events: list[GestureEvent] = []

        for name, side in SIDES:
            raise_key = f"{name}_arm_raised"
            # bool(None) -> False: an occluded wrist folds into "not raised".
            stable = self._holds[raise_key].update(t, bool(arm_raised(features, side)))
            if self._triggers[raise_key].update(t, stable):
                events.append(GestureEvent("arm_raised", name, features.frame_index, t))

            wave_key = f"{name}_wave"
            active = self._waves[name].update(t, motion.arm(side).direction)
            if self._triggers[wave_key].update(t, active):
                events.append(GestureEvent("wave", name, features.frame_index, t))

        crossed = self._holds["arms_crossed"].update(t, bool(arms_crossed(features)))
        if self._triggers["arms_crossed"].update(t, crossed):
            events.append(GestureEvent("arms_crossed", None, features.frame_index, t))

        open_ = self._holds["arms_open"].update(
            t, bool(arms_open(features, self.config.open_threshold))
        )
        if self._triggers["arms_open"].update(t, open_):
            events.append(GestureEvent("arms_open", None, features.frame_index, t))

        both_up = self._holds["both_arms_up"].update(t, bool(both_arms_up(features)))
        if self._triggers["both_arms_up"].update(t, both_up):
            events.append(GestureEvent("both_arms_up", None, features.frame_index, t))

        # velocity_x is positive as raw x increases. Mirroring reverses that
        # direction, so positive means swipe_left on screen and negative means
        # swipe_right. The event side remains the anatomical wrist side.
        for name, side in SIDES:
            arm_motion = motion.arm(side)
            offset = getattr(features, f"{name}_wrist_offset_x")
            for gesture_name, direction in (("swipe_left", 1), ("swipe_right", -1)):
                key = f"{name}_{gesture_name}"
                active = self._swipes[key].update(
                    t, offset, arm_motion.velocity_x, direction
                )
                if self._triggers[key].update(t, active):
                    events.append(GestureEvent(gesture_name, name, features.frame_index, t))

        clap = self._clap.update(t, features.wrist_distance)
        if self._triggers["clap"].update(t, clap):
            events.append(GestureEvent("clap", None, features.frame_index, t))

        return events
