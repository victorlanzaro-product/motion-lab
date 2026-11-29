"""Pure server-side guidance signals for Sprint 19 calibration.

The shoulder-width limits are uncalibrated heuristics and must be checked with
the target camera setup before they are treated as reliable distance limits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from backend.features.features import FrameFeatures
from backend.vision.landmarks import ARM_LANDMARKS, PoseSnapshot


@dataclass(frozen=True)
class GuidanceConfig:
    """Tunable thresholds for the local, non-persisted framing guidance."""

    margin: float = 0.03
    shoulder_width_min: float = 0.12
    shoulder_width_max: float = 0.45
    stable_seconds: float = 1.0
    max_gap: float = 0.30
    min_fps: float = 10.0


class GuidanceTracker:
    """Calculate framing guidance from pose signals, without camera or ML APIs."""

    def __init__(
        self,
        config: GuidanceConfig | None = None,
        *,
        visibility_threshold: float = 0.5,
    ) -> None:
        self.config = config or GuidanceConfig()
        self.visibility_threshold = visibility_threshold
        self._ready_since: float | None = None
        self._last_timestamp: float | None = None

    def reset(self) -> None:
        """Clear temporal continuity, for example when the stream has no viewers."""
        self._ready_since = None
        self._last_timestamp = None

    def update(
        self,
        snapshot: PoseSnapshot,
        features: FrameFeatures,
        fps: float,
    ) -> dict[str, Any]:
        """Return the version 1 guidance payload for one frame.

        Shoulder-width boundaries are uncalibrated heuristics, not camera-
        validated distance measurements.
        """
        edges: set[str] = set()
        missing: list[str] = []
        if snapshot.detected:
            for landmark in ARM_LANDMARKS:
                point = (
                    snapshot.point(landmark)
                    if hasattr(snapshot, "point")
                    else None
                )
                if point is None or point.visibility < self.visibility_threshold:
                    missing.append(landmark.name)
                if point is None:
                    continue
                if point.y < self.config.margin:
                    edges.add("top")
                if point.y > 1 - self.config.margin:
                    edges.add("bottom")
                if point.x < self.config.margin:
                    edges.add("left")
                if point.x > 1 - self.config.margin:
                    edges.add("right")

        edge_order = [edge for edge in ("top", "bottom", "left", "right") if edge in edges]
        shoulder_width = (
            round(features.shoulder_width, 3)
            if features.shoulder_width is not None
            else None
        )

        if not snapshot.detected:
            state = "no_body"
            missing = []
            edge_order = []
            shoulder_width = None
        elif missing or shoulder_width is None:
            state = "partial"
        elif shoulder_width < self.config.shoulder_width_min:
            state = "too_far"
        elif shoulder_width > self.config.shoulder_width_max:
            state = "too_close"
        elif edges:
            state = "partial"
        else:
            state = "ready"

        timestamp = snapshot.timestamp
        if (
            self._last_timestamp is not None
            and timestamp - self._last_timestamp > self.config.max_gap
        ):
            self._ready_since = None

        if state == "ready":
            if self._ready_since is None:
                self._ready_since = timestamp
            ready_seconds = round(max(0.0, timestamp - self._ready_since), 2)
        else:
            self._ready_since = None
            ready_seconds = 0.0
        self._last_timestamp = timestamp

        return {
            "version": 1,
            "state": state,
            "missing_joints": missing,
            "edges": edge_order,
            "shoulder_width": shoulder_width,
            "ready_seconds": ready_seconds,
            "stable": ready_seconds >= self.config.stable_seconds,
            "stream": "degraded" if fps < self.config.min_fps else "ok",
        }
