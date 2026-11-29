"""Timestamp-driven action state machine with no runtime or camera dependencies."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Optional

ACTIONS: tuple[str, ...] = ("mark", "toggle_freeze", "toggle_panel")
DEFAULT_MAPPING: Mapping[str, str] = MappingProxyType(
    {
        "arm_raised": "mark",
        "arms_crossed": "toggle_freeze",
        "arms_open": "toggle_panel",
    }
)


@dataclass(frozen=True)
class ActionConfig:
    mapping: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_MAPPING))
    warmup_seconds: float = 1.0
    pending_seconds: float = 0.8
    cooldown_seconds: float = 2.0
    armed_timeout_seconds: float = 60.0
    max_gap: float = 0.30

    def __post_init__(self) -> None:
        mapping = dict(self.mapping)
        unknown = {action for action in mapping.values() if action not in ACTIONS}
        if unknown:
            raise ValueError(f"unknown action(s): {', '.join(sorted(unknown))}")
        object.__setattr__(self, "mapping", MappingProxyType(mapping))


class ActionEngine:
    """Apply gesture actions using pipeline timestamps supplied by the caller."""

    def __init__(self, config: ActionConfig = ActionConfig()) -> None:
        self.config = config
        self._mode = "disarmed"
        self._pending: dict[str, object] | None = None
        self._warming_until: float | None = None
        self._cooldown_until: float | None = None
        self._expires_at: float | None = None
        self._last_reason: str | None = None
        self._last_timestamp: float | None = None

    @property
    def mode(self) -> str:
        return self._mode

    def arm(self, now: float) -> None:
        now = float(now)
        self._last_timestamp = now
        self._expires_at = now + self.config.armed_timeout_seconds
        if self._mode == "disarmed":
            self._mode = "warming"
            self._warming_until = now + self.config.warmup_seconds
            self._cooldown_until = None
            self._pending = None
            self._last_reason = None

    def disarm(self, now: float, reason: str = "user") -> list[dict]:
        now = float(now)
        outcomes: list[dict] = []
        if self._pending is not None:
            cancel_reason = "disarm" if reason == "user" else reason
            outcomes.append(self._cancel_pending(now, cancel_reason))
        self._mode = "disarmed"
        self._pending = None
        self._warming_until = None
        self._cooldown_until = None
        self._expires_at = None
        self._last_reason = reason
        self._last_timestamp = now
        return outcomes

    def cancel(self, now: float) -> list[dict]:
        now = float(now)
        if self._pending is None:
            self._last_timestamp = now
            return []
        outcome = self._cancel_pending(now, "user")
        self._mode = "armed"
        self._warming_until = None
        self._cooldown_until = None
        self._last_timestamp = now
        return [outcome]

    def update(
        self,
        *,
        timestamp: float,
        gestures: Sequence[str],
        guidance_state: Optional[str],
        stream: str,
    ) -> list[dict]:
        timestamp = float(timestamp)
        outcomes: list[dict] = []

        if (
            self._last_timestamp is not None
            and timestamp - self._last_timestamp > self.config.max_gap
        ):
            if self._pending is not None:
                outcomes.append(self._cancel_pending(timestamp, "gap"))
            if self._mode in {"warming", "armed", "pending", "cooldown"}:
                self._mode = "warming"
                self._pending = None
                self._warming_until = timestamp + self.config.warmup_seconds
                self._cooldown_until = None

        if self._expires_at is not None and timestamp >= self._expires_at:
            if self._pending is not None:
                outcomes.append(self._cancel_pending(timestamp, "timeout"))
            self._mode = "disarmed"
            self._pending = None
            self._warming_until = None
            self._cooldown_until = None
            self._expires_at = None
            self._last_reason = "timeout"

        if self._mode == "warming" and self._warming_until is not None:
            if timestamp >= self._warming_until:
                self._mode = "armed"
                self._warming_until = None
        elif self._mode == "cooldown" and self._cooldown_until is not None:
            if timestamp >= self._cooldown_until:
                self._mode = "armed"
                self._cooldown_until = None

        if self._mode == "pending" and self._pending is not None:
            if guidance_state != "ready":
                outcomes.append(self._cancel_pending(timestamp, "not_ready"))
                self._mode = "armed"
            elif stream == "degraded":
                outcomes.append(self._cancel_pending(timestamp, "degraded"))
                self._mode = "armed"
            elif timestamp >= float(self._pending["commit_at"]):
                pending = self._pending
                outcomes.append(
                    self._event(
                        "committed",
                        str(pending["action"]),
                        str(pending["gesture"]),
                        None,
                        timestamp,
                    )
                )
                self._pending = None
                self._mode = "cooldown"
                self._cooldown_until = timestamp + self.config.cooldown_seconds
                self._expires_at = timestamp + self.config.armed_timeout_seconds

        for gesture in gestures:
            action = self.config.mapping.get(gesture)
            if action is None:
                outcomes.append(self._event("ignored", None, gesture, "unmapped", timestamp))
            elif guidance_state != "ready":
                outcomes.append(self._event("ignored", action, gesture, "not_ready", timestamp))
            elif stream != "ok":
                outcomes.append(self._event("ignored", action, gesture, "degraded", timestamp))
            elif self._mode != "armed":
                outcomes.append(self._event("ignored", action, gesture, self._mode, timestamp))
            else:
                self._pending = {
                    "action": action,
                    "gesture": gesture,
                    "commit_at": timestamp + self.config.pending_seconds,
                }
                self._mode = "pending"

        self._last_timestamp = timestamp
        return outcomes

    def status(self) -> dict:
        pending = None
        if self._pending is not None:
            pending = {
                "action": self._pending["action"],
                "gesture": self._pending["gesture"],
                "commit_at": _wire_time(float(self._pending["commit_at"])),
            }
        return {
            "type": "action_status",
            "enabled": True,
            "mode": self._mode,
            "pending": pending,
            "warming_until": _wire_optional(self._warming_until),
            "cooldown_until": _wire_optional(self._cooldown_until),
            "expires_at": _wire_optional(self._expires_at),
            "last_reason": self._last_reason,
        }

    def _cancel_pending(self, now: float, reason: str) -> dict:
        assert self._pending is not None
        pending = self._pending
        self._pending = None
        return self._event(
            "cancelled",
            str(pending["action"]),
            str(pending["gesture"]),
            reason,
            now,
        )

    @staticmethod
    def _event(
        outcome: str,
        action: str | None,
        gesture: str,
        reason: str | None,
        timestamp: float,
    ) -> dict:
        return {
            "type": "action_event",
            "outcome": outcome,
            "action": action,
            "gesture": gesture,
            "reason": reason,
            "timestamp": _wire_time(timestamp),
        }


def _wire_time(timestamp: float) -> float:
    return round(timestamp, 3)


def _wire_optional(timestamp: float | None) -> float | None:
    return None if timestamp is None else _wire_time(timestamp)
