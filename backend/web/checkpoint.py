"""Privacy-preserving aggregation for the human camera checkpoint.

This module accepts wire messages but retains only counts, durations, and the
small action/gesture labels needed to infer action outcomes. In particular,
frame payloads (pixels, landmarks, face signals, and trails) are never copied.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Mapping


def _gesture_name(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        name = value.get("name")
        return name if isinstance(name, str) else None
    return None


class SegmentAggregator:
    """Aggregate one step's frame and broadcast action status stream."""

    def __init__(self) -> None:
        self.frames = 0
        self.fps_sum = 0.0
        self.fps_count = 0
        self.detected_frames = 0
        self.guidance_seconds: Counter[str] = Counter()
        self.gesture_counts: Counter[str] = Counter()
        self.time_to_first_stable: float | None = None
        self.committed_actions: list[dict[str, Any]] = []
        self.cancelled_actions: list[dict[str, Any]] = []
        self._first_frame_timestamp: float | None = None
        self._last_frame_timestamp: float | None = None
        self._last_guidance_state: str | None = None
        self._last_action_mode: str | None = None
        self._pending: dict[str, Any] | None = None
        self._last_reason: str | None = None

    def observe(self, message: Mapping[str, Any]) -> None:
        """Consume a message without retaining it or any unneeded wire fields."""
        kind = message.get("type")
        if kind == "frame":
            self._observe_frame(message)
        elif kind == "action_status":
            self._observe_action_status(message)

    def _observe_frame(self, message: Mapping[str, Any]) -> None:
        self.frames += 1
        detected = message.get("detected")
        if detected is True:
            self.detected_frames += 1
        fps = message.get("fps")
        if isinstance(fps, (int, float)) and not isinstance(fps, bool):
            self.fps_sum += float(fps)
            self.fps_count += 1

        timestamp = message.get("timestamp")
        timestamp = float(timestamp) if isinstance(timestamp, (int, float)) else None
        guidance = message.get("guidance")
        guidance = guidance if isinstance(guidance, Mapping) else {}
        state = guidance.get("state")
        state = state if isinstance(state, str) else "unknown"
        if timestamp is not None:
            if self._first_frame_timestamp is None:
                self._first_frame_timestamp = timestamp
            if self._last_frame_timestamp is not None and timestamp >= self._last_frame_timestamp:
                self.guidance_seconds[self._last_guidance_state or "unknown"] += (
                    timestamp - self._last_frame_timestamp
                )
            self._last_frame_timestamp = timestamp
            self._last_guidance_state = state
            if guidance.get("stable") is True and self.time_to_first_stable is None:
                self.time_to_first_stable = max(0.0, timestamp - self._first_frame_timestamp)

        gestures = message.get("gestures")
        if isinstance(gestures, (list, tuple)):
            for gesture in gestures:
                name = _gesture_name(gesture)
                if name:
                    self.gesture_counts[name] += 1

    def _observe_action_status(self, message: Mapping[str, Any]) -> None:
        mode = message.get("mode")
        mode = mode if isinstance(mode, str) else None
        reason = message.get("last_reason")
        if isinstance(reason, str) and reason:
            self._last_reason = reason

        pending = message.get("pending")
        current_pending: dict[str, Any] | None = None
        if isinstance(pending, Mapping):
            current_pending = {
                key: pending[key]
                for key in ("action", "gesture")
                if isinstance(pending.get(key), str)
            }

        if mode == "pending" and current_pending:
            self._pending = current_pending
        elif self._last_action_mode == "pending" and self._pending:
            outcome = dict(self._pending)
            if mode == "cooldown":
                self.committed_actions.append(outcome)
                self._last_reason = None
            elif mode in {"armed", "disarmed", "warming"}:
                if self._last_reason:
                    outcome["reason"] = self._last_reason
                self.cancelled_actions.append(outcome)
            self._pending = None

        self._last_action_mode = mode

    def result(self, *, duration_seconds: float = 0.0) -> dict[str, Any]:
        """Return JSON-safe aggregates only; no incoming message is included."""
        elapsed = max(0.0, float(duration_seconds))
        return {
            "frames": self.frames,
            "fps_mean": round(self.fps_sum / self.fps_count, 2) if self.fps_count else None,
            "detected_percent": round(100 * self.detected_frames / self.frames, 1) if self.frames else None,
            "guidance_seconds": {
                state: round(seconds, 3) for state, seconds in sorted(self.guidance_seconds.items())
            },
            "time_to_first_stable_seconds": (
                round(self.time_to_first_stable, 3) if self.time_to_first_stable is not None else None
            ),
            "gesture_counts": dict(sorted(self.gesture_counts.items())),
            "committed_actions": [dict(action) for action in self.committed_actions],
            "cancelled_actions": [dict(action) for action in self.cancelled_actions],
            "duration_seconds": round(elapsed, 1),
        }


def render_markdown(steps: list[Mapping[str, Any]], *, timestamp: str) -> str:
    """Render the human-readable per-step checkpoint summary."""
    lines = [
        "# Resultado do checkpoint de câmera",
        "",
        f"Início (UTC): {timestamp}",
        "",
        "| Etapa | Esperado (roteiro) | Observado | Ações confirmadas | Notas |",
        "|---|---|---|---|---|",
    ]
    for step in steps:
        result = step.get("aggregates", {})
        if step.get("skipped"):
            observed = "Pulada"
        else:
            observed = (
                f"{result.get('frames', 0)} frames; fps médio {result.get('fps_mean')}; "
                f"detectado {result.get('detected_percent')}%; guidance "
                f"{result.get('guidance_seconds', {})}; estável em "
                f"{result.get('time_to_first_stable_seconds')} s; gestos "
                f"{result.get('gesture_counts', {})}"
            )
            cancelled = result.get("cancelled_actions", [])
            if cancelled:
                observed += f"; canceladas {cancelled}"
        committed = result.get("committed_actions", [])
        lines.append(
            "| " + " | ".join(
                _table_cell(str(value))
                for value in (
                    step.get("id", ""),
                    step.get("expected", ""),
                    observed,
                    str(committed) if committed else "—",
                    step.get("notes", "") or "—",
                )
            ) + " |"
        )
    lines.append("")
    return "\n".join(lines)


def _table_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")
