"""Replay the offline Sprint 22 body and hand gesture catalog.

The catalog contains feature-level synthetic frames, not camera images. Every
frame is sent through the production GestureEngine and HandGestureEngine with
an explicit 30 fps frame clock.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend.features.features import FrameFeatures
from backend.features.hand_features import FINGER_ORDER, HandFeatures, HandFrameFeatures
from backend.features.velocity import ArmMotion, Direction, MotionState
from backend.gestures import GestureConfig, GestureEngine
from backend.gestures.hand_gestures import HandGestureConfig, HandGestureEngine

CATALOG_PATH = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "gestures_v2" / "scenarios.json"
POSES = {
    "open_palm": dict.fromkeys(FINGER_ORDER, True),
    "fist": dict.fromkeys(FINGER_ORDER, False),
    "point": {"thumb": False, "index": True, "middle": False, "ring": False, "pinky": False},
    "thumbs_up": {"thumb": True, "index": False, "middle": False, "ring": False, "pinky": False},
}


@dataclass(frozen=True)
class Frame:
    t: float
    body: dict[str, Any]
    motion: dict[str, Any]
    hands: list[dict[str, Any]]


@dataclass
class Result:
    name: str
    expected: list[tuple[str, str | None, float]]
    got: list[tuple[str, str | None, float]]
    unexpected: list[tuple[str, str | None, float]] = field(default_factory=list)
    missing: list[tuple[str, str | None, float]] = field(default_factory=list)
    finding: str | None = None

    @property
    def ok(self) -> bool:
        return not (self.unexpected or self.missing)


def _hands(specs: list[dict], index: int, t: float) -> tuple[HandFeatures, ...]:
    result = []
    for item in specs:
        pose = item.get("pose")
        extensions = item.get("extensions", POSES.get(pose, {}))
        # Catalog sides are anatomical person sides; HandGestureEngine accepts
        # MediaPipe's mirrored-input side label and performs this swap itself.
        side = {"left": "right", "right": "left"}.get(item.get("side", "left"), item.get("side"))
        points = {4: _point(item.get("thumb_y", 0.4)), 2: _point(item.get("thumb_mcp_y", 0.6))}
        result.append(HandFeatures(
            side=side, score=float(item.get("score", 1.0)),
            frame_index=index, timestamp=t, palm_size=1.0,
            extensions=extensions, pinch_distance=item.get("pinch"), openness=None,
            points=points,
        ))
    return tuple(result)


def _point(y: float):
    from backend.vision.hand_detector import HandLandmark
    return HandLandmark(0.0, float(y), 0.0)


def expand(steps: list[dict]) -> list[Frame]:
    frames: list[Frame] = []
    previous_body: dict[str, Any] = {}
    previous_motion: dict[str, Any] = {}
    previous_hands: list[dict[str, Any]] = []
    last_t = 0.0
    for step in steps:
        start = float(step.get("t", step.get("from", last_t)))
        end = float(step.get("to", start))
        body = dict(step.get("body", previous_body))
        motion = dict(step.get("motion", previous_motion))
        hands = list(step.get("hands", previous_hands))
        if "move" in step:
            end_body = dict(step.get("move", {}))
            count = max(1, round((end - start) * 30))
            for i in range(1, count + 1):
                t = round(start + (end - start) * i / count, 6)
                fraction = i / count
                sample = dict(body)
                for key, target in end_body.items():
                    initial = float(body.get(key, 0.0))
                    sample[key] = initial + (float(target) - initial) * fraction
                dt = (end - start) / count
                move_motion = dict(motion)
                for key in end_body:
                    if key.endswith("wrist_offset_x"):
                        side = key.split("_", 1)[0]
                        before = float(body.get(key, 0.0))
                        move_motion[f"{side}_velocity_x"] = (float(end_body[key]) - before) / (end - start)
                frames.append(Frame(t, sample, move_motion, hands))
            body = end_body | body
            body.update(end_body)
            last_t = end
        elif "from" in step:
            fps = float(step.get("fps", 30))
            count = int((end - start) * fps + 1e-8)
            for i in range(count + 1):
                frames.append(Frame(round(start + i / fps, 6), body, motion, hands))
            last_t = end
        else:
            frames.append(Frame(start, body, motion, hands))
            last_t = start
        previous_body, previous_motion, previous_hands = body, motion, hands
    if any(frames[i].t > frames[i + 1].t for i in range(len(frames) - 1)):
        raise ValueError("scenario timestamps go backwards")
    return frames


def run_scenario(scenario: dict) -> Result:
    body_engine = GestureEngine(GestureConfig(**scenario.get("body_config", {})))
    hand_engine = HandGestureEngine(HandGestureConfig(**scenario.get("hand_config", {})))
    got: list[tuple[str, str | None, float]] = []
    for index, frame in enumerate(expand(scenario["steps"])):
        features = FrameFeatures(frame_index=index, timestamp=frame.t, **frame.body)
        arms = {
            side: ArmMotion(
                velocity_x=frame.motion.get(f"{side}_velocity_x"),
                direction=Direction(frame.motion.get(f"{side}_direction", "unknown")),
            )
            for side in ("left", "right")
        }
        motion = MotionState(frame_index=index, timestamp=frame.t, left=arms["left"], right=arms["right"])
        for event in body_engine.update(features, motion):
            got.append((event.name, event.side, round(event.timestamp, 3)))
        hands = _hands(frame.hands, index, frame.t)
        hand_frame = HandFrameFeatures(index, frame.t, hands)
        for event in hand_engine.update(hand_frame):
            got.append((event.name, event.side, round(event.timestamp, 3)))

    expected = [(e["name"], e.get("side"), round(float(e["t"]), 3)) for e in scenario.get("expected", [])]
    remaining = list(expected)
    unexpected = []
    for event in got:
        if event in remaining:
            remaining.remove(event)
        else:
            unexpected.append(event)
    return Result(scenario["name"], expected, got, unexpected, remaining, scenario.get("finding"))


def _events(items: list[tuple[str, str | None, float]]) -> str:
    return ", ".join(f"{name}{':' + side if side else ''}@{t:g}" for name, side, t in items) or "-"


def render_table(results: list[Result]) -> str:
    headers = ("scenario", "expected", "got", "unexpected", "missing")
    rows = [(r.name, _events(r.expected), _events(r.got), _events(r.unexpected), _events(r.missing)) for r in results]
    widths = [max(len(row[i]) for row in (headers, *rows)) for i in range(len(headers))]
    line = lambda row: "| " + " | ".join(str(x).ljust(w) for x, w in zip(row, widths)) + " |"
    return "\n".join([line(headers), "|" + "|".join("-" * (w + 2) for w in widths) + "|", *(line(row) for row in rows)])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay Sprint 22 gesture scenarios offline")
    parser.add_argument("--catalog", type=Path, default=CATALOG_PATH)
    args = parser.parse_args(argv)
    scenarios = json.loads(args.catalog.read_text(encoding="utf-8"))
    results = [run_scenario(s) for s in scenarios]
    print(render_table(results))
    failures = [r for r in results if not r.ok]
    for result in failures:
        print(f"FINDING {result.name}: {result.finding or 'unexpected gesture event'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
