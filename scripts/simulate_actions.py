"""Sprint 20 — offline false-trigger catalog for the gesture action engine.

Replays the synthetic frame sequences in ``tests/fixtures/actions/scenarios.json``
through ``backend.actions.ActionEngine`` and checks that each scenario commits
exactly the expected actions and nothing else.

    uv run python scripts/simulate_actions.py            # table + exit code
    uv run python scripts/simulate_actions.py --verbose  # also every outcome

No camera, no network and no wall clock: every timestamp comes from the
catalog, exactly as the pipeline would feed frame timestamps to the engine.
This proves the safety logic (arming, pending, cooldown, cancellation), not
gesture recognition itself — that still needs the human camera checkpoint.

Catalog format (a JSON list of scenarios)::

    {
      "name": "happy_arm_raised_mark",
      "description": "...",
      "config": {"armed_timeout_seconds": 3.0},          # optional ActionConfig overrides
      "steps": [
        {"t": 0.0, "command": "arm"},                    # arm | cancel | disarm (+ optional "reason")
        {"from": 0.0, "to": 1.0, "fps": 30},             # hold: frames in (from, to]
        {"t": 1.2, "gestures": ["arm_raised"]},          # one frame
        {"from": 1.2, "to": 2.5, "dt": 0.29}             # hold with explicit frame step(s)
      ],
      "expected_committed": [{"action": "mark", "t": 2.0}],
      "expected_outcomes": [{"outcome": "ignored", "reason": "warming", "t": 0.6}],  # optional subset
      "expected_final_mode": "cooldown"                  # optional
    }

Frame fields default to ``gestures=[]``, ``guidance_state="ready"`` and
``stream="ok"``; an explicit ``"guidance_state": null`` means "no guidance".
A hold emits frames strictly after ``from`` up to and including ``to``, so it
can follow a single-frame step at ``from`` without duplicating it. ``fps``
gives an even cadence; ``dt`` is a step in seconds or a list of steps cycled
in order (frame-rate jitter). Hold frames repeat the hold's gestures on every
frame (useful to model a bouncing gesture detector).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from backend.actions import ActionConfig, ActionEngine

CATALOG_PATH = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "actions" / "scenarios.json"
COMMANDS = ("arm", "cancel", "disarm")
_MISSING = object()


@dataclass
class Frame:
    t: float
    gestures: list[str]
    guidance_state: str | None
    stream: str


@dataclass
class Command:
    t: float
    command: str
    reason: str | None = None


@dataclass
class Result:
    name: str
    expected: list[tuple[str, float]]
    committed: list[tuple[str, float]]
    outcomes: list[dict]
    final_mode: str
    unexpected: list[tuple[str, float]] = field(default_factory=list)
    missing: list[tuple[str, float]] = field(default_factory=list)
    outcome_failures: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.unexpected or self.missing or self.outcome_failures)


def load_catalog(path: Path = CATALOG_PATH) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path}: catalog must be a non-empty JSON list")
    names = [scenario["name"] for scenario in data]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"{path}: duplicate scenario names: {', '.join(duplicates)}")
    return data


def _frame_fields(step: dict) -> tuple[list[str], str | None, str]:
    gestures = list(step.get("gestures", []))
    guidance = step.get("guidance_state", _MISSING)
    guidance_state = "ready" if guidance is _MISSING else guidance
    stream = step.get("stream", "ok")
    return gestures, guidance_state, stream


def _hold_times(step: dict) -> Iterator[float]:
    start = float(step["from"])
    end = float(step["to"])
    if end <= start:
        raise ValueError(f"hold step needs to > from: {step}")
    if "fps" in step:
        fps = float(step["fps"])
        i = 1
        while True:
            # Index-based (not accumulated) so 30 fps lands exactly on whole seconds.
            t = round(start + i / fps, 6)
            if t > end + 1e-9:
                return
            yield t
            i += 1
    elif "dt" in step:
        raw = step["dt"]
        steps = [float(x) for x in (raw if isinstance(raw, list) else [raw])]
        if not steps or any(x <= 0 for x in steps):
            raise ValueError(f"hold dt must be positive: {step}")
        t = start
        i = 0
        while True:
            t = round(t + steps[i % len(steps)], 6)
            if t > end + 1e-9:
                return
            yield t
            i += 1
    else:
        raise ValueError(f"hold step needs fps or dt: {step}")


def expand_steps(steps: list[dict]) -> list[Frame | Command]:
    """Turn compact catalog steps into the exact per-frame/command timeline."""
    timeline: list[Frame | Command] = []
    for step in steps:
        if "command" in step:
            if step["command"] not in COMMANDS:
                raise ValueError(f"unknown command: {step}")
            timeline.append(Command(float(step["t"]), step["command"], step.get("reason")))
        elif "from" in step:
            gestures, guidance_state, stream = _frame_fields(step)
            timeline.extend(Frame(t, list(gestures), guidance_state, stream) for t in _hold_times(step))
        else:
            gestures, guidance_state, stream = _frame_fields(step)
            timeline.append(Frame(float(step["t"]), gestures, guidance_state, stream))
    last = None
    for item in timeline:
        if last is not None and item.t < last:
            raise ValueError(f"timeline goes backwards at t={item.t} (previous {last})")
        last = item.t
    return timeline


def run_scenario(scenario: dict) -> Result:
    engine = ActionEngine(ActionConfig(**scenario.get("config", {})))
    outcomes: list[dict] = []
    for item in expand_steps(scenario["steps"]):
        if isinstance(item, Command):
            if item.command == "arm":
                engine.arm(item.t)
            elif item.command == "cancel":
                outcomes.extend(engine.cancel(item.t))
            else:
                outcomes.extend(engine.disarm(item.t, item.reason or "user"))
        else:
            outcomes.extend(
                engine.update(
                    timestamp=item.t,
                    gestures=item.gestures,
                    guidance_state=item.guidance_state,
                    stream=item.stream,
                )
            )

    expected = [(e["action"], round(float(e["t"]), 3)) for e in scenario["expected_committed"]]
    committed = [(o["action"], o["timestamp"]) for o in outcomes if o["outcome"] == "committed"]
    result = Result(scenario["name"], expected, committed, outcomes, engine.mode)

    remaining = list(expected)
    for item in committed:
        if item in remaining:
            remaining.remove(item)
        else:
            result.unexpected.append(item)
    result.missing = remaining
    if committed != expected and not (result.unexpected or result.missing):
        result.outcome_failures.append(f"commit order {committed} != {expected}")

    for want in scenario.get("expected_outcomes", []):
        if not any(_matches(outcome, want) for outcome in outcomes):
            result.outcome_failures.append(f"missing outcome {want}")
    final = scenario.get("expected_final_mode")
    if final is not None and engine.mode != final:
        result.outcome_failures.append(f"final mode {engine.mode!r} != {final!r}")
    return result


def _matches(outcome: dict, want: dict[str, Any]) -> bool:
    for key, value in want.items():
        if key == "t":
            if outcome["timestamp"] != round(float(value), 3):
                return False
        elif outcome.get(key) != value:
            return False
    return True


def _fmt(items: list[tuple[str, float]]) -> str:
    return ", ".join(f"{action}@{t:g}" for action, t in items) or "-"


def render_table(results: list[Result]) -> str:
    headers = ("scenario", "expected commits", "got", "unexpected commits", "missing", "ok")
    rows = [
        (
            r.name,
            _fmt(r.expected),
            _fmt(r.committed),
            _fmt(r.unexpected),
            _fmt(r.missing),
            "PASS" if r.ok else "FAIL",
        )
        for r in results
    ]
    widths = [max(len(str(row[i])) for row in (headers, *rows)) for i in range(len(headers))]

    def line(cells: tuple) -> str:
        return "| " + " | ".join(str(c).ljust(w) for c, w in zip(cells, widths)) + " |"

    sep = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    return "\n".join([line(headers), sep, *(line(row) for row in rows)])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay the S20 action scenario catalog offline.")
    parser.add_argument("--catalog", type=Path, default=CATALOG_PATH)
    parser.add_argument("--verbose", action="store_true", help="print every outcome per scenario")
    args = parser.parse_args(argv)

    results = [run_scenario(s) for s in load_catalog(args.catalog)]
    print(render_table(results))
    for r in results:
        for failure in r.outcome_failures:
            print(f"FAIL {r.name}: {failure}")
        if args.verbose:
            print(f"\n{r.name} (final mode {r.final_mode}):")
            for o in r.outcomes:
                print(
                    f"  {o['timestamp']:>8.3f} {o['outcome']:<9} {o['gesture']:<13} "
                    f"{o['action'] or '-':<13} {o['reason'] or ''}"
                )

    unexpected = sum(len(r.unexpected) for r in results)
    missing = sum(len(r.missing) for r in results)
    failed = sum(not r.ok for r in results)
    print(
        f"\n{len(results)} scenarios, {failed} failed, "
        f"{unexpected} unexpected commits, {missing} missing commits"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
