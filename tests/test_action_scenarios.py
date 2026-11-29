"""S20 offline false-trigger catalog: every scenario commits exactly what it lists."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.simulate_actions import (
    CATALOG_PATH,
    Command,
    Frame,
    expand_steps,
    load_catalog,
    main,
    run_scenario,
)

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = json.loads((ROOT / "docs" / "sprints" / "20-actions.contract.json").read_text(encoding="utf-8"))
CATALOG = load_catalog()


@pytest.mark.parametrize("scenario", CATALOG, ids=[s["name"] for s in CATALOG])
def test_scenario_commits_exactly_expected(scenario: dict) -> None:
    result = run_scenario(scenario)
    expected = [(e["action"], round(float(e["t"]), 3)) for e in scenario["expected_committed"]]

    assert result.committed == expected, "\n".join(_trace(result.outcomes))
    assert result.unexpected == []
    assert result.missing == []
    assert result.outcome_failures == [], "\n".join([*result.outcome_failures, *_trace(result.outcomes)])


@pytest.mark.parametrize("scenario", CATALOG, ids=[s["name"] for s in CATALOG])
def test_scenario_outcomes_use_contract_vocabulary(scenario: dict) -> None:
    result = run_scenario(scenario)
    for outcome in result.outcomes:
        assert outcome["outcome"] in CONTRACT["outcomes"]
        if outcome["outcome"] == "committed":
            assert outcome["reason"] is None
            assert outcome["action"] in CONTRACT["actions"]
        else:
            assert outcome["reason"] in CONTRACT["reasons"][outcome["outcome"]]
    for want in scenario.get("expected_outcomes", []):
        assert want["outcome"] in CONTRACT["outcomes"]
        if want.get("reason") is not None:
            assert want["reason"] in CONTRACT["reasons"][want["outcome"]]


def test_catalog_covers_required_situations() -> None:
    names = {s["name"] for s in CATALOG}
    required = {
        "happy_arm_raised_mark",
        "happy_arms_crossed_toggle_freeze",
        "happy_arms_open_toggle_panel",
        "gesture_while_disarmed",
        "gesture_while_warming",
        "second_gesture_during_pending",
        "gesture_during_cooldown",
        "wave_unmapped",
        "not_ready_at_gesture_time",
        "guidance_leaves_ready_during_pending",
        "degraded_stream_at_gesture",
        "degraded_stream_during_pending",
        "gap_during_pending",
        "gap_while_armed",
        "armed_timeout_idle",
        "armed_timeout_during_pending",
        "user_cancel_then_retry",
        "disarm_during_pending",
        "bounce_arm_raised",
        "guidance_none",
        "jitter_just_under_max_gap",
    }
    assert required <= names, sorted(required - names)
    # Every mapped gesture has a happy path that commits its contract action.
    for gesture, action in CONTRACT["default_mapping"].items():
        assert any(
            s.get("config") is None
            and [e["action"] for e in s["expected_committed"]] == [action]
            and any(gesture in step.get("gestures", []) for step in s["steps"])
            for s in CATALOG
            if s["name"].startswith("happy_")
        ), gesture


def test_bounce_produces_exactly_one_commit() -> None:
    scenario = next(s for s in CATALOG if s["name"] == "bounce_arm_raised")
    result = run_scenario(scenario)
    assert [o["outcome"] for o in result.outcomes].count("committed") == 1
    # The detector really did fire many times: all but the first were ignored.
    ignored = [o for o in result.outcomes if o["outcome"] == "ignored"]
    assert len(ignored) > 30
    assert {o["reason"] for o in ignored} == {"pending", "cooldown"}


@pytest.mark.parametrize("name", ["jitter_just_under_max_gap", "jitter_mixed_cadence"])
def test_jitter_under_max_gap_never_cancels(name: str) -> None:
    scenario = next(s for s in CATALOG if s["name"] == name)
    max_gap = CONTRACT["defaults"]["max_gap"]
    frames = [item for item in expand_steps(scenario["steps"]) if isinstance(item, Frame)]
    gaps = [b.t - a.t for a, b in zip(frames, frames[1:])]
    assert max(gaps) < max_gap
    assert max(gaps) > max_gap - 0.02  # really close to the edge, not a comfortable 30 fps
    result = run_scenario(scenario)
    assert [o for o in result.outcomes if o["outcome"] == "cancelled"] == []


def test_hold_expands_to_30fps_frames_after_from() -> None:
    timeline = expand_steps(
        [
            {"t": 0.0, "command": "arm"},
            {"from": 0.0, "to": 1.0, "fps": 30, "gestures": ["wave"], "guidance_state": None},
            {"t": 1.1, "stream": "degraded"},
        ]
    )
    assert timeline[0] == Command(0.0, "arm")
    frames = timeline[1:31]
    assert len(frames) == 30
    assert frames[0].t == pytest.approx(1 / 30, abs=1e-6)
    assert frames[-1].t == 1.0
    assert all(f.gestures == ["wave"] and f.guidance_state is None for f in frames)
    assert timeline[31] == Frame(1.1, [], "ready", "degraded")


def test_hold_dt_list_cycles_and_backwards_time_rejected() -> None:
    frames = expand_steps([{"from": 0.0, "to": 0.5, "dt": [0.1, 0.2]}])
    assert [f.t for f in frames] == [0.1, 0.3, 0.4]
    with pytest.raises(ValueError):
        expand_steps([{"t": 1.0}, {"t": 0.5}])


def test_runner_flags_unexpected_and_missing_commits(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    happy = next(s for s in CATALOG if s["name"] == "happy_arm_raised_mark")
    wrong = dict(happy, name="wrong_expectation", expected_committed=[{"action": "toggle_panel", "t": 2.0}])
    catalog = tmp_path / "scenarios.json"
    catalog.write_text(json.dumps([happy, wrong]), encoding="utf-8")

    assert main(["--catalog", str(catalog)]) == 1
    out = capsys.readouterr().out
    assert "wrong_expectation" in out and "FAIL" in out
    result = run_scenario(wrong)
    assert result.unexpected == [("mark", 2.0)]
    assert result.missing == [("toggle_panel", 2.0)]


def test_script_exits_zero_on_catalog() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "simulate_actions.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "| scenario" in proc.stdout
    assert f"{len(CATALOG)} scenarios, 0 failed, 0 unexpected commits, 0 missing commits" in proc.stdout
    assert CATALOG_PATH.exists()


def _trace(outcomes: list[dict]) -> list[str]:
    return [f"{o['timestamp']} {o['outcome']} {o['gesture']} {o['action']} {o['reason']}" for o in outcomes]
