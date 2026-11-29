"""Sprint 20 action engine contract tests using only synthetic timestamps."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.actions import ACTIONS, DEFAULT_MAPPING, ActionConfig, ActionEngine

CONTRACT = json.loads(
    (Path(__file__).resolve().parents[1] / "docs/sprints/20-actions.contract.json")
    .read_text(encoding="utf-8")
)


def _advance(engine: ActionEngine, start: float, stop: float) -> list[dict]:
    """Drive at <= 0.25 second intervals so the default gap never trips."""
    outcomes: list[dict] = []
    timestamp = start
    while round(stop - timestamp, 10) > 0.25:
        timestamp = round(timestamp + 0.25, 10)
        outcomes.extend(
            engine.update(
                timestamp=timestamp, gestures=(), guidance_state="ready", stream="ok"
            )
        )
    if timestamp != stop:
        outcomes.extend(
            engine.update(
                timestamp=stop, gestures=(), guidance_state="ready", stream="ok"
            )
        )
    return outcomes


def _pending_engine() -> ActionEngine:
    engine = ActionEngine()
    engine.arm(10.0)
    _advance(engine, 10.0, 11.0)
    engine.update(
        timestamp=11.0,
        gestures=("clap",),
        guidance_state="ready",
        stream="ok",
    )
    return engine


def _event(name: str) -> dict:
    return CONTRACT["examples"][name]


def test_public_constants_and_defaults_match_contract():
    assert ACTIONS == tuple(CONTRACT["actions"])
    assert dict(DEFAULT_MAPPING) == CONTRACT["default_mapping"]
    config = ActionConfig()
    assert config.warmup_seconds == CONTRACT["defaults"]["warmup_seconds"]
    assert config.pending_seconds == CONTRACT["defaults"]["pending_seconds"]
    assert config.cooldown_seconds == CONTRACT["defaults"]["cooldown_seconds"]
    assert config.armed_timeout_seconds == CONTRACT["defaults"]["armed_timeout_seconds"]
    assert config.max_gap == CONTRACT["defaults"]["max_gap"]


def test_config_rejects_unknown_action_and_copies_mapping():
    with pytest.raises(ValueError):
        ActionConfig(mapping={"wave": "launch_rocket"})

    assert ActionConfig(mapping={"wave": "toggle_freeze"}).mapping == {
        "wave": "toggle_freeze"
    }

    supplied = {"clap": "mark"}
    config = ActionConfig(mapping=supplied)
    supplied["clap"] = "toggle_panel"
    assert config.mapping["clap"] == "mark"


def test_status_warming_matches_contract_example():
    engine = ActionEngine()
    engine.arm(10.0)
    expected = _event("status_warming")
    expected = {key: value for key, value in expected.items() if key not in {"owner", "error"}}
    assert engine.status() == expected


def test_status_pending_matches_contract_example():
    engine = ActionEngine()
    engine.arm(10.0)
    _advance(engine, 10.0, 12.0)
    engine.update(
        timestamp=12.0,
        gestures=("clap",),
        guidance_state="ready",
        stream="ok",
    )
    expected = _event("status_pending")
    expected = {key: value for key, value in expected.items() if key not in {"owner", "error"}}
    assert engine.status() == expected


def test_status_cooldown_and_commit_event_match_contract_example():
    engine = ActionEngine()
    engine.arm(10.0)
    _advance(engine, 10.0, 12.0)
    engine.update(
        timestamp=12.0,
        gestures=("clap",),
        guidance_state="ready",
        stream="ok",
    )
    outcomes = _advance(engine, 12.0, 12.8)
    assert outcomes == [_event("event_committed")]
    expected = _event("status_cooldown")
    expected = {key: value for key, value in expected.items() if key not in {"owner", "error"}}
    assert engine.status() == expected


def test_timeout_disarms_and_matches_contract_example():
    engine = ActionEngine()
    engine.arm(10.0)
    _advance(engine, 10.0, 70.0)
    expected = _event("status_disarmed_timeout")
    expected = {key: value for key, value in expected.items() if key not in {"owner", "error"}}
    assert engine.status() == expected


def test_ignored_unmapped_matches_contract_example():
    engine = ActionEngine()
    outcomes = engine.update(
        timestamp=12.0,
        gestures=("arm_raised",),
        guidance_state="ready",
        stream="ok",
    )
    assert outcomes == [_event("event_ignored_unmapped")]


def test_commit_emits_exactly_one_outcome_per_pending_action():
    engine = _pending_engine()
    outcomes = _advance(engine, 11.0, 11.8)
    assert len(outcomes) == 1
    assert outcomes[0]["outcome"] == "committed"
    _advance(engine, 11.8, 14.0)
    assert engine.mode == "armed"


@pytest.mark.parametrize(
    ("cancel", "reason"),
    [
        (lambda engine: engine.cancel(11.2), "user"),
        (lambda engine: engine.disarm(11.2, reason="disarm"), "disarm"),
        (lambda engine: engine.update(timestamp=11.2, gestures=(), guidance_state="partial", stream="ok"), "not_ready"),
        (lambda engine: engine.update(timestamp=11.2, gestures=(), guidance_state="ready", stream="degraded"), "degraded"),
        (lambda engine: engine.update(timestamp=11.31, gestures=(), guidance_state="ready", stream="ok"), "gap"),
        (None, "timeout"),
    ],
)
def test_pending_cancel_reason_paths(cancel, reason):
    if reason == "timeout":
        engine = ActionEngine(
            ActionConfig(armed_timeout_seconds=1.5, pending_seconds=10.0, max_gap=1.0)
        )
        engine.arm(10.0)
        _advance(engine, 10.0, 11.0)
        engine.update(
            timestamp=11.0,
            gestures=("clap",),
            guidance_state="ready",
            stream="ok",
        )
        outcomes = engine.update(
            timestamp=11.5, gestures=(), guidance_state="ready", stream="ok"
        )
    else:
        engine = _pending_engine()
        outcomes = cancel(engine)
    assert outcomes == [
        {
            "type": "action_event",
            "outcome": "cancelled",
            "action": "mark",
            "gesture": "clap",
            "reason": reason,
            "timestamp": round(11.5 if reason == "timeout" else 11.31 if reason == "gap" else 11.2, 3),
        }
    ]
    if reason in {"disarm", "timeout"}:
        assert engine.mode == "disarmed"
    elif reason == "gap":
        assert engine.mode == "warming"
    else:
        assert engine.mode == "armed"


@pytest.mark.parametrize(
    ("mode_setup", "guidance", "stream", "gesture", "reason"),
    [
        ("disarmed", "ready", "ok", "clap", "disarmed"),
        ("warming", "ready", "ok", "clap", "warming"),
        ("pending", "ready", "ok", "wave", "pending"),
        ("cooldown", "ready", "ok", "clap", "cooldown"),
        ("armed", "ready", "ok", "arm_raised", "unmapped"),
        ("armed", None, "ok", "clap", "not_ready"),
        ("armed", "ready", "degraded", "clap", "degraded"),
    ],
)
def test_ignored_reason_paths(mode_setup, guidance, stream, gesture, reason):
    engine = ActionEngine()
    if mode_setup != "disarmed":
        engine.arm(10.0)
        if mode_setup in {"armed", "pending", "cooldown"}:
            _advance(engine, 10.0, 11.0)
        if mode_setup in {"pending", "cooldown"}:
            engine.update(
                timestamp=11.0,
                gestures=("clap",),
                guidance_state="ready",
                stream="ok",
            )
        if mode_setup == "cooldown":
            _advance(engine, 11.0, 11.8)
    outcomes = engine.update(
        timestamp=(
            11.9
            if mode_setup == "cooldown"
            else 10.5
            if mode_setup == "warming"
            else 11.1
        ),
        gestures=(gesture,),
        guidance_state=guidance,
        stream=stream,
    )
    assert outcomes[-1]["outcome"] == "ignored"
    assert outcomes[-1]["reason"] == reason


def test_second_mapped_gesture_in_same_frame_is_ignored_pending():
    engine = ActionEngine()
    engine.arm(10.0)
    _advance(engine, 10.0, 11.0)
    outcomes = engine.update(
        timestamp=11.0,
        gestures=("clap", "wave"),
        guidance_state="ready",
        stream="ok",
    )
    assert outcomes == [
        {
            "type": "action_event",
            "outcome": "ignored",
            "action": "toggle_freeze",
            "gesture": "wave",
            "reason": "pending",
            "timestamp": 11.0,
        }
    ]


def test_gestures_never_arm_engine():
    engine = ActionEngine()
    engine.update(
        timestamp=10.0,
        gestures=("clap",),
        guidance_state="ready",
        stream="ok",
    )
    assert engine.mode == "disarmed"
    assert engine.status()["pending"] is None


@pytest.mark.parametrize("gesture", ["arm_raised", "arms_crossed", "arms_open"])
def test_old_posture_gestures_are_unmapped_while_armed(gesture):
    engine = ActionEngine()
    engine.arm(10.0)
    _advance(engine, 10.0, 11.0)

    outcomes = engine.update(
        timestamp=11.1,
        gestures=(gesture,),
        guidance_state="ready",
        stream="ok",
    )

    assert outcomes == [{
        "type": "action_event",
        "outcome": "ignored",
        "action": None,
        "gesture": gesture,
        "reason": "unmapped",
        "timestamp": 11.1,
    }]
    assert engine.mode == "armed"
    assert engine.status()["pending"] is None


def test_rearming_active_engine_refreshes_expiry_without_resetting_pending():
    engine = _pending_engine()
    pending_before = engine.status()["pending"]
    engine.arm(11.2)
    assert engine.status()["expires_at"] == 71.2
    assert engine.status()["pending"] == pending_before


def test_cancel_without_pending_does_nothing():
    engine = ActionEngine()
    assert engine.cancel(10.0) == []
    assert engine.mode == "disarmed"


def test_user_disarm_uses_disarm_cancel_reason_and_user_status_reason():
    engine = _pending_engine()
    outcomes = engine.disarm(11.2)

    assert outcomes == [
        {
            "type": "action_event",
            "outcome": "cancelled",
            "action": "mark",
            "gesture": "clap",
            "reason": "disarm",
            "timestamp": 11.2,
        }
    ]
    assert engine.status()["last_reason"] == "user"


def test_gap_during_warming_restarts_warmup_before_gesture():
    engine = ActionEngine()
    engine.arm(10.0)

    engine.update(timestamp=15.0, gestures=(), guidance_state="ready", stream="ok")
    outcomes = engine.update(
        timestamp=15.03,
        gestures=("clap",),
        guidance_state="ready",
        stream="ok",
    )

    assert engine.mode == "warming"
    assert engine.status()["warming_until"] == 16.0
    assert engine.status()["pending"] is None
    assert outcomes[-1]["reason"] == "warming"


def test_stale_arm_timeout_on_first_frame_disarms():
    engine = ActionEngine()
    engine.arm(10.0)

    engine.update(timestamp=70.01, gestures=(), guidance_state="ready", stream="ok")

    assert engine.mode == "disarmed"
    assert engine.status()["last_reason"] == "timeout"


@pytest.mark.parametrize("reason", ["timeout", "reconnect", "owner_left"])
def test_non_user_disarm_preserves_cancellation_reason(reason):
    engine = _pending_engine()

    outcomes = engine.disarm(11.2, reason=reason)

    assert outcomes[0]["reason"] == reason
    assert engine.status()["last_reason"] == reason
