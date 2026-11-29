"""Sprint 20 web action integration over the fake-camera WebSocket stack."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from backend.actions import ActionConfig
from backend.camera import CameraOpenError, CameraReadError
from backend.vision import PoseModelError
from backend.web.pipeline import Subscriber

from test_web import TestClient, build, receive_frame, receive_until
from backend.web.app import create_app

CONTRACT_ERRORS = set(
    json.loads(Path("docs/sprints/20-actions.contract.json").read_text())["errors"]
)


def test_hello_and_initial_status_match_contract_examples(monkeypatch):
    monkeypatch.setattr(
        "backend.web.pipeline.encode_preview",
        lambda *_args, **_kwargs: {"base64": "ZmFrZQ==", "width": 160, "height": 120},
    )
    runner, _ = build(actions_enabled=True)
    with TestClient(create_app(runner=runner)) as client, client.websocket_connect("/ws") as socket:
        hello = socket.receive_json()
        record_status = socket.receive_json()
        action_status = socket.receive_json()
        assert record_status["type"] == "record_status"
        assert action_status == {
            "type": "action_status", "enabled": True, "mode": "disarmed",
            "owner": False, "pending": None, "warming_until": None,
            "cooldown_until": None, "expires_at": None, "last_reason": None,
            "error": None,
        }
    runner.stop()
    assert hello["actions"] == {
        "enabled": True,
        "mapping": {
            "arm_raised": "mark", "arms_crossed": "toggle_freeze",
            "arms_open": "toggle_panel",
        },
        "pending_seconds": 0.8, "cooldown_seconds": 2.0, "warmup_seconds": 1.0,
    }


def test_disabled_by_default_refuses_commands_and_never_updates_engine(monkeypatch):
    monkeypatch.setattr(
        "backend.web.pipeline.encode_preview",
        lambda *_args, **_kwargs: {"base64": "ZmFrZQ==", "width": 160, "height": 120},
    )
    def fail_update(*_args, **_kwargs):
        raise AssertionError("disabled ActionEngine must never run")
    monkeypatch.setattr("backend.actions.engine.ActionEngine.update", fail_update)
    runner, _ = build()
    with TestClient(create_app(runner=runner)) as client, client.websocket_connect("/ws") as socket:
        hello = socket.receive_json()
        socket.receive_json()
        assert hello["actions"]["enabled"] is False
        assert hello["actions"]["mapping"] == {}
        for command in ("action_arm", "action_disarm", "action_cancel"):
            socket.send_json({"type": command})
            refused = receive_until(socket, lambda item: item.get("type") == "action_status" and item.get("error") == "disabled")
            assert refused["error"] in CONTRACT_ERRORS
            assert refused["mode"] == "disarmed"
            assert refused["owner"] is False
        receive_frame(socket)
    runner.stop()


def test_no_frame_arm_refusal_and_action_engine_input_is_same_frame(monkeypatch):
    monkeypatch.setattr(
        "backend.web.pipeline.encode_preview",
        lambda *_args, **_kwargs: {"base64": "ZmFrZQ==", "width": 160, "height": 120},
    )
    runner, _ = build(actions_enabled=True)
    loop = asyncio.new_event_loop()
    try:
        subscriber = Subscriber(loop)
        refused = runner.action_command("action_arm", subscriber)
        assert refused["error"] == "no_frame"
    finally:
        loop.close()

    seen = []
    original = runner.action_engine.update
    def capture(**kwargs):
        seen.append(kwargs)
        return original(**kwargs)
    monkeypatch.setattr(runner.action_engine, "update", capture)
    with TestClient(create_app(runner=runner)) as client, client.websocket_connect("/ws") as socket:
        socket.receive_json()
        socket.receive_json()
        socket.receive_json()
        frame = receive_frame(socket)
    runner.stop()
    assert seen
    assert seen[0] == {
        "timestamp": seen[0]["timestamp"],
        "gestures": [item["name"] for item in frame["gestures"]],
        "guidance_state": frame["guidance"]["state"],
        "stream": frame["guidance"]["stream"],
    }
    assert round(seen[0]["timestamp"], 3) == frame["timestamp"]


@pytest.mark.parametrize("state", ["starting", "recovering", "failed", "idle"])
def test_arm_requires_live_pipeline_even_if_a_timestamp_is_present(state):
    runner, _ = build(actions_enabled=True)
    loop = asyncio.new_event_loop()
    try:
        subscriber = Subscriber(loop)
        runner.state = state
        runner._last_frame_timestamp = 12.0  # stale or from a non-live session
        refused = runner.action_command("action_arm", subscriber)
        assert refused["error"] == "no_frame"
        assert refused["error"] in CONTRACT_ERRORS
        assert runner.action_engine.mode == "disarmed"
    finally:
        loop.close()


def test_previous_session_timestamp_is_cleared_and_new_session_needs_a_frame():
    runner, _ = build(actions_enabled=True, idle_seconds=0)
    runner._last_frame_timestamp = 9.0
    start_snapshot = []
    def empty_stream(_camera, _detector):
        start_snapshot.append(runner._last_frame_timestamp)
    runner._stream = empty_stream
    runner._run()  # no subscribers: open and finish one fake-camera session
    assert runner.state == "idle"
    assert start_snapshot == [None]
    assert runner._last_frame_timestamp is None

    loop = asyncio.new_event_loop()
    try:
        subscriber = Subscriber(loop)
        runner.state = "starting"
        refused = runner.action_command("action_arm", subscriber)
        assert refused["error"] == "no_frame"
        runner.state = "live"
        refused = runner.action_command("action_arm", subscriber)
        assert refused["error"] == "no_frame"
        runner._last_frame_timestamp = 9.5  # first frame of the new session
        accepted = runner.action_command("action_arm", subscriber)
        assert accepted["error"] is None
        assert accepted["mode"] == "warming"
    finally:
        loop.close()


def test_recovering_disarms_and_clears_the_session_timestamp(monkeypatch):
    runner, _ = build(actions_enabled=True, max_camera_retries=1, retry_backoff_base=0.001)
    loop = asyncio.new_event_loop()
    owner = Subscriber(loop)
    runner._subscribers.append(owner)
    captured = []

    def failed_stream(_camera, _detector):
        with runner._lock:
            runner._last_frame_timestamp = 4.0
            runner._action_owner = owner
            runner.action_engine.arm(4.0)
        raise CameraReadError("recoverable read error")

    monkeypatch.setattr(runner, "_stream", failed_stream)
    monkeypatch.setattr(
        runner._stop,
        "wait",
        lambda timeout: captured.append((runner.state, runner._last_frame_timestamp)) or True,
    )
    try:
        runner._run()
        assert captured == [("recovering", None)]
        assert runner.action_engine.status()["last_reason"] == "reconnect"
        assert runner._last_frame_timestamp is None
    finally:
        loop.close()


def test_cancel_without_pending_is_requester_only_nothing_pending():
    runner, _ = build(actions_enabled=True)
    loop = asyncio.new_event_loop()
    try:
        owner = Subscriber(loop)
        observer = Subscriber(loop)
        runner._subscribers.extend((owner, observer))
        runner.state = "live"
        runner._last_frame_timestamp = 1.0
        runner.action_command("action_arm", owner)
        owner._control.clear()
        observer._control.clear()

        response = runner.action_command("action_cancel", owner)
        assert response["error"] == "nothing_pending"
        assert response["error"] in CONTRACT_ERRORS
        assert owner._control[-1]["error"] == "nothing_pending"
        assert not observer._control
    finally:
        loop.close()


@pytest.mark.parametrize(
    ("failure", "failure_path"),
    [
        (CameraOpenError("open failed"), "camera_open"),
        (CameraReadError("read failed"), "retry_limit"),
        (CameraReadError("flapping"), "flapping"),
        (PoseModelError("pose failed"), "pose"),
        (RuntimeError("unexpected failure"), "generic"),
    ],
    ids=["camera-open", "retry-limit", "flapping", "pose-model", "generic"],
)
def test_every_failed_pipeline_path_disarms_actions_with_reconnect(
    failure, failure_path, monkeypatch
):
    overrides = {"actions_enabled": True}
    if failure_path == "retry_limit":
        overrides["max_camera_retries"] = 0
    elif failure_path == "flapping":
        overrides["max_flaps_per_window"] = 0
    runner, _ = build(**overrides)
    loop = asyncio.new_event_loop()
    owner = Subscriber(loop)
    runner._subscribers.append(owner)
    if failure_path == "camera_open":
        def fail_open(_config):
            with runner._lock:
                runner._last_frame_timestamp = 3.0
                runner._action_owner = owner
                runner.action_engine.arm(3.0)
            raise failure
        runner.camera_factory = fail_open
    else:
        def fail_stream(_camera, _detector):
            with runner._lock:
                runner._last_frame_timestamp = 3.0
                runner._action_owner = owner
                runner.action_engine.arm(3.0)
            raise failure
        monkeypatch.setattr(runner, "_stream", fail_stream)

    try:
        runner._run()
        assert runner.state == "failed"
        assert runner.action_engine.mode == "disarmed"
        assert runner.action_engine.status()["last_reason"] == "reconnect"
        assert any(
            item.get("type") == "action_status" and item.get("last_reason") == "reconnect"
            for item in owner._control
        )
    finally:
        loop.close()


def test_single_owner_private_busy_refusal_and_non_owner_cannot_disarm(monkeypatch):
    monkeypatch.setattr(
        "backend.web.pipeline.encode_preview",
        lambda *_args, **_kwargs: {"base64": "ZmFrZQ==", "width": 160, "height": 120},
    )
    runner, _ = build(actions_enabled=True)
    with TestClient(create_app(runner=runner)) as client:
        with client.websocket_connect("/ws") as owner:
            owner.receive_json(); owner.receive_json(); owner.receive_json()
            receive_frame(owner)
            owner.send_json({"type": "action_arm"})
            warming = receive_until(owner, lambda item: item.get("type") == "action_status" and item["mode"] == "warming")
            assert warming["owner"] is True
            with client.websocket_connect("/ws") as other:
                other.receive_json(); other.receive_json()
                initial = other.receive_json()
                assert initial["owner"] is False and initial["mode"] == "warming"
                other.send_json({"type": "action_arm"})
                busy = receive_until(other, lambda item: item.get("type") == "action_status" and item.get("error") == "busy")
                assert busy["error"] in CONTRACT_ERRORS
                assert busy["owner"] is False
                other.send_json({"type": "action_disarm"})
                not_owner = receive_until(other, lambda item: item.get("type") == "action_status" and item.get("error") == "not_owner")
                assert not_owner["error"] in CONTRACT_ERRORS
                assert not_owner["mode"] == "warming"
                other.send_json({"type": "action_cancel"})
                refused_cancel = receive_until(other, lambda item: item.get("type") == "action_status" and item.get("error") == "not_owner")
                assert refused_cancel["error"] in CONTRACT_ERRORS
                assert refused_cancel["mode"] == "warming"
                assert runner.action_engine.mode == "warming"
            owner.send_json({"type": "action_disarm"})
            disarmed = receive_until(owner, lambda item: item.get("type") == "action_status" and item["mode"] == "disarmed")
            assert disarmed["last_reason"] == "user"
    runner.stop()


def test_cancel_event_only_reaches_owner_and_ignored_never_goes_on_wire(monkeypatch):
    monkeypatch.setattr(
        "backend.web.pipeline.encode_preview",
        lambda *_args, **_kwargs: {"base64": "ZmFrZQ==", "width": 160, "height": 120},
    )
    runner, _ = build(actions_enabled=True, actions=ActionConfig(warmup_seconds=0.0, pending_seconds=0.05))
    with TestClient(create_app(runner=runner)) as client:
        with client.websocket_connect("/ws") as owner, client.websocket_connect("/ws") as other:
            owner.receive_json(); owner.receive_json(); owner.receive_json()
            other.receive_json(); other.receive_json(); other.receive_json()
            frame = receive_frame(owner)
            owner.send_json({"type": "action_arm"})
            receive_until(owner, lambda item: item.get("type") == "action_status" and item["mode"] == "armed")
            # Use one synthetic same-frame input to create a pending action.
            runner._update_actions_for_frame(
                frame["timestamp"] + 0.01,
                [type("Gesture", (), {"name": "arm_raised"})()],
                {"state": "ready", "stream": "ok"},
            )
            pending = receive_until(owner, lambda item: item.get("type") == "action_status" and item["mode"] == "pending")
            assert pending["pending"]["action"] == "mark"
            owner.send_json({"type": "action_cancel"})
            event = receive_until(owner, lambda item: item.get("type") == "action_event")
            assert event == {
                "type": "action_event", "outcome": "cancelled", "action": "mark",
                "gesture": "arm_raised", "reason": "user",
                "timestamp": round(frame["timestamp"] + 0.01, 3),
            }

            owner.send_json({"type": "action_arm"})
            receive_until(owner, lambda item: item.get("type") == "action_status" and item["mode"] == "armed")
            with runner._lock:
                start = runner._last_frame_timestamp
            assert start is not None
            runner._update_actions_for_frame(
                start + 0.01, [type("Gesture", (), {"name": "arms_crossed"})()],
                {"state": "ready", "stream": "ok"},
            )
            runner._update_actions_for_frame(start + 0.07, [], {"state": "ready", "stream": "ok"})
            committed = receive_until(owner, lambda item: item.get("type") == "action_event" and item.get("outcome") == "committed")
            assert committed["action"] == "toggle_freeze"
            cooldown = receive_until(owner, lambda item: item.get("type") == "action_status" and item["mode"] == "cooldown")
            assert cooldown["cooldown_until"] == round(start + 2.07, 3)

            # An ignored gesture is evaluated but never offered on the wire.
            runner._update_actions_for_frame(start + 0.08, [type("Gesture", (), {"name": "wave"})()], {"state": "ready", "stream": "ok"})
            with runner._lock:
                other_subscriber = next(sub for sub in runner._subscribers if sub is not runner._action_owner)
                control_messages = list(other_subscriber._control)
            assert not any(item.get("type") == "action_event" and item.get("outcome") == "ignored" for item in control_messages)
            assert not any(item.get("type") == "action_event" for item in control_messages)
    runner.stop()


def test_owner_disconnect_and_recovery_disarm_with_contract_reasons(monkeypatch):
    monkeypatch.setattr(
        "backend.web.pipeline.encode_preview",
        lambda *_args, **_kwargs: {"base64": "ZmFrZQ==", "width": 160, "height": 120},
    )
    runner, _ = build(actions_enabled=True)
    with TestClient(create_app(runner=runner)) as client:
        with client.websocket_connect("/ws") as observer:
            observer.receive_json(); observer.receive_json(); observer.receive_json()
            receive_frame(observer)
            with client.websocket_connect("/ws") as owner:
                owner.receive_json(); owner.receive_json(); owner.receive_json()
                owner.send_json({"type": "action_arm"})
                receive_until(owner, lambda item: item.get("type") == "action_status" and item["mode"] == "warming")
            left = receive_until(observer, lambda item: item.get("type") == "action_status" and item["mode"] == "disarmed")
            assert left["last_reason"] == "owner_left"
            # Recovery applies the same locked transition while a tab owns it.
            owner2 = runner._subscribers[0]
            runner.action_command("action_arm", owner2)
            with runner._lock:
                runner._disarm_actions_locked("reconnect", notify_owner=True)
            assert runner.action_engine.mode == "disarmed"
            assert runner.action_engine.status()["last_reason"] == "reconnect"
            runner.unsubscribe(owner2)
    runner.stop()
