"""Sprint 20 web action integration over the fake-camera WebSocket stack."""

from __future__ import annotations

import asyncio

from backend.actions import ActionConfig
from backend.web.pipeline import Subscriber

from test_web import TestClient, build, receive_frame, receive_until
from backend.web.app import create_app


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
                assert busy["owner"] is False
                other.send_json({"type": "action_disarm"})
                not_owner = receive_until(other, lambda item: item.get("type") == "action_status" and item.get("error") == "not_owner")
                assert not_owner["mode"] == "warming"
                other.send_json({"type": "action_cancel"})
                refused_cancel = receive_until(other, lambda item: item.get("type") == "action_status" and item.get("error") == "not_owner")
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
