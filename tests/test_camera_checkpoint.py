"""Synthetic tests for the local camera checkpoint observer; no camera/network."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path
import sys

from backend.web.checkpoint import SegmentAggregator, render_markdown


ROOT = Path(__file__).resolve().parents[1]
CONTRACT = json.loads((ROOT / "docs/sprints/19-calibration.contract.json").read_text())
SPEC = importlib.util.spec_from_file_location("camera_checkpoint", ROOT / "scripts/camera_checkpoint.py")
camera_checkpoint = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = camera_checkpoint
SPEC.loader.exec_module(camera_checkpoint)


def frame(timestamp, *, state="ready", stable=False, detected=True, fps=30, gestures=None):
    return {
        "type": "frame", "timestamp": timestamp, "detected": detected, "fps": fps,
        "guidance": {"state": state, "stable": stable},
        "gestures": gestures or [], "image": {"jpeg": "PIXELS"},
        "landmarks": {"x": 0.5}, "face": {"signal": "private"}, "trail": {"x": [0.5]},
    }


def test_guidance_durations_and_first_stable_time_from_contract_states():
    assert "ready_stable" in CONTRACT["examples"]
    aggregator = SegmentAggregator()
    aggregator.observe(frame(10.0, state="no_body", detected=False, fps=0))
    aggregator.observe(frame(10.4, state="ready", stable=False))
    aggregator.observe(frame(11.0, state="ready", stable=True, gestures=[{"name": "arm_raised"}]))
    aggregator.observe(frame(11.3, state="partial", stable=False))

    result = aggregator.result(duration_seconds=1.3)
    assert result["frames"] == 4
    assert result["fps_mean"] == 22.5
    assert result["detected_percent"] == 75.0
    assert result["guidance_seconds"] == {"no_body": 0.4, "ready": 0.9}
    assert result["time_to_first_stable_seconds"] == 1.0
    assert result["gesture_counts"] == {"arm_raised": 1}


def test_action_status_transitions_infer_commit_and_cancel_reason():
    aggregator = SegmentAggregator()
    aggregator.observe({"type": "action_status", "mode": "pending", "pending": {"action": "mark", "gesture": "arm_raised", "commit_at": 12.8}})
    aggregator.observe({"type": "action_status", "mode": "cooldown", "pending": None, "last_reason": None})
    aggregator.observe({"type": "action_status", "mode": "pending", "pending": {"action": "toggle_panel", "gesture": "arms_open", "commit_at": 20.8}})
    aggregator.observe({"type": "action_status", "mode": "armed", "pending": None, "last_reason": "not_ready"})
    result = aggregator.result()
    assert result["committed_actions"] == [{"action": "mark", "gesture": "arm_raised"}]
    assert result["cancelled_actions"] == [{"action": "toggle_panel", "gesture": "arms_open", "reason": "not_ready"}]


def test_aggregator_does_not_retain_frame_payload_fields():
    aggregator = SegmentAggregator()
    secret_frame = frame(1.0)
    aggregator.observe(secret_frame)
    result = aggregator.result()
    serialized = json.dumps(result)
    for forbidden in ("image", "PIXELS", "landmarks", "face", "private", "trail", "0.5"):
        assert forbidden not in serialized
    assert not hasattr(aggregator, "messages")


def test_markdown_has_expected_observed_committed_and_notes_columns():
    md = render_markdown([
        {"id": "A5", "expected": "barra e gesto", "notes": "| bom", "aggregates": {
            "frames": 3, "fps_mean": 30, "detected_percent": 100.0,
            "guidance_seconds": {"ready": 1.2}, "time_to_first_stable_seconds": 1.0,
            "gesture_counts": {}, "committed_actions": [{"action": "mark"}],
        }},
        {"id": "N1", "expected": "zero disparos", "notes": "", "skipped": True},
    ], timestamp="2026-11-29T00:00:00Z")
    assert "| Etapa | Esperado (roteiro) | Observado | Ações confirmadas | Notas |" in md
    assert "barra e gesto" in md and "3 frames" in md and "mark" in md
    assert "\\| bom" in md and "N1" in md and "Pulada" in md


def test_cli_uses_fake_observer_websocket_and_writes_only_aggregate_artifacts(tmp_path, monkeypatch, capsys):
    class FakeSocket:
        def __init__(self):
            self.sent = []
            self.block = asyncio.Event()

        async def recv(self):
            await self.block.wait()

        async def send(self, message):
            self.sent.append(message)

    socket = FakeSocket()
    calls = []

    class FakeConnection:
        async def __aenter__(self):
            return socket

        async def __aexit__(self, *exc):
            return False

    def fake_connect(url, *, origin):
        calls.append((url, origin))
        return FakeConnection()

    answers = iter(value for step in camera_checkpoint.STEPS for value in ("", "" if step["id"] == "N1" else "s"))
    slept = []

    async def fake_sleep(seconds):
        slept.append(seconds)

    monkeypatch.setattr(camera_checkpoint.asyncio, "sleep", fake_sleep)
    markdown_path = asyncio.run(camera_checkpoint.run_checkpoint(
        url="ws://localhost:9000/ws", origin="http://localhost:9000",
        output_dir=tmp_path, input_fn=lambda _prompt: next(answers),
        connector=fake_connect, negative_duration=2,
    ))

    assert calls == [("ws://localhost:9000/ws", "http://localhost:9000")]
    assert socket.sent == []  # observer never sends arm, record, or other commands
    assert markdown_path.exists()
    payload_path = markdown_path.with_suffix(".json")
    payload = json.loads(payload_path.read_text())
    assert payload["observer"] is True
    assert len(payload["steps"]) == len(camera_checkpoint.STEPS)
    assert all(step["skipped"] for step in payload["steps"] if step["id"] != "N1")
    n1 = next(step for step in payload["steps"] if step["id"] == "N1")
    assert n1["target_duration_seconds"] == 2
    assert slept == [1, 1]
    assert not any(word in payload_path.read_text() for word in ("image", "landmarks", "face", "trail"))
    assert str(markdown_path) in capsys.readouterr().out
