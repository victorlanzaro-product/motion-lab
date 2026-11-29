from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import threading

import pytest

from backend.dataset.session_plan import build_session_plan
from backend.dataset.writer import DEFAULT_LABELS, V2_LABELS
from backend.ml.train import train
from scripts.record_session import finish_dataset, record_take
from scripts.train_model import build_synthetic_dataset


def test_plan_is_deterministic_covers_labels_and_variations():
    first = build_session_plan(model_schema=1, record_labels=DEFAULT_LABELS, seed=13)
    second = build_session_plan(model_schema=1, record_labels=DEFAULT_LABELS, seed=13)

    assert first == second
    assert len(first) == 12
    for label in DEFAULT_LABELS:
        takes = [take for take in first if take.label == label]
        assert len(takes) == 3
        assert {take.distance for take in takes} == {"perto", "média", "longe"}
        assert len({take.lighting for take in takes}) == 3
    assert all(take.negative for take in first if take.label == "idle")
    assert {take.side for take in first if take.label == "arm_raised"} == {
        "esquerdo", "direito", "alternando"
    }


def test_wave_is_planned_only_for_schema_two_with_real_reversals():
    with pytest.raises(ValueError, match="schema 1"):
        build_session_plan(model_schema=1, record_labels=V2_LABELS)
    plan = build_session_plan(model_schema=2, record_labels=V2_LABELS, seed=4)
    waves = [take for take in plan if take.label == "wave"]
    assert len(waves) == 3
    assert all("reversões" in take.instruction and "Mude de direção" in take.instruction for take in waves)


class FakeSocket:
    def __init__(self, events: asyncio.Queue[dict], start_error: str | None = None):
        self.events = events
        self.start_error = start_error
        self.commands: list[dict] = []
        self.session_id = "web-test-session"

    async def send(self, raw: str) -> None:
        command = json.loads(raw)
        self.commands.append(command)
        if command["type"] == "record_start":
            await self.events.put(
                {
                    "recording": True,
                    "label": command["label"],
                    "session_id": self.session_id,
                    "owner": True,
                    "written": 0,
                    "skipped": 0,
                    "error": self.start_error,
                }
            )
        elif command["type"] == "record_stop":
            await self.events.put(
                {
                    "recording": False,
                    "label": None,
                    "session_id": self.session_id,
                    "owner": True,
                    "written": 7,
                    "skipped": 2,
                    "error": None,
                }
            )


@dataclass
class Plan:
    index: int = 0
    label: str = "idle"
    duration_seconds: int = 20
    instruction: str = "Fique parado."


async def _never_sleep(_seconds: float) -> None:
    await asyncio.Event().wait()


async def _instant_sleep(_seconds: float) -> None:
    await asyncio.sleep(0)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [("", "aborted"), ("r", "redo"), (None, "completed")],
)
def test_take_state_machine_starts_stops_redoes_and_aborts(answer, expected):
    async def run():
        events: asyncio.Queue[dict] = asyncio.Queue()
        socket = FakeSocket(events)

        def input_fn(_prompt: str) -> str:
            if answer is None:
                threading.Event().wait(0.1)
                return ""
            return answer

        result = await record_take(
            socket,
            events,
            Plan(),
            input_fn=input_fn,
            sleep=_instant_sleep if answer is None else _never_sleep,
            countdown_seconds=0,
        )
        return socket, result

    socket, result = asyncio.run(run())
    assert result["status"] == expected
    assert result["written"] == 7
    assert result["skipped"] == 2
    assert [command["type"] for command in socket.commands] == ["record_start", "record_stop"]


def test_take_stops_loudly_when_record_status_has_error():
    async def run():
        events: asyncio.Queue[dict] = asyncio.Queue()
        socket = FakeSocket(events, start_error="writer failed")
        with pytest.raises(RuntimeError, match="writer failed"):
            await record_take(socket, events, Plan(), sleep=_never_sleep, countdown_seconds=0)
        return socket

    socket = asyncio.run(run())
    assert [command["type"] for command in socket.commands] == ["record_start"]


def test_finish_checks_synthetic_coverage_and_calls_existing_loso_train(tmp_path):
    dataset = tmp_path / "synthetic.csv"
    build_synthetic_dataset(dataset, seed=9, sessions=3)
    model_path = tmp_path / "model.joblib"
    report = finish_dataset(
        dataset,
        schema=1,
        allowed_labels=DEFAULT_LABELS,
        train_fn=lambda **kwargs: train(**kwargs, model_path=model_path, n_estimators=20),
    )

    assert report["coverage"]["ready"] is True
    assert report["folds_used"] == 3
    assert 0.0 <= report["macro_f1_mean"] <= 1.0
    assert report["macro_f1_std"] >= 0.0
    assert model_path.exists()
