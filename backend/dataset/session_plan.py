"""Pure planning helpers for a guided real-data recording session.

The plan contains only labels, instructions, variations, and durations. It
never observes frames or holds any camera-derived data.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import random

from backend.dataset.writer import DEFAULT_LABELS, V2_LABELS


DISTANCES = ("perto", "média", "longe")
LIGHTING = ("luz normal", "luz mais fraca", "luz lateral")


@dataclass(frozen=True)
class TakePlan:
    """One independently recorded, single-label take."""

    index: int
    label: str
    duration_seconds: int
    distance: str
    lighting: str
    side: str | None
    instruction: str
    negative: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def build_session_plan(
    *,
    model_schema: int,
    record_labels: tuple[str, ...] | list[str],
    takes_per_label: int = 3,
    duration_seconds: int = 20,
    seed: int = 42,
) -> tuple[TakePlan, ...]:
    """Create a deterministic, randomized plan using the server's vocabulary."""
    if model_schema not in (1, 2):
        raise ValueError("model_schema must be 1 or 2")
    labels = tuple(record_labels)
    expected = DEFAULT_LABELS if model_schema == 1 else V2_LABELS
    if labels != expected:
        raise ValueError(f"server record_labels do not match schema {model_schema}: {labels!r}")
    if model_schema == 1 and "wave" in labels:
        raise ValueError("wave recording requires model schema 2")
    if type(takes_per_label) is not int or takes_per_label < 1:
        raise ValueError("takes_per_label must be a positive integer")
    if type(duration_seconds) is not int or duration_seconds < 1:
        raise ValueError("duration_seconds must be a positive integer")

    rng = random.Random(seed)
    takes: list[TakePlan] = []
    index = 0
    for label in labels:
        variations = list(range(len(DISTANCES)))
        rng.shuffle(variations)
        for ordinal in range(takes_per_label):
            variation = variations[ordinal % len(variations)]
            distance = DISTANCES[variation]
            lighting = LIGHTING[(variation + ordinal // len(LIGHTING)) % len(LIGHTING)]
            side: str | None = None
            if label in {"arm_raised", "wave"}:
                side = ("esquerdo", "direito", "alternando")[ordinal % 3]
            instruction = _instruction(label, distance, lighting, side)
            takes.append(
                TakePlan(
                    index=index,
                    label=label,
                    duration_seconds=duration_seconds,
                    distance=distance,
                    lighting=lighting,
                    side=side,
                    instruction=instruction,
                    negative=label == "idle",
                )
            )
            index += 1
    rng.shuffle(takes)
    return tuple(
        TakePlan(
            index=position,
            label=take.label,
            duration_seconds=take.duration_seconds,
            distance=take.distance,
            lighting=take.lighting,
            side=take.side,
            instruction=take.instruction,
            negative=take.negative,
        )
        for position, take in enumerate(takes)
    )


def _instruction(label: str, distance: str, lighting: str, side: str | None) -> str:
    setup = f"Fique a uma distância {distance}, com {lighting}."
    if label == "arm_raised":
        action = {
            "esquerdo": "Erga o braço esquerdo acima da cabeça e segure.",
            "direito": "Erga o braço direito acima da cabeça e segure.",
            "alternando": "Erga um braço acima da cabeça; troque de braço na metade e segure cada pose.",
        }[side or "esquerdo"]
    elif label == "arms_crossed":
        action = "Cruze os braços no peito e mantenha a pose; varie um pouco a altura."
    elif label == "arms_open":
        action = "Abra os braços para os lados, na altura dos ombros, e mantenha a pose."
    elif label == "idle":
        action = "Fique parado com os braços soltos ao lado do corpo; movimentos naturais leves são bons exemplos negativos."
    elif label == "wave":
        side_text = {
            "esquerdo": "Use o braço esquerdo",
            "direito": "Use o braço direito",
            "alternando": "Use um braço e troque na metade",
        }[side or "esquerdo"]
        action = (
            f"{side_text}; faça um aceno real com pelo menos quatro reversões claras do pulso. "
            "Mude de direção repetidamente; não apenas levante e segure o braço."
        )
    else:  # protected by the server vocabulary check
        raise ValueError(f"unsupported recording label: {label!r}")
    return f"{setup} {action}"
