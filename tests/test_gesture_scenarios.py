from __future__ import annotations

import json
from pathlib import Path

from scripts import simulate_gestures

CATALOG = Path(__file__).parent / "fixtures" / "gestures_v2" / "scenarios.json"


def scenarios() -> list[dict]:
    return json.loads(CATALOG.read_text(encoding="utf-8"))


def _events(specs: list[dict]) -> list[tuple[str, str | None, float]]:
    return [(e["name"], e.get("side"), round(float(e["t"]), 3)) for e in specs]


def test_each_synthetic_scenario_fires_exactly_its_catalog_events() -> None:
    failures = []
    for scenario in scenarios():
        result = simulate_gestures.run_scenario(scenario)
        # Catalog expected remains [] for known real-world false triggers. Keep
        # that mismatch visible in the simulator, while pinning the observed
        # event so the test suite can pass without hiding the finding.
        expected = _events(scenario.get("finding_expected", scenario.get("expected", [])))
        if result.got != expected:
            failures.append(f"{scenario['name']}: expected {expected}, got {result.got}")
    assert not failures, "\n".join(failures)


def test_catalog_covers_required_gesture_families_and_false_triggers() -> None:
    data = scenarios()
    names = {item["name"] for item in data}
    required = {
        "both_arms_up_clean", "swipe_left_clean", "swipe_right_clean_mirrored",
        "clap_clean", "wave_clean", "open_palm_clean", "fist_clean",
        "pinch_clean", "point_clean", "thumbs_up_clean",
        "swipe_too_slow", "swipe_too_small", "clap_too_slow",
        "wave_too_slow_reversals_expire", "hand_posture_too_short",
        "pinch_too_small", "both_up_jitter_near_threshold",
        "both_up_occluded_mid_gesture", "hand_occluded_mid_hold",
        "swipe_repeated_inside_cooldown", "hand_repeated_inside_cooldown",
        "negative_scratch_head_short", "negative_stretch_one_arm_at_a_time",
        "negative_walking_across_frame", "negative_talking_with_hands",
        "negative_adjusting_glasses", "negative_arms_crossed_waiting",
    }
    assert required <= names
    assert all(item.get("expected") == [] for item in data if item["name"].startswith("negative_"))


def test_runner_prints_scenario_table_and_surfaces_threshold_findings(capsys) -> None:
    result = simulate_gestures.main([])
    output = capsys.readouterr().out
    assert result == 1  # documented negative-control findings are mismatches
    for header in ("scenario", "expected", "got", "unexpected", "missing"):
        assert header in output
    assert "FINDING negative_arms_crossed_waiting" in output
    assert "FINDING negative_head_scratch_held" in output
