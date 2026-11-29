"""Browser acceptance and stability checks for the production Experience build."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
pytest.importorskip("playwright", reason="install the 'e2e' group for browser tests")

import cv2
import numpy as np
from playwright.sync_api import expect

from server import LiveStudioServer, live_server

pytestmark = pytest.mark.e2e


def _open(page, url: str):
    page.goto(url, wait_until="domcontentloaded")
    page.locator(".experience canvas").wait_for(timeout=15_000)
    page.wait_for_function("window.__e2eFrames > 3", timeout=10_000)


def _assert_clean(errors: list[str]):
    assert errors == [], "browser reported errors: " + "; ".join(errors)


def test_experience_loads_webgl_canvas_without_browser_errors(
    experience_server, instrument_page, tmp_path: Path, record_property
):
    page, errors = instrument_page
    _open(page, experience_server.url)
    canvas = page.locator(".experience canvas")
    expect(page.get_by_role("heading", name="Aproxime-se")).to_be_visible()
    page.wait_for_timeout(1200)
    screenshot = tmp_path / "experience-webgl.png"
    canvas.screenshot(path=str(screenshot))
    pixels = cv2.imread(str(screenshot), cv2.IMREAD_COLOR)
    assert pixels is not None and float(np.std(pixels)) > 2.0, "WebGL canvas is blank"
    renderer = page.evaluate("""() => {
      const canvas = document.querySelector('.experience canvas');
      const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
      if (!gl) return 'no WebGL context';
      const ext = gl.getExtension('WEBGL_debug_renderer_info');
      return ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
    }""")
    renderer_kind = "SwiftShader" if "swiftshader" in renderer.lower() else "hardware/other"
    record_property("webgl_renderer", renderer)
    record_property("webgl_renderer_kind", renderer_kind)
    print(f"Experience WebGL renderer: {renderer} ({renderer_kind})")
    assert renderer != "no WebGL context", "Pixi canvas has no WebGL context"
    _assert_clean(errors)


def test_attract_invite_disappears_when_body_arrives(
    experience_server, instrument_page, set_experience_phase
):
    page, errors = instrument_page
    _open(page, experience_server.url)
    expect(page.get_by_role("heading", name="Aproxime-se")).to_be_visible()
    set_experience_phase(page, "body")
    expect(page.get_by_role("heading", name="Aproxime-se")).to_be_hidden(timeout=5_000)
    _assert_clean(errors)


def test_swipe_changes_scene_and_shows_lower_third(
    experience_server, instrument_page, set_experience_phase
):
    page, errors = instrument_page
    _open(page, experience_server.url)
    set_experience_phase(page, "body")
    set_experience_phase(page, "swipe_right")
    expect(page.locator(".scene-toast strong")).to_have_text("Pinte no ar", timeout=5_000)
    expect(page.locator(".gesture-feedback")).to_be_visible()
    _assert_clean(errors)


def test_posture_gestures_do_not_show_feedback_ripple(
    experience_server, instrument_page, set_experience_phase
):
    page, errors = instrument_page
    _open(page, experience_server.url)
    set_experience_phase(page, "body")
    feedback = page.locator(".gesture-feedback")
    for posture in ("arm_raised", "arms_crossed", "arms_open"):
        set_experience_phase(page, posture)
        expect(feedback).to_have_count(0)
        page.wait_for_timeout(250)
        expect(feedback).to_have_count(0)
    _assert_clean(errors)


def test_hand_disappears_without_stale_orb():
    pytest.skip(
        "missing test hook: hand orbs are rendered inside the Pixi canvas; "
        "the Experience exposes no DOM or state hook to distinguish a stale orb"
    )


@pytest.mark.parametrize("viewport", [(1280, 720), (1920, 1080), (1080, 1920)])
def test_experience_fills_viewport_without_scrollbars(
    experience_server, instrument_page, viewport
):
    page, errors = instrument_page
    page.set_viewport_size({"width": viewport[0], "height": viewport[1]})
    _open(page, experience_server.url)
    dimensions = page.evaluate("""() => {
      const canvas = document.querySelector('.experience canvas');
      const rect = canvas.getBoundingClientRect();
      return {
        width: innerWidth, height: innerHeight,
        scrollWidth: document.documentElement.scrollWidth,
        scrollHeight: document.documentElement.scrollHeight,
        left: rect.left, top: rect.top, canvasWidth: rect.width, canvasHeight: rect.height,
      };
    }""")
    assert dimensions["scrollWidth"] <= dimensions["width"], f"horizontal scrollbar at {viewport}"
    assert dimensions["scrollHeight"] <= dimensions["height"], f"vertical scrollbar at {viewport}"
    assert dimensions["left"] == 0 and dimensions["top"] == 0
    assert dimensions["canvasWidth"] == dimensions["width"]
    assert dimensions["canvasHeight"] == dimensions["height"]
    _assert_clean(errors)


def test_studio_still_loads_with_synthetic_camera_and_no_browser_errors(
    experience_browser, live_server: LiveStudioServer
):
    page = experience_browser.new_page()
    errors: list[str] = []
    page.on("console", lambda message: errors.append(f"console: {message.text}")
            if message.type == "error" else None)
    page.on("pageerror", lambda error: errors.append(f"uncaught: {error}"))
    page.goto(f"{live_server.url}/studio", wait_until="domcontentloaded")
    expect(page.locator("#status-text")).to_have_text("ao vivo", timeout=12_000)
    assert page.locator("#view").count() == 1, "/studio did not serve the existing Live Studio"
    _assert_clean(errors)
    page.close()


@pytest.mark.soak
def test_experience_stability_soak(
    experience_server, instrument_page, record_property
):
    seconds = int(os.environ.get("E2E_SOAK_SECONDS", "180"))
    assert seconds >= 65, "E2E_SOAK_SECONDS must be at least 65 to compare minute 1 with the end"
    page, errors = instrument_page
    crashed: list[str] = []
    page.on("crash", lambda: crashed.append("page crashed"))
    page.on("close", lambda: crashed.append("page closed"))
    _open(page, experience_server.url)
    cdp = page.context.new_cdp_session(page)
    start_frames = page.evaluate("window.__e2eFrames")
    start_raf = page.evaluate("window.__e2eRaf")
    heap_at_minute = None
    for elapsed in range(1, seconds + 1):
        page.wait_for_timeout(1000)
        if elapsed == 60:
            heap_at_minute = cdp.send("Runtime.getHeapUsage")["usedSize"]
    heap_end = cdp.send("Runtime.getHeapUsage")["usedSize"]
    frames = page.evaluate("window.__e2eFrames") - start_frames
    rafs = page.evaluate("window.__e2eRaf") - start_raf
    growth_mb = (heap_end - heap_at_minute) / (1024 * 1024)
    record_property("soak_seconds", seconds)
    record_property("heap_minute_one_bytes", heap_at_minute)
    record_property("heap_end_bytes", heap_end)
    record_property("heap_growth_mb", growth_mb)
    record_property("frames_received", frames)
    record_property("animation_frames", rafs)
    print(f"Experience soak: seconds={seconds} heap_at_60s={heap_at_minute} "
          f"heap_end={heap_end} growth_mb={growth_mb:.2f} frames={frames} raf={rafs}")
    assert crashed == [], "; ".join(crashed)
    assert not page.is_closed(), "Experience page closed during soak"
    assert growth_mb < 50, f"JS heap grew {growth_mb:.2f} MB between minute 1 and end"
    assert frames > seconds * 20, f"frame stream stalled: only {frames} frames in {seconds}s"
    assert rafs > seconds * 20, f"animation callbacks stalled: only {rafs} callbacks in {seconds}s"
    _assert_clean(errors)
