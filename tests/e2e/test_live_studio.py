"""Browser acceptance checks for the real Live Studio frontend and backend."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import pytest
pytest.importorskip("playwright", reason="install the 'e2e' group for browser tests")

from playwright.sync_api import Browser, Error as PlaywrightError, Page, Playwright, expect

from server import LiveStudioServer, live_server

pytestmark = pytest.mark.e2e


@pytest.fixture
def chromium(playwright: Playwright):
    try:
        browser = playwright.chromium.launch(headless=True)
    except PlaywrightError as exc:
        pytest.skip(f"Playwright Chromium is not installed: {exc}")
    yield browser
    browser.close()


def open_studio(browser: Browser, server: LiveStudioServer, errors: list[str]) -> Page:
    page = browser.new_page()
    page.on("console", lambda message: errors.append(f"console: {message.text}")
            if message.type == "error" else None)
    page.on("pageerror", lambda error: errors.append(f"uncaught: {error}"))
    page.goto(server.url, wait_until="domcontentloaded")
    return page


def wait_live(page: Page, errors: list[str] | None = None) -> None:
    try:
        expect(page.locator("#status-text")).to_have_text("ao vivo", timeout=12_000)
    except AssertionError:
        if errors:
            pytest.fail("browser reported errors before the stream became live: " + "; ".join(errors))
        raise


def assert_visible_controls_reachable(page: Page, viewport: tuple[int, int]) -> None:
    controls = page.locator("button:visible, input:visible, select:visible")
    for index in range(controls.count()):
        control = controls.nth(index)
        control.scroll_into_view_if_needed()
        assert control.is_visible(), f"control {index} is hidden at {viewport}"
        box = control.bounding_box()
        assert box and box["width"] > 0 and box["height"] > 0, (
            f"control {index} has no clickable area at {viewport}"
        )
        hit_target = control.evaluate(
            "node => { const r = node.getBoundingClientRect(); "
            "const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2); "
            "return hit === node || node.contains(hit); }"
        )
        assert hit_target, f"control {index} is covered at {viewport}"


def test_load_streams_frames_without_browser_errors(chromium: Browser, live_server: LiveStudioServer):
    errors: list[str] = []
    page = open_studio(chromium, live_server, errors)
    wait_live(page, errors)
    page.wait_for_function(
        """() => {
          const canvas = document.querySelector('#view');
          if (!canvas || !canvas.width || !canvas.height) return false;
          const data = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
          for (let i = 0; i < data.length; i += 4) {
            if (data[i] || data[i + 1] || data[i + 2]) return true;
          }
          return false;
        }""",
        timeout=12_000,
    )
    assert errors == [], "browser reported errors: " + "; ".join(errors)
    page.close()


def test_calibration_guidance_and_gesture_steps(chromium: Browser, live_server: LiveStudioServer):
    page = open_studio(chromium, live_server, [])
    wait_live(page)
    message = page.locator("#calibration-message")
    live_server.set_phase("no_body")
    message.get_by_text("Nenhuma pessoa detectada.", exact=True).wait_for(timeout=5_000)

    live_server.set_phase("partial_bottom")
    message.get_by_text(
        "Afaste-se da câmera para mostrar os braços inteiros.", exact=True
    ).wait_for(timeout=5_000)

    live_server.set_phase("ready")
    message.get_by_text("Mantenha a posição.", exact=True).wait_for(timeout=3_000)
    page.locator("#calibration-step").get_by_text("Gesto", exact=True).wait_for(timeout=5_000)
    message.get_by_text("Levante um braço acima do ombro.", exact=True).wait_for(timeout=5_000)

    live_server.set_phase("arm_raised")
    page.locator("#calibration-step").get_by_text("Concluído", exact=True).wait_for(timeout=5_000)
    message.get_by_text("Calibração concluída.", exact=True).wait_for(timeout=5_000)
    page.close()


def test_actions_warmup_pending_cancel_marker_and_remote_tab(
    chromium: Browser, live_server: LiveStudioServer
):
    runner = live_server.server.config.loaded_app.state.runner

    def emit_action_gesture(name: str) -> None:
        with runner._lock:
            previous = runner._last_frame_timestamp or 0.0
        timestamp = max(time.monotonic(), previous + 0.001)
        runner._update_actions_for_frame(
            timestamp,
            [SimpleNamespace(name=name)],
            {"state": "ready", "stream": "ok"},
        )

    errors: list[str] = []
    owner = open_studio(chromium, live_server, errors)
    wait_live(owner)
    owner.locator("#action-arm").click()
    owner.locator("#actions-mode").get_by_text("Aquecendo", exact=True).wait_for(timeout=3_000)
    owner.locator("#actions-mode").get_by_text("Armada", exact=True).wait_for(timeout=4_000)

    emit_action_gesture("clap")
    owner.locator("#actions-mode").get_by_text("Pendente", exact=True).wait_for(timeout=4_000)
    owner.keyboard.press("Escape")
    owner.locator("#actions-mode").get_by_text("Armada", exact=True).wait_for(timeout=3_000)
    owner.locator("#action-cancel").wait_for(state="hidden", timeout=3_000)
    assert owner.locator("#actions-markers li").count() == 0

    live_server.set_phase("ready")
    owner.wait_for_timeout(400)
    emit_action_gesture("clap")
    owner.locator("#actions-mode").get_by_text("Pendente", exact=True).wait_for(timeout=4_000)
    owner.locator("#actions-markers li").wait_for(timeout=5_000)
    assert "Marcador em" in owner.locator("#actions-markers").inner_text()

    remote_errors: list[str] = []
    remote = open_studio(chromium, live_server, remote_errors)
    wait_live(remote)
    remote.locator("#armed-banner-text").get_by_text(
        "AÇÕES ARMADAS em outra aba", exact=True
    ).wait_for(timeout=4_000)
    assert remote.locator("#actions-markers li").count() == 0
    assert errors == [], "owner browser reported errors: " + "; ".join(errors)
    assert remote_errors == [], "remote browser reported errors: " + "; ".join(remote_errors)
    remote.close()
    owner.close()


@pytest.mark.parametrize("viewport", [(1440, 900), (1280, 720), (390, 844)])
def test_layout_controls_and_screenshots(
    chromium: Browser,
    live_server: LiveStudioServer,
    tmp_path: Path,
    viewport: tuple[int, int],
):
    page = chromium.new_page(viewport={"width": viewport[0], "height": viewport[1]})
    page.goto(live_server.url, wait_until="domcontentloaded")
    wait_live(page)
    page.evaluate("window.scrollTo(0, 0)")
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    if viewport[0] > 640:
        assert page.locator(".panel-scroll").evaluate(
            "node => node.scrollHeight > node.clientHeight"
        ), f"right panel is not independently scrollable at {viewport}"
    else:
        assert page.evaluate("document.documentElement.scrollHeight > window.innerHeight"), (
            "mobile page must scroll through the full right panel"
        )

    for selector in (".panel-tab",):
        controls = page.locator(selector)
        for index in range(controls.count()):
            control = controls.nth(index)
            control.scroll_into_view_if_needed()
            assert control.is_visible(), f"{selector}[{index}] is not visible at {viewport}"
            assert control.is_enabled(), f"{selector}[{index}] is disabled at {viewport}"
            control.click()
    page.locator("#tab-now").click()
    assert_visible_controls_reachable(page, viewport)

    for selector in (".preset-button", "#calibration-toggle", "#action-arm"):
        controls = page.locator(selector)
        for index in range(controls.count()):
            control = controls.nth(index)
            control.scroll_into_view_if_needed()
            assert control.is_visible(), f"{selector}[{index}] is not visible at {viewport}"
            # The face preset is intentionally disabled until face signals are enabled.
            if control.is_disabled():
                assert selector == ".preset-button" and index == 3
                continue
            control.click()

    page.locator("#calibration-toggle").scroll_into_view_if_needed()
    if page.locator("#calibration-body").is_visible():
        page.locator("#calibration-toggle").click()
        assert not page.locator("#calibration-body").is_visible()
        page.locator("#calibration-toggle").click()

    screenshot = tmp_path / f"live-studio-{viewport[0]}x{viewport[1]}.png"
    page.screenshot(path=str(screenshot), full_page=True)
    assert screenshot.is_file() and screenshot.stat().st_size > 0
    page.close()
