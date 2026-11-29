"""Fixtures for the built Experience browser acceptance and soak suites."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

pytest.importorskip("playwright", reason="install the 'e2e' group for browser tests")

from playwright.sync_api import Browser, Error as PlaywrightError, Playwright

from experience_server import start_experience_server, stop_experience_server

ROOT = Path(__file__).resolve().parents[2]
EXPERIENCE_DIR = ROOT / "experience"


def pytest_configure(config):
    config.addinivalue_line("markers", "e2e: browser end-to-end acceptance tests")
    config.addinivalue_line("markers", "soak: long browser stability soak")


@pytest.fixture(scope="session")
def built_experience():
    node, npm = shutil.which("node"), shutil.which("npm")
    if not node or not npm:
        missing = ", ".join(name for name, path in (("node", node), ("npm", npm)) if not path)
        pytest.skip(f"Experience E2E requires Node.js and npm; missing: {missing}")

    dist = EXPERIENCE_DIR / "dist"
    index = dist / "index.html"
    inputs = [EXPERIENCE_DIR / "package.json", EXPERIENCE_DIR / "package-lock.json"]
    inputs.extend((EXPERIENCE_DIR / "src").rglob("*"))
    stale = not index.is_file() or any(
        path.is_file() and path.stat().st_mtime_ns > index.stat().st_mtime_ns
        for path in inputs
    )
    if stale:
        for command in ((npm, "ci"), (npm, "run", "build")):
            result = subprocess.run(command, cwd=EXPERIENCE_DIR, text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if result.returncode:
                pytest.fail(f"Experience build command failed ({' '.join(command)}):\n{result.stdout}")
    if not index.is_file():
        pytest.skip("Experience build did not produce experience/dist/index.html")
    return dist


@pytest.fixture(scope="session")
def experience_server(built_experience):
    frontend = ROOT / "frontend"
    server = start_experience_server(built_experience, frontend)
    try:
        yield server
    finally:
        stop_experience_server(server)


@pytest.fixture(scope="session")
def experience_browser(playwright: Playwright):
    args = ["--enable-gpu"]
    if sys.platform == "darwin":
        args.append("--use-angle=metal")
    try:
        browser = playwright.chromium.launch(headless=True, args=args)
    except PlaywrightError as exc:
        pytest.skip(f"Playwright Chromium is not installed or could not launch: {exc}")
    yield browser
    browser.close()


@pytest.fixture
def instrument_page(experience_browser: Browser):
    context = experience_browser.new_context()
    context.add_init_script("""
      (() => {
        window.__e2eFrames = 0;
        window.__e2eRaf = 0;
        const NativeWebSocket = window.WebSocket;
        window.WebSocket = function(...args) {
          const socket = new NativeWebSocket(...args);
          socket.addEventListener('message', event => {
            try { if (JSON.parse(event.data).type === 'frame') window.__e2eFrames++; }
            catch (_) {}
          });
          return socket;
        };
        window.WebSocket.prototype = NativeWebSocket.prototype;
        Object.setPrototypeOf(window.WebSocket, NativeWebSocket);
        const nativeRaf = window.requestAnimationFrame.bind(window);
        window.requestAnimationFrame = callback => nativeRaf(time => {
          window.__e2eRaf++;
          callback(time);
        });
      })();
    """)
    page = context.new_page()
    errors: list[str] = []
    page.on("console", lambda message: errors.append(f"console: {message.text}")
            if message.type == "error" else None)
    page.on("pageerror", lambda error: errors.append(f"uncaught: {error}"))
    yield page, errors
    context.close()


@pytest.fixture
def set_experience_phase(experience_server):
    def set_phase(page, phase: str):
        response = page.request.post(f"{experience_server.url}/_e2e/phase/{phase}")
        assert response.ok, f"could not set scripted phase {phase}: HTTP {response.status}"
        page.wait_for_function(
            "phase => window.__e2eFrames > 0 && document.querySelector('canvas')",
            arg=phase,
            timeout=10_000,
        )
        page.wait_for_timeout(100)
    return set_phase
