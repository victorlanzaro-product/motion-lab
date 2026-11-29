from __future__ import annotations

import datetime as dt
import logging
import plistlib
import subprocess
import threading
from pathlib import Path

import pytest

from scripts import kiosk


class FakeChild:
    def __init__(self, polls: list[int | None]):
        self.polls = iter(polls)
        self.last = None
        self.terminated = False
        self.killed = False

    def poll(self):
        self.last = next(self.polls, self.last)
        return self.last

    def terminate(self):
        self.terminated = True
        self.last = 0

    def wait(self, timeout=None):
        return self.last

    def kill(self):
        self.killed = True
        self.last = -9


def logger() -> logging.Logger:
    result = logging.Logger("test-kiosk")
    result.addHandler(logging.NullHandler())
    return result


def test_crash_restarts_with_exponential_backoff():
    stop = threading.Event()
    children = [FakeChild([1]), FakeChild([1]), FakeChild([None])]
    waits: list[float] = []

    def wait(seconds):
        waits.append(seconds)
        if len(waits) == 3:
            stop.set()

    watchdog = kiosk.KioskWatchdog(
        spawn=lambda: children.pop(0), health=lambda _port: True,
        wait=wait, stop_event=stop, logger=logger(), backoff=2, backoff_cap=10,
    )
    watchdog.run()
    assert waits == [2, 4, 5.0]


def test_k_failed_health_checks_restart_child():
    stop = threading.Event()
    children = [FakeChild([None] * 10), FakeChild([None] * 10)]
    health_results = iter([False, False, True])
    waits: list[float] = []

    def wait(seconds):
        waits.append(seconds)
        if len(waits) == 3:
            stop.set()

    watchdog = kiosk.KioskWatchdog(
        spawn=lambda: children.pop(0), health=lambda _port: next(health_results),
        wait=wait, stop_event=stop, logger=logger(), failures=2, backoff=3,
    )
    watchdog.run()
    assert waits == [5.0, 3, 5.0]


def test_daily_restart_happens_once_per_day():
    stop = threading.Event()
    children = [FakeChild([None] * 10), FakeChild([None] * 10)]
    times = iter([
        dt.datetime(2026, 11, 29, 3, 59),
        dt.datetime(2026, 11, 29, 4, 1),
        dt.datetime(2026, 11, 29, 4, 2),
    ])
    waits: list[float] = []

    def wait(seconds):
        waits.append(seconds)
        if len(waits) == 2:
            stop.set()

    watchdog = kiosk.KioskWatchdog(
        spawn=lambda: children.pop(0), health=lambda _port: True,
        now=lambda: next(times), wait=wait, stop_event=stop, logger=logger(),
        daily_restart=dt.time(4, 0),
    )
    watchdog.run()
    assert waits == [2, 5.0]


def test_shutdown_stops_child_cleanly():
    stop = threading.Event()
    child = FakeChild([None])

    def wait(_seconds):
        stop.set()  # equivalent to SIGTERM/SIGINT setting the stop event

    kiosk.KioskWatchdog(
        spawn=lambda: child, health=lambda _port: True,
        wait=wait, stop_event=stop, logger=logger(),
    ).run()
    assert child.terminated
    assert not child.killed


def test_plist_template_renders_as_valid_launch_agent():
    template = Path("deploy/macos/com.motionlab.experience.plist.template").read_text()
    values = {
        "__REPO_ROOT__": "/Users/test/Motion Lab",
        "__UV_PATH__": "/Users/test/.local/bin/uv",
        "__PATH__": "/Users/test/.local/bin:/usr/bin:/bin",
        "__LOG_DIR__": "/Users/test/Library/Logs/MotionLab",
    }
    for marker, value in values.items():
        import html

        template = template.replace(marker, html.escape(value, quote=True))
    plist = plistlib.loads(template.encode())
    assert plist["Label"] == "com.motionlab.experience"
    assert plist["RunAtLoad"] is True and plist["KeepAlive"] is True
    assert plist["WorkingDirectory"] == values["__REPO_ROOT__"]
    assert plist["ProgramArguments"][:4] == [values["__UV_PATH__"], "run", "python", "scripts/kiosk.py"]


def test_deployment_scripts_are_executable():
    for path in (Path("deploy/macos/install.sh"), Path("deploy/macos/uninstall.sh")):
        assert path.stat().st_mode & 0o111


class FakeSocket:
    def __init__(self, chunks: list[bytes]):
        self.chunks = list(chunks)
        self.buffer = bytearray()
        self.sent = b""
        self.timeout = None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def settimeout(self, value):
        self.timeout = value

    def sendall(self, value):
        self.sent += value

    def recv(self, count):
        while not self.buffer and self.chunks:
            self.buffer.extend(self.chunks.pop(0))
        result = bytes(self.buffer[:count])
        del self.buffer[:count]
        return result


@pytest.mark.parametrize("split_every_byte", [False, True])
def test_websocket_hello_preserves_upgrade_bytes_already_received(monkeypatch, split_every_byte):
    frame = b'\x81\x10{"type":"hello"}'
    upgrade = (
        b"HTTP/1.1 101 Switching Protocols\r\n"
        b"Upgrade: websocket\r\nConnection: Upgrade\r\n\r\n"
    )
    response = upgrade + frame
    chunks = [bytes([value]) for value in response] if split_every_byte else [response]
    fake_socket = FakeSocket(chunks)
    monkeypatch.setattr(kiosk.socket, "create_connection", lambda *_args, **_kwargs: fake_socket)

    assert kiosk.websocket_hello(8123)
    assert b"GET /ws HTTP/1.1" in fake_socket.sent
    assert b"Origin: http://127.0.0.1:8123" in fake_socket.sent
