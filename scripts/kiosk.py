"""Keep the local Motion Lab Experience available for an all-day kiosk."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
from logging.handlers import RotatingFileHandler
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Sequence

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = Path.home() / "Library" / "Logs" / "MotionLab" / "kiosk.log"


def structured_logger(path: Path = LOG_PATH) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("motionlab.kiosk")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = RotatingFileHandler(path, maxBytes=2_000_000, backupCount=5, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    return logger


def log_event(logger: logging.Logger, event: str, **fields: object) -> None:
    logger.info(json.dumps({"time": dt.datetime.now(dt.timezone.utc).isoformat(), "event": event, **fields}, separators=(",", ":")))


def _read_exact(sock: socket.socket, count: int, buffered: bytearray | None = None) -> bytes:
    data = bytearray()
    if buffered:
        available = min(count, len(buffered))
        data.extend(buffered[:available])
        del buffered[:available]
    while len(data) < count:
        part = sock.recv(count - len(data))
        if not part:
            raise OSError("WebSocket closed before hello")
        data.extend(part)
    return bytes(data)


def websocket_hello(port: int, timeout: float = 2.0) -> bool:
    """Connect locally and require the first WebSocket message to be hello."""
    key = __import__("base64").b64encode(os.urandom(16)).decode("ascii")
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        request = (
            f"GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\n"
            f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n"
            f"Origin: http://127.0.0.1:{port}\r\n\r\n"
        )
        sock.sendall(request.encode("ascii"))
        response = bytearray()
        header_end = -1
        while header_end < 0:
            chunk = sock.recv(4096)
            if not chunk:
                return False
            response.extend(chunk)
            if len(response) > 16384:
                return False
            header_start = response.find(b"\r\n\r\n")
            if header_start >= 0:
                header_end = header_start + 4
        if b" 101 " not in bytes(response[:header_end]).split(b"\r\n", 1)[0]:
            return False
        buffered = bytearray(response[header_end:])
        _first, second = _read_exact(sock, 2, buffered)
        opcode = _first & 0x0F
        size = second & 0x7F
        if size == 126:
            size = int.from_bytes(_read_exact(sock, 2, buffered), "big")
        elif size == 127:
            size = int.from_bytes(_read_exact(sock, 8, buffered), "big")
        if second & 0x80:
            mask = _read_exact(sock, 4, buffered)
        else:
            mask = b""
        payload = _read_exact(sock, size, buffered)
        if mask:
            payload = bytes(value ^ mask[index % 4] for index, value in enumerate(payload))
        if opcode != 1:
            return False
        try:
            return json.loads(payload).get("type") == "hello"
        except (ValueError, AttributeError):
            return False


def check_health(port: int, timeout: float = 2.0) -> bool:
    try:
        request = urllib.request.Request(f"http://127.0.0.1:{port}/", method="GET")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if not 200 <= response.status < 400:
                return False
        return websocket_hello(port, timeout)
    except (OSError, urllib.error.URLError, TimeoutError):
        return False


def daily_restart_due(now: dt.datetime, when: dt.time, last_restart_date: dt.date | None) -> bool:
    return now.time().replace(tzinfo=None) >= when and last_restart_date != now.date()


class KioskWatchdog:
    """Dependency-injected loop for deterministic watchdog tests."""

    def __init__(
        self,
        *,
        port: int = 8000,
        interval: float = 5.0,
        failures: int = 3,
        backoff: float = 2.0,
        backoff_cap: float = 60.0,
        daily_restart: dt.time | None = None,
        child_args: Sequence[str] = (),
        spawn: Callable[[], object] | None = None,
        health: Callable[[int], bool] = check_health,
        now: Callable[[], dt.datetime] = dt.datetime.now,
        wait: Callable[[float], object] | None = None,
        stop_event: threading.Event | None = None,
        logger: logging.Logger | None = None,
    ):
        self.port, self.interval, self.failures = port, interval, failures
        self.backoff, self.backoff_cap = backoff, backoff_cap
        self.daily_restart, self.child_args = daily_restart, tuple(child_args)
        self.spawn = spawn or self._spawn_child
        self.health, self.now = health, now
        self.stop_event = stop_event or threading.Event()
        self.wait = wait or self.stop_event.wait
        self.logger = logger or structured_logger()
        self.child: object | None = None
        self.last_daily_restart: dt.date | None = None
        self.restart_count = 0

    def _spawn_child(self):
        command = ["uv", "run", "python", "scripts/experience.py", "--port", str(self.port), *self.child_args]
        return subprocess.Popen(command, cwd=ROOT, start_new_session=True)

    @staticmethod
    def _poll(child: object) -> int | None:
        return child.poll()  # type: ignore[attr-defined]

    def _stop_child(self) -> None:
        child, self.child = self.child, None
        if child is None:
            return
        if self._poll(child) is None:
            child.terminate()  # type: ignore[attr-defined]
            try:
                child.wait(timeout=10)  # type: ignore[attr-defined]
            except subprocess.TimeoutExpired:
                child.kill()  # type: ignore[attr-defined]
                child.wait()  # type: ignore[attr-defined]

    def _restart(self, reason: str) -> None:
        self._stop_child()
        delay = min(self.backoff * (2**self.restart_count), self.backoff_cap)
        self.restart_count += 1
        log_event(self.logger, "restart", reason=reason, delay_seconds=delay)
        if not self.stop_event.is_set():
            self.wait(delay)

    def run(self) -> None:
        consecutive_failures = 0
        if self.daily_restart:
            started_at = self.now()
            if started_at.time().replace(tzinfo=None) >= self.daily_restart:
                # Starting after the scheduled time should not cause an immediate bounce.
                self.last_daily_restart = started_at.date()
        log_event(self.logger, "watchdog_started", port=self.port)
        try:
            while not self.stop_event.is_set():
                if self.child is None:
                    self.child = self.spawn()
                    log_event(self.logger, "child_started", port=self.port)
                    consecutive_failures = 0
                exit_code = self._poll(self.child)
                if exit_code is not None:
                    self._restart("process_exited")
                    continue
                now = self.now()
                if self.daily_restart and daily_restart_due(now, self.daily_restart, self.last_daily_restart):
                    self.last_daily_restart = now.date()
                    self._restart("daily_restart")
                    continue
                if self.health(self.port):
                    consecutive_failures = 0
                    self.restart_count = 0
                else:
                    consecutive_failures += 1
                    log_event(self.logger, "health_failed", failures=consecutive_failures)
                    if consecutive_failures >= self.failures:
                        consecutive_failures = 0
                        self._restart("health_failed")
                        continue
                self.wait(self.interval)
        finally:
            self._stop_child()
            log_event(self.logger, "watchdog_stopped")


def parse_daily_restart(value: str) -> dt.time:
    try:
        return dt.datetime.strptime(value, "%H:%M").time()
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use HH:MM, por exemplo 04:00") from exc


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Monitora a experiência Motion Lab para uso em quiosque.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument("--failures", type=int, default=3, help="falhas seguidas antes de reiniciar")
    parser.add_argument("--backoff", type=float, default=2.0)
    parser.add_argument("--backoff-cap", type=float, default=60.0)
    parser.add_argument("--daily-restart", type=parse_daily_restart)
    parser.add_argument("experience_args", nargs=argparse.REMAINDER, help="argumentos passados ao scripts/experience.py após --")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    if args.port < 1 or args.port > 65535 or args.interval <= 0 or args.failures < 1:
        raise SystemExit("porta, intervalo ou número de falhas inválido")
    child_args = args.experience_args[1:] if args.experience_args[:1] == ["--"] else args.experience_args
    watchdog = KioskWatchdog(
        port=args.port,
        interval=args.interval,
        failures=args.failures,
        backoff=args.backoff,
        backoff_cap=args.backoff_cap,
        daily_restart=args.daily_restart,
        child_args=child_args,
    )
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda _signum, _frame: watchdog.stop_event.set())
    watchdog.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
