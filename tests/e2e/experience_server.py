"""Local scripted WebSocket server for the built Motion Lab Experience.

This intentionally has no camera or model dependency: every input is a
contract-shaped frame under test control.
"""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
import uvicorn

BODY_IDS = (0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
            23, 24, 25, 26, 27, 28, 29, 30, 31, 32)
TIMELINE = (
    "no_body", "body", "swipe_right", "both_arms_up", "clap", "wave",
    "pinch", "hand_disappears", "no_body",
)
GESTURES = {
    "swipe_right": "swipe_right",
    "both_arms_up": "both_arms_up",
    "clap": "clap",
    "wave": "wave",
    "pinch": "pinch",
    "arm_raised": "arm_raised",
    "arms_crossed": "arms_crossed",
    "arms_open": "arms_open",
}


def _body() -> dict[str, dict[str, float]]:
    # Pose points use normalized raw coordinates and omit face detail.
    locations = {
        0: (.50, .18), 11: (.59, .34), 12: (.41, .34),
        13: (.68, .48), 14: (.32, .48), 15: (.73, .62), 16: (.27, .62),
        17: (.75, .61), 18: (.25, .61), 19: (.72, .60), 20: (.28, .60),
        21: (.71, .61), 22: (.29, .61), 23: (.56, .61), 24: (.44, .61),
        25: (.56, .77), 26: (.44, .77), 27: (.56, .93), 28: (.44, .93),
        29: (.58, .94), 30: (.42, .94), 31: (.61, .95), 32: (.39, .95),
    }
    return {str(index): {"x": x, "y": y, "v": .96}
            for index, (x, y) in locations.items() if index in BODY_IDS}


def _hand(side: str, x: float) -> dict:
    points = {str(index): {"x": x + (index % 4) * .006,
                           "y": .59 - (index // 4) * .018}
              for index in range(21)}
    return {"side": side, "score": .97, "points": points,
            "pinch": .12, "openness": .42}


class ScriptedExperienceServer:
    def __init__(self, url: str, server: uvicorn.Server, thread: threading.Thread,
                 state: dict):
        self.url, self.server, self.thread, self._state = url, server, thread, state

    def set_phase(self, phase: str) -> None:
        if phase not in (*TIMELINE, "arm_raised", "arms_crossed", "arms_open"):
            raise ValueError(f"unknown scripted frame phase: {phase}")
        self._state["phase"] = phase
        self._state["phase_changed"] = time.monotonic()
        self._state["pinned"] = True


def start_experience_server(experience_dir: Path, frontend_dir: Path) -> ScriptedExperienceServer:
    state = {"phase": "no_body", "phase_changed": time.monotonic(), "frame_index": 0}
    app = FastAPI()
    assets_dir = experience_dir / "assets"
    app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")

    @app.get("/")
    async def index():
        return FileResponse(experience_dir / "index.html")

    @app.get("/studio")
    async def studio():
        return FileResponse(frontend_dir / "index.html")

    @app.get("/favicon.ico")
    async def favicon():
        return Response(status_code=204)

    @app.post("/_e2e/phase/{phase}")
    async def set_phase(phase: str):
        if phase not in (*TIMELINE, "arm_raised", "arms_crossed", "arms_open"):
            return Response(status_code=404)
        state["phase"] = phase
        state["phase_changed"] = time.monotonic()
        state["pinned"] = True
        return {"phase": phase}

    @app.websocket("/ws")
    async def stream(websocket: WebSocket):
        await websocket.accept()
        state["phase"] = "no_body"
        state["pinned"] = False
        start = time.monotonic()
        sent_gesture_phase = None
        try:
            while True:
                elapsed = time.monotonic() - start
                # Every two seconds the server progresses through the complete
                # requested scripted timeline. Tests can pin a phase over HTTP.
                if elapsed > 2 and not state.get("pinned", False):
                    index = min(int((elapsed - 2) // 2), len(TIMELINE) - 1)
                    state["phase"] = TIMELINE[index]
                phase = state["phase"]
                state["frame_index"] += 1
                no_body = phase == "no_body"
                body = {} if no_body else _body()
                hands = [] if no_body or phase == "hand_disappears" else [
                    _hand("left", .68), _hand("right", .32)
                ]
                if phase == "both_arms_up":
                    body["15"]["y"] = body["16"]["y"] = .14
                    body["13"]["y"] = body["14"]["y"] = .22
                gesture = GESTURES.get(phase) if phase != sent_gesture_phase else None
                if phase != sent_gesture_phase:
                    sent_gesture_phase = phase
                frame = {
                    "type": "frame", "frame_index": state["frame_index"],
                    "body": body, "hands": hands,
                    "hands_status": {"available": True, "reason": None},
                    "guidance": {"state": "no_body" if no_body else "ready",
                                 "stable": not no_body},
                    "gestures": ([{"name": gesture, "side": None,
                                   "frame_index": state["frame_index"]}]
                                 if gesture else []),
                    "fps": 30,
                }
                await websocket.send_json(frame)
                await asyncio.sleep(1 / 30)
        except (WebSocketDisconnect, OSError):
            return

    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port,
                                           log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 8
    while not server.started and time.monotonic() < deadline:
        if not thread.is_alive():
            raise RuntimeError("Experience E2E server exited before startup")
        time.sleep(.02)
    if not server.started:
        server.should_exit = True
        thread.join(timeout=3)
        raise RuntimeError("Experience E2E server startup timed out")
    return ScriptedExperienceServer(url, server, thread, state)


def stop_experience_server(server: ScriptedExperienceServer) -> None:
    server.server.should_exit = True
    server.thread.join(timeout=5)
