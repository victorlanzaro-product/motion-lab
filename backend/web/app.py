"""Web App — the FastAPI shell around the pipeline.

This layer is deliberately thin. It does not know what a landmark is: it opens a
WebSocket, subscribes to the `PipelineRunner`, and forwards whatever the runner
publishes. All the vision lives upstream, all the drawing lives in the browser.

Two things it does own:

  * **the disconnect.** A closed tab has to reach the runner promptly, or the
    camera stays on with nobody watching. Each connection therefore runs a
    reader alongside the writer — the browser sends nothing, but `receive` is
    what raises when the socket dies, and a send-only handler would not notice
    until the next frame failed to write;
  * **the failure.** A pipeline error is forwarded and the socket closed rather
    than left hanging, so the page can say why the video stopped.
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from backend.dataset.stats import dataset_stats
from backend.web.payload import hello_message
from backend.web.origin import origin_is_allowed
from backend.web.pipeline import PipelineRunner, Subscriber, WebConfig

#: backend/web/app.py -> backend/web -> backend -> project root
FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
logger = logging.getLogger(__name__)


def create_app(
    config: Optional[WebConfig] = None,
    runner: Optional[PipelineRunner] = None,
    frontend_dir: Path = FRONTEND_DIR,
) -> FastAPI:
    """Build the app. `runner` is injectable so tests can supply a fake camera."""
    pipeline = runner if runner is not None else PipelineRunner(config or WebConfig())

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        # Server shutting down: release the webcam even if a client is still
        # attached. A daemon thread would die anyway, but not necessarily before
        # the device handle is closed.
        pipeline.stop()

    app = FastAPI(title="Motion Lab", version="0.5.0", lifespan=lifespan)
    app.state.runner = pipeline

    experience_dir = pipeline.config.experience_dir
    experience_index = experience_dir / "index.html"
    if frontend_dir.is_dir():
        app.mount("/static", StaticFiles(directory=frontend_dir), name="static")
    if experience_dir.is_dir():
        assets_dir = experience_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(experience_index if experience_index.is_file() else frontend_dir / "index.html")

    @app.get("/studio")
    async def studio() -> FileResponse:
        return FileResponse(frontend_dir / "index.html")

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        """Browsers request this automatically; the app has no custom icon."""
        return Response(status_code=204)

    @app.get("/health")
    async def health() -> dict:
        """Enough to tell "server up, camera off" from "camera failed"."""
        return {
            "status": "ok",
            "pipeline": pipeline.state,
            "clients": pipeline.client_count,
            "frames": pipeline.frames_served,
            "error": pipeline.error,
            # Independent of `error` on purpose: the face signal is optional
            # (Sprint 11) and can be unavailable while pose/web are perfectly
            # healthy -- `pipeline.state`/`error` must keep meaning "the whole
            # pipeline", not get muddied by an opt-in layer's own failure.
            "face_error": pipeline.face_error,
            "recording": pipeline.recording_health(),
        }

    @app.get("/report")
    async def report() -> Response:
        """Serve the last Sprint 10 report without generating it in a request."""
        try:
            html = await asyncio.to_thread(pipeline.report_path.read_text, encoding="utf-8")
        except (FileNotFoundError, IsADirectoryError):
            return PlainTextResponse(
                "relatório ainda não gerado — rode scripts/report.py", status_code=404
            )
        return HTMLResponse(html)

    @app.get("/dataset/stats")
    async def get_dataset_stats() -> dict:
        """Read current local coverage without blocking the event loop.

        The CSV is re-read on every request so coverage reflects the latest
        recording; filesystem I/O runs in Starlette's worker thread pool.
        """
        return await run_in_threadpool(
            dataset_stats,
            pipeline.config.dataset_path,
            pipeline.config.record_labels,
        )

    @app.websocket("/ws")
    async def stream(websocket: WebSocket) -> None:
        # Validate before accept, hello, or subscribe. Host is intentionally
        # ignored: browsers control Origin, while Host can be forged by a raw
        # client and must never become an allowlist source. This is not client
        # authentication; it is a browser-origin defense for the local stream.
        origins = websocket.headers.getlist("origin")
        if len(origins) != 1 or not origin_is_allowed(
            origins[0], pipeline.config.allowed_origins
        ):
            await websocket.close(code=1008, reason="Origin not allowed")
            return
        await websocket.accept()
        report_available = await asyncio.to_thread(pipeline.report_available)
        try:
            await websocket.send_json(
                hello_message(
                    visibility_threshold=pipeline.config.visibility_threshold,
                    still_threshold=pipeline.config.motion.still_threshold,
                    preview_width=pipeline.config.preview_width,
                    jpeg_quality=pipeline.config.jpeg_quality,
                    model_schema=pipeline.config.model_schema,
                    record_labels=pipeline.config.record_labels,
                    ml_classes=pipeline.ml_classes(),
                    face_enabled=pipeline.config.face_enabled,
                    hands_enabled=pipeline.config.hands_enabled,
                    report_available=report_available,
                    guidance_config=pipeline.config.guidance,
                    actions_enabled=pipeline.config.actions_enabled,
                    actions_config=pipeline.config.actions,
                )
            )
        except (WebSocketDisconnect, OSError):
            # Uvicorn raises ClientDisconnected (an OSError) if the peer closes
            # while an ASGI send is in flight. There is no subscription yet to
            # clean up, and treating this like a request cancellation avoids
            # reporting an expected socket race as an ASGI application error.
            return

        # Subscribing after the hello guarantees the client holds the landmark
        # table and the bone topology before the first frame that needs them.
        writer = None
        reader = None
        subscriber = pipeline.subscribe(asyncio.get_running_loop())
        try:
            # Every client receives the current shared recorder state immediately
            # after hello, including a second tab joining an active session.
            # This send belongs inside the cleanup region: if it fails, the
            # subscription must still be removed so it cannot keep the camera on.
            await websocket.send_json(pipeline.recording_snapshot_for(subscriber))
            if pipeline.config.actions_enabled:
                await websocket.send_json(pipeline.action_snapshot_for(subscriber))
            writer = asyncio.create_task(_write_frames(websocket, subscriber))
            reader = asyncio.create_task(
                _read_client_messages(websocket, pipeline, subscriber)
            )
            done, pending = await asyncio.wait(
                {writer, reader}, return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()
            # Always let a cancelled task finish unwinding before this handler
            # returns -- an un-awaited task is still mid-cleanup (or could
            # raise something other than `CancelledError`) after this
            # coroutine has already moved on, which used to surface as
            # "Task exception was never retrieved" on server shutdown.
            # `return_exceptions=True` means this call itself never raises.
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            for task in done:
                task.result()  # surface a real bug instead of swallowing it
        except (WebSocketDisconnect, OSError, asyncio.CancelledError):
            # `CancelledError` here is the ASGI server tearing this same
            # coroutine down from outside (shutdown, or the test client's own
            # teardown) while we are still waiting on `pending` above -- the
            # same "client is gone" signal `WebSocketDisconnect` already
            # models, not a bug to propagate. Cleanup below still runs, and
            # the very next checkpoint re-raises into whatever cancelled us,
            # so the cancellation itself is never actually lost.
            pass
        finally:
            try:
                for task in (writer, reader):
                    if task is not None and not task.done():
                        task.cancel()
                tasks = [task for task in (writer, reader) if task is not None]
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)
            finally:
                # A second cancellation during task teardown must not leak a
                # subscriber and keep the shared camera alive.
                pipeline.unsubscribe(subscriber)

    return app


async def _write_frames(websocket: WebSocket, subscriber: Subscriber) -> None:
    """Forward messages until the pipeline reports a fatal error."""
    try:
        while True:
            message = await subscriber.get()
            if message.get("type") == "subscriber_overloaded":
                await websocket.close(
                    code=1013,
                    reason="Control queue overloaded; reconnect for a fresh state snapshot.",
                )
                return
            await websocket.send_json(message)
            if message.get("type") == "error" and message.get("fatal"):
                return
    except (WebSocketDisconnect, OSError):
        # A disconnect can race the reader task: sending the next queued frame
        # may fail before receive() observes the peer's close. The stream
        # handler owns unsubscribe/recorder/action cleanup in its finally.
        return


async def _read_client_messages(
    websocket: WebSocket, pipeline: PipelineRunner, subscriber: Subscriber
) -> None:
    """Handle recorder commands and ignore every other browser message.

    The visual toggles remain client-side. `receive()` lets malformed JSON,
    binary messages, and unknown message types be ignored without ending the
    connection that also carries the live camera stream.
    """
    while True:
        message = await websocket.receive()
        if message.get("type") == "websocket.disconnect":
            return
        raw = message.get("text")
        if not isinstance(raw, str):
            logger.debug("ignoring non-text WebSocket message")
            continue
        try:
            command = json.loads(raw)
        except json.JSONDecodeError:
            logger.debug("ignoring invalid JSON WebSocket message")
            continue
        if not isinstance(command, dict):
            logger.debug("ignoring non-object WebSocket JSON message")
            continue

        command_type = command.get("type")
        if command_type == "record_start":
            label = command.get("label")
            if not isinstance(label, str):
                logger.debug("ignoring malformed record_start message")
                continue
            pipeline.record_start(label, subscriber)
        elif command_type == "record_stop":
            pipeline.record_stop(subscriber)
        elif command_type in {"action_arm", "action_disarm", "action_cancel"}:
            pipeline.action_command(command_type, subscriber)
        else:
            logger.debug("ignoring unknown WebSocket message type: %r", command_type)
            continue


#: Convenience target for `uvicorn backend.web.app:app` with default settings.
app = create_app()
