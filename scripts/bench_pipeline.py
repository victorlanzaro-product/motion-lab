"""Benchmark pose, feature, JPEG, and live camera capture stages.

The default sequence is deterministic synthetic imagery. Use ``--camera N
--seconds S`` for a live capture run; camera frames stay in memory and only
numeric timing summaries are written to the JSON output.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from backend.camera import CameraConfig, CameraEngine, Frame
from backend.features import extract
from backend.vision import PoseConfig, PoseDetector, ensure_model
from backend.web.payload import encode_preview


@dataclass(frozen=True)
class Config:
    pose_width: int
    preview_width: int
    jpeg_quality: int
    jpeg_optimize: bool


@dataclass
class CaptureResult:
    mode: str
    frames: list[Frame]
    read_ms: list[float]
    elapsed_seconds: float
    frames_read: int


class LatestFrameReader:
    """Camera reader prototype with a bounded one-frame handoff buffer."""

    def __init__(self, camera: CameraEngine):
        self.camera = camera
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._latest: Optional[Frame] = None
        self._done = False
        self.read_ms: list[float] = []
        self.frames_read = 0
        self.thread = threading.Thread(target=self._run, name="bench-latest-camera", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                started = time.perf_counter()
                frame = self.camera.read()
                elapsed_ms = (time.perf_counter() - started) * 1000
                with self._condition:
                    self.read_ms.append(elapsed_ms)
                    if frame is not None:
                        self._latest = frame
                        self.frames_read += 1
                    self._condition.notify_all()
                if frame is None:
                    time.sleep(0.005)
        finally:
            with self._condition:
                self._done = True
                self._condition.notify_all()

    def next_after(self, frame_index: int, timeout: float) -> Optional[Frame]:
        deadline = time.monotonic() + timeout
        with self._condition:
            while True:
                if self._latest is not None and self._latest.index > frame_index:
                    return self._latest
                if self._done:
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(remaining)

    def stop(self) -> None:
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        self.thread.join(timeout=2.0)


def synthetic_frames(count: int, width: int = 1280, height: int = 720) -> list[Frame]:
    """Create repeatable frames with a simple person-like silhouette."""
    frames = []
    yy, xx = np.indices((height, width))
    for index in range(count):
        image = np.zeros((height, width, 3), dtype=np.uint8)
        image[:, :, 0] = ((xx // 16 + yy // 16 + index) % 2) * 18 + 32
        cx = width // 2 + index % 7 - 3
        color = (220, 220, 220)
        cv2.circle(image, (cx, height // 5), width // 20, color, -1)
        cv2.line(image, (cx, height // 5 + width // 20), (cx, height * 3 // 5), color, width // 30)
        cv2.line(image, (cx, height * 2 // 5), (width * 2 // 5, height // 2), color, width // 35)
        cv2.line(image, (cx, height * 2 // 5), (width * 3 // 5, height // 2), color, width // 35)
        cv2.line(image, (cx, height * 3 // 5), (width * 9 // 20, height * 9 // 10), color, width // 30)
        cv2.line(image, (cx, height * 3 // 5), (width * 11 // 20, height * 9 // 10), color, width // 30)
        frames.append(Frame(image=image, index=index, timestamp=1000.0 + index / 30))
    return frames


def resize_for_benchmark(frame: Frame, width: int) -> Frame:
    """Benchmark a reduced pose input without altering captured identity."""
    if width <= 0 or frame.width <= width:
        return frame
    height = max(1, int(round(frame.height * width / frame.width)))
    image = cv2.resize(frame.image, (width, height), interpolation=cv2.INTER_AREA)
    return Frame(image=image, index=frame.index, timestamp=frame.timestamp)


def _reservoir_add(
    frames: list[Frame], frame: Frame, seen: int, limit: int, rng: random.Random
) -> None:
    if len(frames) < limit:
        frames.append(frame)
        return
    slot = rng.randrange(seen)
    if slot < limit:
        frames[slot] = frame


def capture_live(
    camera_index: int,
    seconds: float,
    mode: str,
    *,
    max_frames: int = 60,
    camera_factory: Optional[Callable[[CameraConfig], CameraEngine]] = None,
) -> CaptureResult:
    """Capture a bounded, ordered frame sample; no pixels leave memory."""
    if mode not in ("sync", "latest_thread"):
        raise ValueError("mode must be 'sync' or 'latest_thread'")
    if seconds <= 0 or max_frames < 1:
        raise ValueError("seconds and max_frames must be positive")
    config = CameraConfig(index=camera_index, width=1280, height=720)
    camera = (camera_factory or (lambda cfg: CameraEngine(config=cfg)))(config)
    frames: list[Frame] = []
    read_ms: list[float] = []
    seen = 0
    rng = random.Random(20261129)
    started = 0.0
    reader: Optional[LatestFrameReader] = None
    try:
        camera.open()
        started = time.monotonic()
        deadline = started + seconds
        if mode == "sync":
            while time.monotonic() < deadline:
                read_started = time.perf_counter()
                frame = camera.read()
                read_ms.append((time.perf_counter() - read_started) * 1000)
                if frame is None:
                    time.sleep(0.005)
                    continue
                seen += 1
                _reservoir_add(frames, frame, seen, max_frames, rng)
        else:
            reader = LatestFrameReader(camera)
            reader.start()
            last_index = -1
            while time.monotonic() < deadline:
                frame = reader.next_after(last_index, min(0.1, max(0.0, deadline - time.monotonic())))
                if frame is None:
                    continue
                last_index = frame.index
                seen += 1
                _reservoir_add(frames, frame, seen, max_frames, rng)
            reader.stop()
            read_ms = list(reader.read_ms)
            seen = reader.frames_read
    finally:
        if reader is not None:
            reader.stop()
        camera.close()

    frames.sort(key=lambda item: item.index)
    if not frames:
        raise RuntimeError(f"camera {camera_index} produced no frames in {seconds:.1f}s ({mode})")
    return CaptureResult(
        mode=mode,
        frames=frames,
        read_ms=read_ms,
        elapsed_seconds=time.monotonic() - started,
        frames_read=seen,
    )


def capture_summary(capture: CaptureResult) -> dict:
    values = capture.read_ms
    median = statistics.median(values) if values else None
    mad = statistics.median(abs(v - median) for v in values) if values else None
    p95 = _percentile(values, 95) if values else None
    return {
        "mode": capture.mode,
        "elapsed_seconds": capture.elapsed_seconds,
        "frames_read": capture.frames_read,
        "sampled_frames": len(capture.frames),
        "read_fps": capture.frames_read / capture.elapsed_seconds if capture.elapsed_seconds else 0,
        "capture_ms": {"median": median, "mad": mad, "p95": p95},
    }


def _percentile(values: list[float], p: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), p))


def run_config(
    config: Config,
    frames: list[Frame],
    repeats: int,
    model_path: Path,
    *,
    require_detection: bool = False,
    capture_metrics: Optional[dict] = None,
) -> dict:
    samples: dict[str, list[float]] = {
        k: [] for k in ("resize_ms", "pose_ms", "features_ms", "preview_ms", "total_ms")
    }
    encoded_bytes: list[int] = []
    detected_by_index: dict[int, bool] = {}
    run_medians: dict[str, list[float]] = {key: [] for key in samples}
    with PoseDetector(config=PoseConfig(model_path=model_path)) as detector:
        for repeat in range(repeats):
            repeat_values = {key: [] for key in samples}
            span = max(frames[-1].timestamp - frames[0].timestamp, len(frames) / 30)
            for frame in frames:
                frame = Frame(frame.image, frame.index, frame.timestamp + repeat * span)
                started = time.perf_counter()
                resize_started = time.perf_counter()
                pose_frame = resize_for_benchmark(frame, config.pose_width)
                resize_ms = (time.perf_counter() - resize_started) * 1000
                snapshot = detector.detect(pose_frame)
                pose_ms = snapshot.inference_ms
                stage_started = time.perf_counter()
                features = extract(snapshot)
                features_ms = (time.perf_counter() - stage_started) * 1000
                stage_started = time.perf_counter()
                preview = encode_preview(
                    frame.image,
                    width=config.preview_width,
                    quality=config.jpeg_quality,
                    optimize=config.jpeg_optimize,
                )
                preview_ms = (time.perf_counter() - stage_started) * 1000
                total_ms = (time.perf_counter() - started) * 1000
                repeat_values["pose_ms"].append(pose_ms)
                repeat_values["resize_ms"].append(resize_ms)
                repeat_values["features_ms"].append(features_ms)
                repeat_values["preview_ms"].append(preview_ms)
                repeat_values["total_ms"].append(total_ms)
                for key, value in repeat_values.items():
                    samples[key].append(value[-1])
                encoded_bytes.append(preview["bytes"])
                if repeat == 0:
                    detected_by_index[frame.index] = snapshot.detected
            for key, values in repeat_values.items():
                run_medians[key].append(statistics.median(values))

    detected_frames = sum(detected_by_index.values())
    frame_count = len(detected_by_index)
    detection_rate = detected_frames / frame_count if frame_count else 0.0
    result = asdict(config)
    result["detected_frames"] = detected_frames
    result["frame_count"] = frame_count
    result["detection_rate"] = detection_rate
    result["detection_eligible"] = detection_rate >= 0.8
    if require_detection and not result["detection_eligible"]:
        result["accepted"] = False
        result["refusal_reason"] = "detection rate below 80%; timing and JPEG measurements withheld"
        return result

    result.update({
        key: {
            "median": statistics.median(run_medians[key]),
            "mad": statistics.median(abs(v - statistics.median(run_medians[key])) for v in run_medians[key]),
            "p95": _percentile(values, 95),
        }
        for key, values in samples.items()
    })
    result["jpeg_bytes_median"] = int(statistics.median(encoded_bytes))
    result["accepted"] = True
    if capture_metrics is not None:
        result["capture_ms"] = capture_metrics["capture_ms"]
        result["capture_read_fps"] = capture_metrics["read_fps"]
    return result


def print_result(result: dict, sequence: str) -> None:
    prefix = (
        f"{sequence:12} pose={result['pose_width']:4} preview={result['preview_width']:3} "
        f"q={result['jpeg_quality']:2} opt={'on' if result['jpeg_optimize'] else 'off'} "
        f"det={result['detection_rate']:.0%}"
    )
    if result.get("accepted") is False:
        print(f"{prefix} REJECTED (<80%; timing numbers withheld)")
        return
    pose = result["pose_ms"]
    jpeg = result["preview_ms"]
    total = result["total_ms"]
    capture = result.get("capture_ms")
    capture_text = (
        f" capture={capture['median']:.2f}±{capture['mad']:.2f}/{capture['p95']:.2f} ms"
        if capture and capture["median"] is not None
        else ""
    )
    print(
        f"{prefix} pose={pose['median']:.2f}±{pose['mad']:.2f}/{pose['p95']:.2f} ms "
        f"jpeg={jpeg['median']:.2f}±{jpeg['mad']:.2f} ms "
        f"total={total['median']:.2f}±{total['mad']:.2f}/{total['p95']:.2f} ms "
        f"bytes={result['jpeg_bytes_median']}{capture_text}"
    )


def eligible_verdicts(results: list[dict]) -> list[str]:
    """Pair configs only when both sides meet the 80% live detection gate."""
    knobs = {
        "pose_input_width": ("pose_width", 1280, (960, 640)),
        "preview_width": ("preview_width", 640, (480,)),
        "jpeg_quality": ("jpeg_quality", 70, (60,)),
        "jpeg_optimize": ("jpeg_optimize", False, (True,)),
    }
    numeric_axes = ("pose_width", "preview_width", "jpeg_quality", "jpeg_optimize")
    eligible = [
        row for row in results
        if row.get("accepted") is True and row.get("detection_rate", 0.0) >= 0.8
    ]
    verdicts = []
    for label, (axis, baseline, alternatives) in knobs.items():
        deltas = []
        for alternate in alternatives:
            ignored = {axis}
            for row in eligible:
                if row[axis] != baseline:
                    continue
                companions = [
                    other for other in eligible
                    if other[axis] == alternate
                    and other.get("capture_mode") == row.get("capture_mode")
                    and all(other[key] == row[key] for key in numeric_axes if key not in ignored)
                ]
                for other in companions:
                    base_total = row["total_ms"]["median"]
                    if base_total > 0:
                        deltas.append((other["total_ms"]["median"] - base_total) / base_total * 100)
        if deltas:
            delta = statistics.median(deltas)
            direction = "faster" if delta < 0 else "slower"
            verdicts.append(
                f"VERDICT {label}: median total time was {abs(delta):.1f}% {direction} "
                f"across {len(deltas)} paired configs; every included config had ≥80% detections."
            )
    reader_pairs = []
    for sync_row in eligible:
        if sync_row.get("capture_mode") != "sync":
            continue
        threaded = next((
            row for row in eligible
            if row.get("capture_mode") == "latest_thread"
            and all(row[key] == sync_row[key] for key in numeric_axes)
        ), None)
        if threaded is not None:
            reader_pairs.append((sync_row, threaded))
    if reader_pairs:
        sync_fps = statistics.median(pair[0]["capture_read_fps"] for pair in reader_pairs)
        thread_fps = statistics.median(pair[1]["capture_read_fps"] for pair in reader_pairs)
        change = (thread_fps - sync_fps) / sync_fps * 100 if sync_fps > 0 else 0.0
        direction = "higher" if change >= 0 else "lower"
        verdicts.append(
            f"VERDICT capture_reader: latest-frame thread read rate was {abs(change):.1f}% "
            f"{direction} than synchronous across {len(reader_pairs)} paired configs; "
            "every included config had ≥80% detections."
        )
    return verdicts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("bench_pipeline.json"))
    parser.add_argument("--fixture", type=Path, help="Optional image path, benchmarked separately")
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--camera", type=int, help="Live camera index; requires --seconds")
    parser.add_argument("--seconds", type=float, help="Capture duration for each live read mode")
    parser.add_argument("--max-live-frames", type=int, default=60,
                        help="Maximum in-memory frame sample retained per live mode")
    parser.add_argument("--model", type=Path, default=Path("models/pose_landmarker_lite.task"))
    args = parser.parse_args()
    if args.frames < 1 or args.repeats < 1:
        parser.error("--frames and --repeats must be positive")
    if (args.camera is None) != (args.seconds is None):
        parser.error("--camera and --seconds must be supplied together")
    if args.camera is not None and args.camera < 0:
        parser.error("--camera must be a non-negative index")
    if args.seconds is not None and args.seconds <= 0:
        parser.error("--seconds must be positive")
    if args.max_live_frames < 1:
        parser.error("--max-live-frames must be positive")
    if args.camera is not None and args.fixture is not None:
        parser.error("--fixture cannot be combined with live --camera mode")

    model = ensure_model(args.model)
    configs = [
        Config(pose_width, preview_width, quality, optimize)
        for pose_width in (1280, 960, 640)
        for preview_width in (640, 480)
        for quality in (70, 60)
        for optimize in (False, True)
    ]
    results = []
    capture_modes = []
    verdicts = []
    if args.camera is not None:
        for mode in ("sync", "latest_thread"):
            capture = capture_live(
                args.camera,
                args.seconds,
                mode,
                max_frames=args.max_live_frames,
            )
            mode_summary = capture_summary(capture)
            capture_modes.append(mode_summary)
            print(
                f"CAPTURE {mode}: {mode_summary['frames_read']} frames / "
                f"{mode_summary['read_fps']:.1f} fps, read "
                f"{mode_summary['capture_ms']['median']:.2f}±"
                f"{mode_summary['capture_ms']['mad']:.2f}/"
                f"{mode_summary['capture_ms']['p95']:.2f} ms; retained "
                f"{mode_summary['sampled_frames']} frames in memory"
            )
            for config in configs:
                result = run_config(
                    config,
                    capture.frames,
                    args.repeats,
                    model,
                    require_detection=True,
                    capture_metrics=mode_summary,
                )
                result["sequence"] = "live"
                result["capture_mode"] = mode
                results.append(result)
                print_result(result, mode)
            del capture
        verdicts = eligible_verdicts(results)
        for verdict in verdicts:
            print(verdict)
    else:
        sequences = {"synthetic": synthetic_frames(args.frames)}
        if args.fixture:
            image = cv2.imread(str(args.fixture), cv2.IMREAD_COLOR)
            if image is None:
                parser.error(f"could not read fixture image: {args.fixture}")
            sequences[f"fixture:{args.fixture}"] = [
                Frame(image=image, index=i, timestamp=2000.0 + i / 30)
                for i in range(args.frames)
            ]
        for sequence_name, frames in sequences.items():
            for config in configs:
                result = run_config(config, frames, args.repeats, model)
                result["sequence"] = sequence_name
                results.append(result)
                print_result(result, sequence_name)

    payload = {
        "model": str(model),
        "frames_per_repeat": args.frames,
        "repeats": args.repeats,
        "capture_modes": capture_modes,
        "verdicts": verdicts,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"JSON: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
