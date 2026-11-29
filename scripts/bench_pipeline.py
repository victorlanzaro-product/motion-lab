"""Benchmark pose, feature, and JPEG stages without opening a camera.

The default sequence is deterministic synthetic imagery with an articulated
silhouette. If ``--fixture`` is supplied, the image is also benchmarked as a
separate sequence. Results are medians across repeats, with median absolute
deviation and p95 stage times; the complete records are written to JSON.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from backend.camera import Frame
from backend.features import extract
from backend.vision import PoseConfig, PoseDetector, ensure_model
from backend.web.payload import encode_preview


@dataclass(frozen=True)
class Config:
    pose_width: int
    preview_width: int
    jpeg_quality: int
    jpeg_optimize: bool | None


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


def _percentile(values: list[float], p: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), p))


def run_config(
    config: Config,
    frames: list[Frame],
    repeats: int,
    model_path: Path,
) -> dict:
    samples: dict[str, list[float]] = {
        k: [] for k in ("resize_ms", "pose_ms", "features_ms", "preview_ms", "total_ms")
    }
    encoded_bytes: list[int] = []
    detected: list[bool] = []
    run_medians: dict[str, list[float]] = {key: [] for key in samples}
    with PoseDetector(config=PoseConfig(model_path=model_path)) as detector:
        for repeat in range(repeats):
            repeat_values = {key: [] for key in samples}
            for frame in frames:
                frame = Frame(frame.image, frame.index, frame.timestamp + repeat * len(frames) / 30)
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
                detected.append(snapshot.detected)
            for key, values in repeat_values.items():
                run_medians[key].append(statistics.median(values))

    result = asdict(config)
    result.update({
        key: {
            "median": statistics.median(run_medians[key]),
            "mad": statistics.median(abs(v - statistics.median(run_medians[key])) for v in run_medians[key]),
            "p95": _percentile(values, 95),
        }
        for key, values in samples.items()
    })
    result["jpeg_bytes_median"] = int(statistics.median(encoded_bytes))
    result["capture_ms"] = None  # No camera is opened by this benchmark.
    result["detected_frames"] = sum(detected)
    result["frame_count"] = len(detected)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("bench_pipeline.json"))
    parser.add_argument("--fixture", type=Path, help="Optional image path, benchmarked separately")
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--model", type=Path, default=Path("models/pose_landmarker_lite.task"))
    args = parser.parse_args()
    if args.frames < 1 or args.repeats < 1:
        parser.error("--frames and --repeats must be positive")
    model = ensure_model(args.model)
    sequences = {"synthetic": synthetic_frames(args.frames)}
    if args.fixture:
        image = cv2.imread(str(args.fixture), cv2.IMREAD_COLOR)
        if image is None:
            parser.error(f"could not read fixture image: {args.fixture}")
        sequences[f"fixture:{args.fixture}"] = [
            Frame(image=image, index=i, timestamp=2000.0 + i / 30) for i in range(args.frames)
        ]

    configs = [
        Config(pose_width, preview_width, quality, optimize)
        for pose_width in (1280, 960, 640)
        for preview_width in (640, 480)
        for quality in (70, 60)
        for optimize in (None, False, True)
    ]
    results = []
    for sequence_name, frames in sequences.items():
        for config in configs:
            result = run_config(config, frames, args.repeats, model)
            result["sequence"] = sequence_name
            results.append(result)
            print(
                f"{sequence_name:24} pose={config.pose_width:4} preview={config.preview_width:3} "
                f"q={config.jpeg_quality:2} opt={config.jpeg_optimize if config.jpeg_optimize is not None else 'default'} "
                f"pose {result['pose_ms']['median']:.2f}±{result['pose_ms']['mad']:.2f} ms "
                f"jpeg {result['preview_ms']['median']:.2f}±{result['preview_ms']['mad']:.2f} ms "
                f"total {result['total_ms']['median']:.2f}±{result['total_ms']['mad']:.2f} ms "
                f"bytes {result['jpeg_bytes_median']}"
            )
    payload = {"model": str(model), "frames_per_repeat": args.frames, "repeats": args.repeats, "results": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"JSON: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
