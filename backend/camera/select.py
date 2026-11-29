"""Choose a camera that delivers usable frames without saving image data."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraDiagnostic:
    index: int
    opened: bool
    usable: bool
    frames_read: int
    mean_brightness: float | None
    variance: float | None
    score: float | None
    reason: str


@dataclass(frozen=True)
class CameraSelection:
    index: int
    diagnostics: tuple[CameraDiagnostic, ...]

    @property
    def diagnostic(self) -> CameraDiagnostic:
        return next(item for item in self.diagnostics if item.index == self.index)

    @property
    def explanation(self) -> str:
        item = self.diagnostic
        return (
            f"camera {item.index}: brilho médio {item.mean_brightness:.1f}/255, "
            f"variância {item.variance:.1f}; melhor fluxo utilizável"
        )


class CameraSelectionError(RuntimeError):
    """No candidate camera produced a sufficiently live, non-black stream."""

    def __init__(self, diagnostics: tuple[CameraDiagnostic, ...]) -> None:
        self.diagnostics = diagnostics
        details = "; ".join(f"{d.index}: {d.reason}" for d in diagnostics)
        super().__init__(f"No usable camera found in indices 0..{len(diagnostics) - 1} ({details}).")


def select_camera(
    max_index: int = 4,
    *,
    opener: Callable[[int], object] = cv2.VideoCapture,
    duration: float = 1.5,
    min_brightness: float = 8.0,
    min_variance: float = 1.0,
    frozen_delta: float = 0.02,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> CameraSelection:
    """Probe indices 0 through ``max_index`` and return the best live stream.

    Pixel arrays stay local to this function and are discarded after scoring;
    no frame is written to disk or returned. ``opener``, clock, and sleep are
    injectable so tests never need a physical camera or a 1.5 second wait.
    """
    if max_index < 0:
        raise ValueError("max_index must be non-negative")
    if duration <= 0:
        raise ValueError("duration must be positive")

    diagnostics: list[CameraDiagnostic] = []
    for index in range(max_index + 1):
        capture = None
        frames_read = 0
        brightnesses: list[float] = []
        variances: list[float] = []
        changes: list[float] = []
        previous: np.ndarray | None = None
        opened = False
        reason = ""
        try:
            capture = opener(index)
            opened = bool(capture.isOpened())
            if not opened:
                reason = "could not open"
            else:
                deadline = clock() + duration
                while clock() < deadline:
                    ok, frame = capture.read()
                    if ok and frame is not None:
                        pixels = np.asarray(frame)
                        if pixels.size == 0:
                            sleep(min(0.01, max(0.0, deadline - clock())))
                            continue
                        if pixels.ndim == 3 and pixels.shape[-1] >= 3:
                            gray = (
                                pixels[..., 0].astype(np.float32) * 0.114
                                + pixels[..., 1].astype(np.float32) * 0.587
                                + pixels[..., 2].astype(np.float32) * 0.299
                            )
                        else:
                            gray = pixels.astype(np.float32)
                        brightnesses.append(float(gray.mean()))
                        variances.append(float(gray.var()))
                        if previous is not None and previous.shape == gray.shape:
                            changes.append(float(np.abs(gray - previous).mean()))
                        previous = gray
                        frames_read += 1
                    else:
                        sleep(min(0.01, max(0.0, deadline - clock())))

                if frames_read < 2:
                    reason = "fewer than two frames delivered"
                else:
                    mean_brightness = float(np.mean(brightnesses))
                    variance = float(np.mean(variances))
                    if mean_brightness < min_brightness:
                        reason = "black or nearly black frames"
                    elif variance < min_variance:
                        reason = "uniform frames with insufficient image detail"
                    elif not changes or max(changes) <= frozen_delta:
                        reason = "frozen stream (frames did not change)"
                    else:
                        reason = "usable live stream"
        except Exception as exc:
            reason = f"probe failed: {exc}"
        finally:
            if capture is not None:
                try:
                    capture.release()
                except Exception:
                    pass

        mean_brightness = float(np.mean(brightnesses)) if brightnesses else None
        variance = float(np.mean(variances)) if variances else None
        usable = reason == "usable live stream"
        # Favor image signal while still using variance to distinguish a
        # bright, featureless feed from a camera with useful visual detail.
        score = (mean_brightness + min(float(np.sqrt(variance)), 80.0) * 0.5) if usable else None
        diagnostics.append(
            CameraDiagnostic(index, opened, usable, frames_read, mean_brightness, variance, score, reason)
        )

    results = tuple(diagnostics)
    candidates = [item for item in results if item.usable]
    if not candidates:
        raise CameraSelectionError(results)
    selected = max(candidates, key=lambda item: (item.score or 0.0, -item.index))
    return CameraSelection(selected.index, results)
