"""Pure scale-normalized features for MediaPipe's 21 hand landmarks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Optional

from backend.vision.hand_detector import HandLandmark, HandsSnapshot

# MediaPipe Hands landmark indices.
WRIST = 0
THUMB_MCP, THUMB_IP, THUMB_TIP = 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

FINGER_JOINTS: Mapping[str, tuple[int, int, int]] = {
    "thumb": (THUMB_MCP, THUMB_IP, THUMB_TIP),
    "index": (INDEX_MCP, INDEX_PIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_TIP),
}
FINGER_ORDER = ("thumb", "index", "middle", "ring", "pinky")


@dataclass(frozen=True)
class HandFeatures:
    side: Optional[str]
    score: float
    frame_index: int
    timestamp: float
    palm_size: Optional[float]
    extensions: Mapping[str, Optional[bool]]
    pinch_distance: Optional[float]
    openness: Optional[float]
    points: Mapping[int, HandLandmark]


@dataclass(frozen=True)
class HandFrameFeatures:
    frame_index: int
    timestamp: float
    hands: tuple[HandFeatures, ...] = ()


def _distance(a: HandLandmark, b: HandLandmark) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _extension(points: Mapping[int, HandLandmark], mcp: int, pip: int, tip: int):
    """2D joint-distance proxy: a straight finger extends beyond its PIP.

    This is an image-plane gesture feature, not a 3D anatomical claim. Missing
    any required point stays unknown (None), never a fabricated zero/false.
    """
    mcp_point, pip_point, tip_point = points.get(mcp), points.get(pip), points.get(tip)
    if mcp_point is None or pip_point is None or tip_point is None:
        return None
    return _distance(mcp_point, tip_point) > _distance(mcp_point, pip_point) * 1.5


def extract_hand(hand, frame_index: int = 0, timestamp: float = 0.0) -> HandFeatures:
    """Extract one hand from a detector hand or compatible object."""
    points = hand.points
    wrist = points.get(WRIST)
    middle_mcp = points.get(MIDDLE_MCP)
    palm_size = _distance(wrist, middle_mcp) if wrist is not None and middle_mcp else None
    extensions = {
        name: _extension(points, *indices) for name, indices in FINGER_JOINTS.items()
    }
    pinch_distance = None
    if palm_size is not None and palm_size > 1e-9:
        thumb_tip, index_tip = points.get(THUMB_TIP), points.get(INDEX_TIP)
        if thumb_tip is not None and index_tip is not None:
            pinch_distance = _distance(thumb_tip, index_tip) / palm_size
    known_extensions = [extensions[name] for name in FINGER_ORDER]
    openness = (
        sum(value is True for value in known_extensions) / len(FINGER_ORDER)
        if all(value is not None for value in known_extensions)
        else None
    )
    return HandFeatures(
        side=hand.side,
        score=float(hand.score),
        frame_index=frame_index,
        timestamp=timestamp,
        palm_size=palm_size,
        extensions=extensions,
        pinch_distance=pinch_distance,
        openness=openness,
        points=points,
    )


def extract(snapshot: HandsSnapshot) -> HandFrameFeatures:
    """Convert a detector snapshot to features without side effects."""
    return HandFrameFeatures(
        frame_index=snapshot.frame_index,
        timestamp=snapshot.timestamp,
        hands=tuple(
            extract_hand(hand, snapshot.frame_index, snapshot.timestamp)
            for hand in snapshot.hands
        ),
    )
