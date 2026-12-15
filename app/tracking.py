"""Small, dependency-free helper for keeping video plate results stable.

The detector runs every frame (or every N frames in fast mode) independently.
Single frames occasionally produce a wrong character or colour.  A tiny IoU
tracker with a short voting window removes most of that flicker without
delaying a genuinely new plate for long.
"""

from __future__ import annotations

from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Deque, Iterable


Detection = dict[str, Any]


def box_iou(a: Iterable[float], b: Iterable[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def mean_confidence(result: Detection) -> float:
    """Average character confidence, with a sane value for empty arrays."""
    values = result.get("rec_conf")
    if values is None:
        return 0.0
    try:
        values = list(values)
    except TypeError:
        return float(values)
    if not values:
        return 0.0
    return float(sum(float(v) for v in values) / len(values))


@dataclass
class _Track:
    rect: list[float]
    plate_type: int
    last_seen: int
    observations: Deque[Detection] = field(default_factory=lambda: deque(maxlen=8))

    def add(self, detection: Detection, frame_index: int) -> None:
        self.rect = list(detection["rect"])
        self.plate_type = int(detection.get("plate_type", 0))
        self.last_seen = frame_index
        self.observations.append(
            {
                "plate_no": detection.get("plate_no", ""),
                "rec_conf": mean_confidence(detection),
                "plate_color": detection.get("plate_color", ""),
                "color_conf": float(detection.get("color_conf", 0.0) or 0.0),
            }
        )

    def _weighted_choice(self, key: str, weight_key: str, default: str = "") -> str:
        scores: dict[str, float] = defaultdict(float)
        for obs in self.observations:
            value = obs.get(key, default)
            if value:
                # A small floor keeps a low-confidence reading from being ignored
                # completely while still letting confident readings dominate.
                scores[value] += max(float(obs.get(weight_key, 0.0) or 0.0), 0.05)
        if not scores:
            return default
        return max(scores, key=scores.__getitem__)

    def best_text(self) -> str:
        return self._weighted_choice("plate_no", "rec_conf")

    def best_color(self) -> str:
        return self._weighted_choice("plate_color", "color_conf")

    def best_observation(self) -> Detection | None:
        text = self.best_text()
        matching = [obs for obs in self.observations if obs.get("plate_no") == text]
        if not matching:
            return None
        return max(matching, key=lambda obs: float(obs.get("rec_conf", 0.0)))


class PlateStabilizer:
    """Smooth plate text/colour for video frames.

    Detection boxes and landmarks always come from the current frame (so the
    overlay follows a moving car), while the text and colour come from a short
    vote over recent observations of the same physical plate.
    """

    def __init__(self, *, history: int = 8, iou_threshold: float = 0.3, max_age: int = 12):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.history = history
        self._tracks: list[_Track] = []

    def reset(self) -> None:
        self._tracks.clear()

    def update(self, detections: list[Detection], frame_index: int) -> list[Detection]:
        current = [deepcopy(det) for det in detections]
        candidates: list[tuple[float, int, int]] = []
        for di, det in enumerate(current):
            for ti, track in enumerate(self._tracks):
                if int(det.get("plate_type", 0)) != track.plate_type:
                    continue
                score = box_iou(det["rect"], track.rect)
                if score >= self.iou_threshold:
                    candidates.append((score, di, ti))
        candidates.sort(reverse=True)
        matched_det: set[int] = set()
        matched_track: set[int] = set()
        for _score, di, ti in candidates:
            if di in matched_det or ti in matched_track:
                continue
            matched_det.add(di)
            matched_track.add(ti)
            track = self._tracks[ti]
            track.add(current[di], frame_index)
            stable = track.best_observation()
            if stable is not None:
                text = stable["plate_no"]
                current[di]["plate_no"] = text
                current[di]["plate_color"] = stable.get(
                    "plate_color", current[di].get("plate_color", "")
                )
                # Report the confidence of the text we actually display, not
                # the confidence of a possibly-different current-frame guess.
                current[di]["rec_conf"] = [stable["rec_conf"]] * max(1, len(text))
                current[di]["color_conf"] = stable.get(
                    "color_conf", current[di].get("color_conf", 0.0)
                )
            current[di]["track_id"] = ti

        for di, det in enumerate(current):
            if di in matched_det:
                continue
            track = _Track(
                rect=list(det["rect"]),
                plate_type=int(det.get("plate_type", 0)),
                last_seen=frame_index,
                observations=deque(maxlen=self.history),
            )
            track.add(det, frame_index)
            self._tracks.append(track)
            current[di]["track_id"] = len(self._tracks) - 1

        self._tracks = [
            track
            for track in self._tracks
            if frame_index - track.last_seen <= self.max_age
        ]
        # Track indices changed after pruning; ids are informational only and
        # are not required by the renderer, so drop them to avoid confusion.
        for det in current:
            det.pop("track_id", None)
        return current


def aggregate_results(detections: Iterable[Detection]) -> list[dict[str, Any]]:
    """Aggregate per-frame detections into unique plate rows for display/export."""
    grouped: dict[str, dict[str, Any]] = {}
    for det in detections:
        text = (det.get("plate_no") or "").strip()
        if not text:
            continue
        conf = mean_confidence(det)
        item = grouped.get(text)
        if item is None:
            grouped[text] = {
                "plate_no": text,
                "plate_color": det.get("plate_color", ""),
                "color_conf": float(det.get("color_conf", 0.0) or 0.0),
                "rec_conf": conf,
                "detect_conf": float(det.get("detect_conf", 0.0) or 0.0),
                "plate_type": int(det.get("plate_type", 0)),
                "count": 1,
            }
        else:
            item["count"] += 1
            if conf > item["rec_conf"]:
                item["rec_conf"] = conf
                item["plate_color"] = det.get("plate_color", item["plate_color"])
                item["color_conf"] = float(det.get("color_conf", 0.0) or 0.0)
                item["detect_conf"] = float(det.get("detect_conf", 0.0) or 0.0)
                item["plate_type"] = int(det.get("plate_type", 0))
    return sorted(grouped.values(), key=lambda item: (item["plate_no"], -item["rec_conf"]))


def color_label(result: Detection) -> str:
    color = result.get("plate_color") or ""
    if result.get("plate_type"):
        return f"{color}·双层" if color else "双层"
    return color
