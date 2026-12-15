"""Lightweight media helpers (no torch imports).

Keeping these helpers free of heavy imports lets the Tk window appear quickly;
PyTorch is imported only when a recognition task starts.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".wmv",
    ".m4v",
    ".webm",
    ".mpg",
    ".mpeg",
    ".flv",
}


def cv_imread(path):
    """Read an image from a path, including paths containing Chinese characters."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except (OSError, ValueError):
        return None
    if data.size == 0:
        return None
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    return ensure_bgr(image)


def ensure_bgr(image):
    """Return a 3-channel BGR image (or ``None``)."""
    if image is None:
        return None
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    return None


def is_image_path(path) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTENSIONS


def is_video_path(path) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


def media_kind(path) -> str | None:
    """Return ``"image"``, ``"video"`` or ``None``."""
    path = Path(path)
    if is_image_path(path):
        return "image"
    if is_video_path(path):
        return "video"
    if cv_imread(path) is not None:
        return "image"
    capture = cv2.VideoCapture(str(path))
    try:
        if capture.isOpened() and capture.read()[0]:
            return "video"
    finally:
        capture.release()
    return None


def probe_video(path) -> dict | None:
    """Return metadata plus the first frame of a video, or ``None``."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        return None
    try:
        ok, frame = capture.read()
        if not ok or frame is None:
            return None
        height, width = frame.shape[:2]
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = frame_count / fps if fps > 0 and frame_count > 0 else 0.0
        return {
            "frame": frame,
            "width": width,
            "height": height,
            "fps": fps,
            "frames": frame_count,
            "duration": duration,
        }
    finally:
        capture.release()
