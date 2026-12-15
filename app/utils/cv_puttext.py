"""Draw Chinese text on OpenCV images with the bundled plate font.

The original helper used the relative path ``fonts/platech.ttf``.  That only
worked when the process happened to start in the project directory, so the
shipped GUI silently fell back to an ASCII-only OpenCV font and dropped every
Chinese province / 警 character.  This version resolves the font from the
source tree or the PyInstaller bundle and caches loaded fonts.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def find_font_path() -> Path:
    """Locate ``platech.ttf`` independent of the current working directory."""
    env_path = os.environ.get("PLATE_FONT_PATH")
    candidates: list[Path] = []
    if env_path:
        candidates.append(Path(env_path))
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "fonts" / "platech.ttf")
    module_dir = Path(__file__).resolve().parent
    candidates.extend(
        [
            module_dir.parent / "fonts" / "platech.ttf",
            module_dir.parent.parent / "fonts" / "platech.ttf",
            module_dir.parent / "resources" / "fonts" / "platech.ttf",
            Path.cwd() / "fonts" / "platech.ttf",
            Path(sys.executable).resolve().parent / "fonts" / "platech.ttf",
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    # Return the most useful path for the resulting error message.
    return candidates[0] if candidates else module_dir.parent / "fonts" / "platech.ttf"


@lru_cache(maxsize=32)
def _load_font(font_path: str, size: int):
    return ImageFont.truetype(font_path, size, encoding="utf-8")


def _get_font(text_size: int, font_path: str | None = None):
    path = str(Path(font_path)) if font_path else str(find_font_path())
    return _load_font(path, int(text_size))


def text_size(text: str, text_size: int = 21, font_path: str | None = None) -> tuple[int, int]:
    """Return the rendered pixel size of *text* (falls back to an estimate)."""
    try:
        font = _get_font(text_size, font_path)
        image = Image.new("L", (1, 1))
        draw = ImageDraw.Draw(image)
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        return max(1, right - left), max(1, bottom - top)
    except (OSError, IOError):
        # A missing font must not abort recognition; callers can still draw the
        # ASCII fallback.
        return max(1, int(len(text) * text_size * 0.75)), text_size + 4


def cv2ImgAddText(
    img,
    text,
    left,
    top,
    textColor=(0, 255, 0),
    textSize=20,
    font_path: str | None = None,
):
    """Draw *text* on an OpenCV BGR image and return the new BGR image."""
    if isinstance(img, np.ndarray):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        rgb = img
    pil_image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_image)
    font = _get_font(textSize, font_path)
    draw.text((left, top), text, textColor, font=font)
    return cv2.cvtColor(np.asarray(pil_image), cv2.COLOR_RGB2BGR)


def cv2ImgAddTexts(
    img,
    items,
    textSize: int = 21,
    font_path: str | None = None,
):
    """Draw several labels with a single BGR <-> PIL conversion.

    ``items`` is an iterable of ``(text, left, top, rgb_colour)`` tuples.
    Video frames often contain several plates; converting the whole frame once
    instead of once per label is noticeably faster.
    """
    items = list(items)
    if not items:
        return img
    if isinstance(img, np.ndarray):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        rgb = img
    pil_image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_image)
    font = _get_font(textSize, font_path)
    for text, left, top, color in items:
        draw.text((int(left), int(top)), text, color, font=font)
    return cv2.cvtColor(np.asarray(pil_image), cv2.COLOR_RGB2BGR)


if __name__ == "__main__":
    demo = np.zeros((120, 500, 3), dtype=np.uint8)
    demo = cv2ImgAddText(demo, "鄂F·8888警 蓝色", 20, 30, (255, 255, 255), 36)
    cv2.imwrite("text_demo.png", demo)
