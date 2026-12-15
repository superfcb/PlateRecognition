"""Filesystem locations used by both the GUI and the command line entry point.

The application is shipped in two layouts:

* source checkout: ``app/`` contains code and resources, results go to
  ``<repo>/results``;
* PyInstaller bundle: code and resources live inside ``_internal`` (or
  ``sys._MEIPASS`` for a one-file build), while results stay next to the
  executable so that users can find them.
"""

from __future__ import annotations

import sys
from pathlib import Path


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def resource_root() -> Path:
    """Directory that contains ``assets``, ``fonts`` and ``weights``."""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent / "_internal"
    return Path(__file__).resolve().parent


def app_root() -> Path:
    """Directory shown to the user that owns the ``results`` folder."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def default_output_dir() -> Path:
    return app_root() / "results"


def resource_path(*parts: str) -> Path:
    return resource_root().joinpath(*parts)


def unique_output_path(output_dir: Path, source: Path, *, video: bool = False) -> Path:
    """Return a non-existing output path so previous results are never overwritten."""
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = ".mp4" if video else source.suffix
    stem = f"{source.stem}_recognized"
    candidate = output_dir / f"{stem}{suffix}"
    index = 2
    while candidate.exists():
        candidate = output_dir / f"{stem}_{index}{suffix}"
        index += 1
    return candidate
