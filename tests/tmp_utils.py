"""Temporary directories that also work in restricted Windows sandboxes."""

from __future__ import annotations

import shutil
import uuid
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def workspace_tmp(prefix: str = "test_"):
    base = ROOT / ".test-tmp"
    base.mkdir(exist_ok=True)
    directory = base / f"{prefix}{uuid.uuid4().hex[:10]}"
    directory.mkdir()
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)
