# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller build definition.

Default: full one-folder build under ``dist/PlateRecognition``.
Set ``PLATE_BUILD_EXE_ONLY=1`` to refresh just the executable and reuse an
existing ``_internal`` runtime directory (useful when only application Python
code changed).
"""

import os
from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent
APP = ROOT / "app"
EXE_ONLY = os.environ.get("PLATE_BUILD_EXE_ONLY") == "1"
CONSOLE = os.environ.get("PLATE_BUILD_CONSOLE") == "1"
DEBUG = os.environ.get("PLATE_BUILD_DEBUG", "") or False

datas = [
    (str(APP / "assets"), "assets"),
    (str(APP / "fonts"), "fonts"),
    (str(APP / "weights"), "weights"),
]
models_dir = APP / "models"
if models_dir.is_dir():
    datas.append((str(models_dir / "*.yaml"), "models"))

hiddenimports = [
    "app_paths",
    "detect_plate",
    "media",
    "pipeline",
    "tracking",
    "plate_recognition.plateNet",
    "plate_recognition.plate_rec",
    "plate_recognition.double_plate_split_merge",
    "models.common",
    "models.experimental",
    "models.yolo",
    "utils.cv_puttext",
    "utils.datasets",
    "utils.general",
    "utils.google_utils",
    "utils.metrics",
    "utils.plots",
    "utils.torch_utils",
    "PIL.ImageTk",
]

a = Analysis(
    [str(APP / "plate_ui.py")],
    pathex=[str(APP)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="PlateRecognition",
    debug=DEBUG,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=CONSOLE,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(APP / "assets" / "plate_icon.ico"),
)

if not EXE_ONLY:
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name="PlateRecognition",
    )
