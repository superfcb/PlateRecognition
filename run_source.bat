@echo off
setlocal
cd /d "%~dp0"
where pythonw >nul 2>nul
if errorlevel 1 (
    python app\plate_ui.py
) else (
    start "" pythonw app\plate_ui.py
)
