@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" motion_track_app.py %*
) else (
    python motion_track_app.py %*
)
if errorlevel 1 pause
