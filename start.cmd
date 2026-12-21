@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Set up Python first. See README.md.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -B scripts\player.py
pause
