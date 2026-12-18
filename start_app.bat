@echo off
REM Starts MIRAGE (new web app) in lite mode (CPU, light models) and opens the browser at http://127.0.0.1:7860
REM Keep this window open while you use the app. Close it (or press Ctrl+C) to stop MIRAGE.
cd /d %~dp0
set MIRAGE_LITE=1
set MIRAGE_OPEN_BROWSER=1
.venv\Scripts\python server.py
pause
