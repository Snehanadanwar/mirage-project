@echo off
REM Starts the MIRAGE web UI in lite mode (CPU, small models) and opens the browser.
cd /d %~dp0
set MIRAGE_LITE=1
set MIRAGE_OPEN_BROWSER=1
.venv\Scripts\python app.py
pause
