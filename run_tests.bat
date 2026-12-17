@echo off
REM Runs the automated test suite (about 1-3 minutes on a laptop).
cd /d %~dp0
.venv\Scripts\python -m pytest tests -v
pause
