@echo off
REM The previous MIRAGE interface (Gradio), kept as a fallback. Opens http://127.0.0.1:7860
cd /d %~dp0
set MIRAGE_LITE=1
set MIRAGE_OPEN_BROWSER=1
.venv\Scripts\python app.py
pause
