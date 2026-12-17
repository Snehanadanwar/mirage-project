@echo off
REM Same as start_app.bat, but skips the ~400 MB wav2vec speech model (uses the small Mel-CNN instead).
REM Use this on laptops with 4 GB RAM or less.
cd /d %~dp0
set MIRAGE_LITE=1
set MIRAGE_AUDIO_LIGHT=1
set MIRAGE_OPEN_BROWSER=1
.venv\Scripts\python app.py
pause
