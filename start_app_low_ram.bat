@echo off
REM Same as start_app.bat, for laptops with 4 GB RAM or less:
REM skips the ~400 MB wav2vec speech model (small Mel-CNN instead) and the ~330 MB DistilRoBERTa text model (TF-IDF instead).
cd /d %~dp0
set MIRAGE_LITE=1
set MIRAGE_AUDIO_LIGHT=1
set MIRAGE_TEXT_LIGHT=1
set MIRAGE_OPEN_BROWSER=1
.venv\Scripts\python server.py
pause
