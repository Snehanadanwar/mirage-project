@echo off
REM One-time setup for Windows (CPU only, lightweight). Needs Python 3.10 or 3.11 from python.org
REM (tick "Add python.exe to PATH" during installation). Needs internet once; afterwards MIRAGE runs offline.
cd /d %~dp0
echo [1/5] Creating virtual environment...
py -3.11 -m venv .venv 2>nul || py -3.10 -m venv .venv 2>nul || python -m venv .venv
echo [2/5] Installing PyTorch (CPU build, ~200 MB)...
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
echo [3/5] Installing the rest...
.venv\Scripts\python -m pip install -r requirements-lite.txt
echo [4/5] Downloading the speech model (wav2vec 2.0, ~360 MB, one time only)...
.venv\Scripts\python -c "from transformers import Wav2Vec2Model; Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base'); print('speech model ready')" || echo Speech model download failed: the app will use the small Mel-CNN instead. Run setup again later to retry.
echo [5/5] Downloading the speech-to-text model for the video transcript check (Whisper-tiny, ~150 MB)...
.venv\Scripts\python -c "from huggingface_hub import snapshot_download; snapshot_download('openai/whisper-tiny'); print('speech-to-text model ready')" || echo Download failed: the transcript check will be skipped. Run setup again later to retry.
echo.
echo Setup finished. Double-click start_app.bat to open MIRAGE.
echo (Laptop with 4 GB RAM or less? Use start_app_low_ram.bat instead.)
pause
