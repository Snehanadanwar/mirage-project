@echo off
REM One-time setup for Windows (CPU only, lightweight). Needs Python 3.10 or 3.11 from python.org
REM (tick "Add python.exe to PATH" during installation).
cd /d %~dp0
echo [1/3] Creating virtual environment...
py -3.11 -m venv .venv 2>nul || py -3.10 -m venv .venv 2>nul || python -m venv .venv
echo [2/3] Installing PyTorch (CPU build, ~200 MB)...
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
echo [3/3] Installing the rest...
.venv\Scripts\python -m pip install -r requirements-lite.txt
echo.
echo Setup finished. Double-click start_app.bat to open MIRAGE.
pause
