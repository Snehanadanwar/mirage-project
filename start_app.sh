#!/usr/bin/env bash
# macOS/Linux: start the UI. Add MIRAGE_LITE=1 for the light models (CPU only).
cd "$(dirname "$0")" && MIRAGE_OPEN_BROWSER=1 .venv/bin/python app.py
