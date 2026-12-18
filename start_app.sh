#!/usr/bin/env bash
# macOS/Linux: start the MIRAGE web app at http://127.0.0.1:7860. Add MIRAGE_LITE=1 for the light models (CPU only).
# The previous Gradio interface is still available:  .venv/bin/python app.py
cd "$(dirname "$0")" && MIRAGE_OPEN_BROWSER=1 .venv/bin/python server.py
