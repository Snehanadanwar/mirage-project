# 9. Running MIRAGE on a Low-End Windows Laptop

The heavy work (training) was done once on a stronger machine. Your laptop only needs to **run the
UI and the light models**, which works on 4 GB RAM, any CPU, and no GPU.

## What you need
- Windows 10/11, about **2 GB free disk** (Python + libraries ≈ 1.2 GB, project ≈ 100–200 MB).
- **Python 3.11** from https://www.python.org/downloads/. During installation tick
  **"Add python.exe to PATH"**.
- An internet connection for the one-time setup only.

## Steps (one time)
1. Copy `mirage-lite.zip` to the laptop (made with `python scripts/export_lite.py` on the
   training machine) and **unzip** it, e.g. to `C:\mirage-project`.
2. Double-click **`setup_windows.bat`**. It creates a private Python environment and installs the
   **CPU-only** PyTorch (~200 MB instead of 2.5 GB for the GPU build) plus the small libraries in
   `requirements-lite.txt`. The heavy *Transformers* library is not installed. It takes 5–15 minutes.

## Every time
- Double-click **`start_app.bat`**. The browser opens at http://127.0.0.1:7860 after about 10–20 s.
  It runs in **lite mode**: CPU only, at most 4 threads, light models:

| Modality | Lite model | Size | Speed on 2 CPU threads |
|---|---|---|---|
| Text | TF-IDF + logistic regression | ~5 MB | < 1 ms |
| Image | ResNet-18 (or small CNN) | ~45 MB (~1 MB) | see `docs/06_RESULTS.md` |
| Speech | Mel-CNN | ~1 MB | see `docs/06_RESULTS.md` |
| Video | ResNet-18 frame average | ~45 MB | see `docs/06_RESULTS.md` |

- To close: close the black window (or press Ctrl+C in it).
- **Tests:** double-click **`run_tests.bat`** (about 1–3 minutes). All tests should say PASSED.
  This is a nice live demo in the viva ("we have automated tests").

## If something goes wrong
| Problem | Fix |
|---|---|
| `'py' is not recognized` | reinstall Python and tick "Add python.exe to PATH" |
| Setup fails on `torch` | make sure it is 64-bit Python 3.10 or 3.11 (not 3.13) |
| Browser shows "can't connect" | wait 20 s and refresh; models are still loading |
| Very slow | close other apps; the first analysis is slow (warm-up), later ones are fast |
| Text model missing | make sure `checkpoints/text_tfidf.joblib` was in the zip |

## Training on the laptop?
Not recommended (it would take days without a GPU). If you must show training live, run a tiny
version, for example:
```
.venv\Scripts\python -m mirage.text_detector --model tfidf --max-per-class 2000
```
TF-IDF trains in under a minute on CPU (it downloads HC3, ~70 MB, the first time).
