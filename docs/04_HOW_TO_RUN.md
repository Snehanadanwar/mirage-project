# 4. How to Run Everything

Project folder: the `mirage-project` folder (wherever you unzipped or cloned it)

## 4.1 One-time setup (already done on this Mac)
```bash
cd mirage-project
python3.11 -m venv .venv                 # Python 3.10+ recommended
.venv/bin/pip install -r requirements.txt
```
On another computer or Kaggle, just `pip install -r requirements.txt`.

## 4.2 Get the data
```bash
.venv/bin/python scripts/download_data.py cifake       # images, ~50 MB download
.venv/bin/python scripts/download_data.py asvspoof     # speech, ~7.5 GB download
# text (HC3) downloads itself automatically
# video: request FaceForensics++, then place it as data/video/real/ and data/video/fake/<Method>/
```

## 4.3 Run all experiments
```bash
bash scripts/run_all_experiments.sh          # ~3-4 h on an M3 Pro; logs in results/logs/
SKIP_TEXT=1 SKIP_IMAGE=1 bash scripts/run_all_experiments.sh   # e.g. only audio (+video)
```
Each run writes:
- `results/<modality>/<run>.json`: all metrics (test, robustness, OOD splits, conformal);
- `results/<modality>/preds/<run>.json`: per-sample predictions (for ROC curves);
- `checkpoints/`: trained model weights used by the UI.

Run a single experiment, e.g.:
```bash
.venv/bin/python -m mirage.text_detector --model roberta --max-per-class 5000
.venv/bin/python -m mirage.image_detector --data data/cifake --model resnet18 --epochs 3
.venv/bin/python -m mirage.audio_detector --data data/LA --model melcnn --epochs 8
.venv/bin/python -m mirage.video_detector --data data/video --model temporal
```
Add `--help` to any command to see all options.

## 4.4 Start the web UI
```bash
cd mirage-project
.venv/bin/python app.py
```
Open **http://127.0.0.1:7860** in your browser.
- **Detect tab:** paste text, upload an image, a `.wav/.flac` or an `.mp4`, then click *Analyze*.
- **Results dashboard:** pick a modality to see the metrics table, ROC curves, the calibration
  diagram, robustness bars, generalisation plots and the conformal-guarantee plot.
- **About tab:** project summary (useful as your first demo slide).

For the viva: start the UI *before* the examiners arrive (models take ~20 s to load). Keep a few
sample files ready: one CIFAKE real and fake image from `data/cifake/test/`, a bona fide and a spoof
`.flac` from `data/LA/ASVspoof2019_LA_eval/flac/` (see the protocol file for labels), and a
ChatGPT paragraph and a paragraph you wrote yourself.

**Lite mode (weak laptops):** `MIRAGE_LITE=1 .venv/bin/python app.py` (Windows: `start_app.bat`).
It uses CPU only and the light models: TF-IDF text, ResNet-18 image (trained on 7 GenImage generators),
wav2vec 2.0 speech (or Mel-CNN with `MIRAGE_AUDIO_LIGHT=1` / `start_app_low_ram.bat`), frame-average video.
See `09_WINDOWS_LAPTOP.md`.

**Backup if the app will not start:** double-click `report.html` in the project folder. It is a single web page
with every results table and chart, and it needs no Python or internet. Rebuild it after new experiments:
`.venv/bin/python scripts/make_report.py`.

## 4.4b Run the automated tests
```bash
.venv/bin/python -m pytest tests -v          # 38 tests, ~1 min, offline, CPU only
```
Windows: double-click `run_tests.bat`. CPU benchmark (size/latency table for the paper):
`.venv/bin/python scripts/benchmark_cpu.py`.

## 4.5 Rebuild the paper
```bash
.venv/bin/python scripts/make_tables.py      # results → paper/tables/*.tex
cd paper && tectonic mirage.tex              # → paper/mirage.pdf
```
Or upload the `paper/` folder to overleaf.com.

## 4.6 Running on Kaggle (free GPU, for full-size runs or video)
1. Create a notebook, enable GPU (T4) and Internet.
2. Upload the project as a dataset or `git clone` it from your GitHub.
3. `!pip install -r requirements.txt`
4. Add datasets in the "Add data" panel, or run `scripts/download_data.py`.
5. `!bash scripts/run_all_experiments.sh` with `PY=python`.
6. Download `results/` and `checkpoints/` when done (sessions stop after 12 h).

## 4.7 Troubleshooting
| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | you are not using the venv: run with `.venv/bin/python` |
| UI says "Trained detectors loaded: none" | train the main models first (roberta, resnet18, melcnn, temporal) |
| Video face detection warning | install `opencv-python-headless<5` (OpenCV 5 removed the face cascade) |
| Out of memory | lower `--batch-size`, or use `--max-per-class` / `--max-train-per-system` |
| Hugging Face rate-limit warning | harmless; optionally set `HF_TOKEN` |
