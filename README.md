# MIRAGE: Multi-modal Identification of Realistic AI-Generated Evidence

B.Tech major project: one extensible system that detects **AI-generated text, images, speech and
video**. It gives a **calibrated probability** and says **"uncertain"** when unsure. It is tested on
**unseen generators, compression/noise, and dataset shortcuts**.

```
mirage/
  common.py          metrics (Acc, F1, AUC, EER, ECE), temperature calibration, result saving
  text_detector.py   HC3:             TF-IDF+LR | GPT-2 stats+LR | RoBERTa
  image_detector.py  CIFAKE:          FFT+LR | CNN | ResNet-18 | EfficientNet-B0
  audio_detector.py  ASVspoof 2019:   LFCC+LR | wav2vec2+LR | Mel-CNN
  video_detector.py  FaceForensics++: FFT+LR | ResNet-18 frame-avg | ResNet-18 + BiGRU
  system.py          unified Mirage class (plug-in branches + calibration + noisy-OR)
app.py                       Gradio demo for the viva (text / image / audio / video)
scripts/make_tables.py       results/*.json  ->  paper/tables/*.tex
scripts/prepare_dfdc_sample.py  arranges the Kaggle DFDC sample for the video branch
paper/mirage.tex, paper/mirage.pdf, paper/references.bib   IEEE paper
```

## 1. Where to run (free GPU)
Use **Kaggle Notebooks** (free 30 GPU-hours/week, T4) or Google Colab. Upload this folder (or push it
to a GitHub repo and `git clone` it), then:
```bash
pip install -r requirements.txt
```

## 2. Datasets (all free for research)
| Modality | Dataset | Where |
|---|---|---|
| Text  | HC3 (human vs ChatGPT, 5 domains) | automatic download from HuggingFace (`Hello-SimpleAI/HC3`) |
| Image | CIFAKE (60k real + 60k Stable Diffusion) | Kaggle: search “CIFAKE Real and AI-Generated Synthetic Images” |
| Audio | ASVspoof 2019 LA | https://datashare.ed.ac.uk/handle/10283/3336 (`LA.zip`), or search Kaggle “ASVspoof 2019” |
| Video | FaceForensics++ (c23) | request form at https://github.com/ondyari/FaceForensics (takes a few days, **apply in week 1**), or a Kaggle mirror |
| Video (quick start) | DFDC sample (400 videos) | Kaggle competition “Deepfake Detection Challenge” → `train_sample_videos`, then `python scripts/prepare_dfdc_sample.py <that folder> data/dfdc` |

Video layout expected: `DATA/real/*.mp4` and `DATA/fake/<Method>/*.mp4` (FaceForensics++ style,
e.g. `fake/Deepfakes/000_003.mp4`), or pre-split `DATA/{train,val,test}/{real,fake}/`.

## 3. Experiments (each writes `results/<modality>/<model>.json`)
```bash
# --- TEXT ---
python -m mirage.text_detector --model tfidf
python -m mirage.text_detector --model gltr --max-per-class 8000
python -m mirage.text_detector --model roberta                        # main text model
for d in reddit_eli5 open_qa wiki_csai finance medicine; do             # cross-domain table
  python -m mirage.text_detector --model roberta --train-domain $d
done

# --- IMAGE ---  (DATA = folder with train/ and test/)
python -m mirage.image_detector --data DATA --model fft
python -m mirage.image_detector --data DATA --model cnn --epochs 10
python -m mirage.image_detector --data DATA --model resnet18           # main image model
python -m mirage.image_detector --data DATA --model efficientnet_b0
python -m mirage.image_detector --data DATA --model resnet18 --robust-aug   # robustness ablation

# --- AUDIO ---  (DATA = the extracted 'LA' folder)
python -m mirage.audio_detector --data DATA --model lfcc
python -m mirage.audio_detector --data DATA --model w2v
python -m mirage.audio_detector --data DATA --model melcnn             # main audio model
python -m mirage.audio_detector --data DATA --model melcnn --trim-silence   # shortcut ablation

# --- VIDEO ---  (DATA = folder with real/ and fake/<Method>/)
python -m mirage.video_detector --data DATA --model fft
python -m mirage.video_detector --data DATA --model frame
python -m mirage.video_detector --data DATA --model temporal           # main video model
for m in Deepfakes Face2Face FaceSwap NeuralTextures; do                # unseen-manipulation table
  python -m mirage.video_detector --data DATA --model temporal --holdout-method $m
done

# --- PAPER TABLES + PDF ---
python scripts/make_tables.py
cd paper && tectonic mirage.tex       # or upload paper/ to overleaf.com
```
Short on time or GPU? Add `--max-per-class 5000` (text/image/video) or `--max-train-per-system 1000`
(audio), and say so in the paper. Kaggle sessions stop after 12 h, so download `results/`,
`checkpoints/` and `paper/` after each run. The first video run extracts frames (slow); later
runs reuse the cache in `data_cache/frames/`.

## 4. Demo (for the viva)
```bash
python app.py      # opens http://127.0.0.1:7860: paste text, upload an image, .wav or .mp4
MIRAGE_LITE=1 python app.py   # weak laptop: CPU only, ~7 MB of models (Windows: start_app.bat)
python -m pytest tests        # 38 automated tests (Windows: run_tests.bat)
```
Backup with no Python needed: double-click **`report.html`** (all result tables and charts, works offline;
rebuild it with `python scripts/make_report.py`). Full results explained: `docs/06_RESULTS.md`.
Put it online for free (results website on Vercel + live app on Hugging Face Spaces): `docs/10_DEPLOY_ONLINE.md`.

## 5. Paper
- PDF: `paper/mirage.pdf`. Source: `paper/mirage.tex`.
- Red `[FILL: ...]` boxes = where **your** results/analysis go. None may remain at submission.
- Replace author names, college and guide. Verify every reference on Google Scholar.

## 6. Suggested semester plan (~16 weeks)
| Weeks | Work |
|---|---|
| 1–2  | Request FaceForensics++ access; read core papers; PyTorch basics; synopsis to guide |
| 3–4  | Kaggle setup; datasets; all baselines (tfidf, fft, lfcc, video fft) |
| 5–8  | Main models (roberta, resnet18, melcnn, video temporal); draft Method section |
| 9–10 | Generalisation (cross-domain, attacks, held-out methods), robustness, ablations; mid-term review |
| 11–12| Analyse results and failure cases; write Results & Discussion |
| 13–14| Polish paper, plagiarism check, guide feedback |
| 15–16| Submit to a conference/journal, final report, viva |

## Adding another modality
Write `mirage/<new>_detector.py` that outputs one logit per input and calls `evaluate_and_save`,
then add a loader to `BRANCHES` in `mirage/system.py`. Everything else is shared.
