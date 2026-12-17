# 5. Code Walkthrough

```
mirage-project/
├── app.py                        Web UI (Gradio): Detect / Results dashboard / About
├── requirements.txt              Python libraries
├── mirage/                       the framework (a Python package)
│   ├── common.py                 shared decision layer + metrics + result saving
│   ├── text_detector.py          text branch (HC3)
│   ├── image_detector.py         image branch (CIFAKE)
│   ├── audio_detector.py         speech branch (ASVspoof 2019 LA)
│   ├── video_detector.py         video branch (FaceForensics++)
│   └── system.py                 loads trained branches; one analyze() call for all inputs
├── scripts/
│   ├── download_data.py          downloads CIFAKE / ASVspoof and arranges folders
│   ├── prepare_dfdc_sample.py    arranges the Kaggle DFDC sample for the video branch
│   ├── run_all_experiments.sh    runs every experiment in order, then builds tables
│   └── make_tables.py            results/*.json → paper/tables/*.tex
│   ├── benchmark_cpu.py          CPU size/latency/RAM benchmark + test-summary table for the paper
│   └── export_lite.py            builds mirage-lite.zip for a weak laptop
├── tests/                        38 automated tests (pytest): metrics, each branch, system, UI
├── setup_windows.bat / start_app.bat / run_tests.bat   one-click Windows scripts
├── requirements-lite.txt         CPU-only light install
├── results/                      metrics JSON per run (+ preds/ and logs/)
├── checkpoints/                  trained model weights
├── data/                         datasets (not part of the code)
├── paper/                        mirage.tex, references.bib, tables/, mirage.pdf
└── docs/                         this guide
```

## 5.1 `mirage/common.py`: the shared layer (most important file)
| Function | What it does |
|---|---|
| `equal_error_rate(y, scores)` | builds the ROC curve, finds where false-positive rate = false-negative rate |
| `expected_calibration_error(y, p)` | 15 confidence bins; weighted average of \|accuracy − confidence\| |
| `fit_temperature(y, logits)` | finds `T` minimising validation negative log-likelihood (`scipy.minimize_scalar`) |
| `fit_conformal(y, p, alpha)` | computes per-class thresholds `q_authentic`, `q_synthetic` (Mondrian split conformal) |
| `conformal_sets(p, conf)` / `conformal_verdict` | builds prediction sets, maps them to the 3-way verdict |
| `compute_metrics(y, logits, T, conf)` | acc, F1, AUC, EER, ECE + conformal coverage, false-accusation, decisive rate |
| `evaluate_and_save(...)` | **the common protocol**: calibrate on val → evaluate test → every perturbation → every OOD split → write JSON + predictions |

Every branch ends by calling `evaluate_and_save`. That is why all modalities are evaluated identically.

## 5.2 The branch files (same structure in all four)
1. **Data loading / splitting**: `load_hc3` + `group_split` (text), `index_split` (image),
   `read_asvspoof` (audio), `load_splits` with `source_id` grouping (video).
2. **Perturbations**: `perturb_text`; `PERTURBATIONS` dicts of `jpeg`, `blur`, `rescale` (image and
   video); `add_noise`, `telephone` (audio).
3. **Detectors**: one `build_*`/`run_*` function per model, each returning a `score_fn` that maps
   inputs to logits.
4. **`main()`**: parses command-line options, trains, builds the perturbed and OOD test sets, calls
   `evaluate_and_save`.

Important classes and functions to know:
- `text_detector.TransformerDetector`: wraps Hugging Face RoBERTa; `fit()` is the training loop
  (AdamW, linear warm-up and decay, gradient clipping); `logits()` does inference.
- `text_detector.GLTRFeaturizer`: runs GPT-2 and computes the 8 statistics per text.
- `image_detector.spectrum_features`: 2-D FFT → radial average per colour channel.
- `image_detector.build_model`: SmallCNN / ResNet-18 / EfficientNet-B0 with a 1-logit head.
- `image_detector.RandomDegrade`: training-time JPEG/blur/rescale augmentation.
- `audio_detector.build_melcnn`: the Mel-CNN (MelSpectrogram → dB → normalise → 4 conv blocks).
- `audio_detector.trim_silence`: energy-based silence removal (shortcut ablation).
- `audio_detector.cached`: avoids re-scoring the same utterance for every per-attack split.
- `video_detector.extract_frames`: samples 8 frames, face crop, caches to `data_cache/frames/`.
- `video_detector.build_videonet`: ResNet-18 backbone + frame average or BiGRU temporal head.

## 5.3 `mirage/system.py`: inference
- `BRANCHES` maps each modality to a *loader* and a default checkpoint. **Adding a modality = adding
  one line here** plus its detector file.
- `Mirage.__init__` loads every checkpoint that exists, with its temperature and conformal thresholds
  read from `results/<modality>/<tag>.json`.
- `Mirage.analyze(text=..., image=..., audio=..., video=...)` returns, per modality, `p_synthetic`
  and a `verdict`, plus the noisy-OR `aggregate`.

## 5.4 `app.py`: the UI
- `detect()`: Detect tab; calls `Mirage.analyze`, formats a table and probability bars.
- `metrics_table`, `roc_plot`, `reliability_plot`, `robustness_plot`, `generalisation_plot`,
  `conformal_plot`: Results dashboard; they read `results/` only, so they work without a GPU.
- Bound to `127.0.0.1` (local only) on purpose.

## 5.5 `scripts/make_tables.py`
Reads all result JSONs and writes the LaTeX tables in `paper/tables/`: `tab_main`, `tab_crossdomain`,
`tab_attacks`, `tab_video_methods`, `tab_robust`, `tab_calib`, `tab_conformal`, `tab_reportcard`.
A missing result shows as `--`, so the paper always compiles.

## 5.6 Typical "show me" viva requests
| Request | Where |
|---|---|
| "Where do you prevent data leakage?" | `text_detector.group_split`, `video_detector.load_splits` (`source_id`) |
| "Where is calibration done?" | `common.fit_temperature`, called in `evaluate_and_save` |
| "Show the conformal guarantee code" | `common.fit_conformal` and `compute_metrics` (`cp_*` keys) |
| "How is EER computed?" | `common.equal_error_rate` |
| "How does the model handle class imbalance?" | `pos_weight` in `audio_detector.run_melcnn` / `video_detector.run_cnn`; `balance()` in text |
| "Where is the GRU?" | `video_detector.build_videonet` → `nn.GRU(dim, 256, bidirectional=True)` |
| "How do you test robustness?" | `PERTURBATIONS` dicts + `perturbations=` argument of `evaluate_and_save` |

## 5.7 Tests (`tests/`)
| File | Tests |
|---|---|
| `conftest.py` | builds small synthetic datasets for all 4 modalities in a temp folder; trains one light model per modality |
| `test_metrics.py` | EER, ECE, temperature scaling, conformal coverage in/out of distribution, verdicts |
| `test_branches.py` | leakage-free splits, shortcut cleaning, perturbations, network output shapes, end-to-end runs of every branch (incl. GenImage unseen generators and video hold-out) |
| `test_system_and_app.py` | unified system with all 4 modalities, noisy-OR maths, lite mode, dashboard, table generation |

Each test is a plain Python function whose name starts with `test_` and uses `assert`. pytest finds
and runs them. During development the suite caught a real bug (the calibration plot crashed when some
probability bins were empty), which shows why automated tests are useful.
