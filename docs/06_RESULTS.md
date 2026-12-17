# 06 — Results (what we found, and what it means)

All numbers come from real runs saved in `results/` (JSON) and are the same numbers used in the paper
tables (`paper/tables/*.tex`), the Gradio dashboard and `report.html`. Values are in %.

> To see everything at once without Python: double-click **`report.html`**.
> To regenerate: `python scripts/make_tables.py` (paper tables) and `python scripts/make_report.py` (web page).

---

## 1. Headline: in-distribution accuracy (Table "main")

| Branch / dataset | Detector | Acc | AUC | EER | ECE (cal.) |
|---|---|---|---|---|---|
| Text / HC3 | TF-IDF + LR | 98.17 | 99.81 | 1.85 | 0.78 |
| | GPT-2 stats + LR | 97.90 | 98.85 | 2.07 | 0.94 |
| | RoBERTa | **98.85** | **100.00** | **0.25** | 0.81 |
| Image / CIFAKE | Fourier + LR | 77.26 | 84.55 | 22.76 | 2.11 |
| | Small CNN | 96.06 | 99.32 | 3.97 | 0.38 |
| | ResNet-18 | **97.80** | **99.79** | **2.00** | 0.38 |
| | EfficientNet-B0 | 96.73 | 99.49 | 3.36 | 0.55 |
| Audio / ASVspoof 2019 LA (eval = unseen attacks A07–A19) | LFCC + LR | 76.77 | 91.85 | 15.20 | 14.53 |
| | wav2vec 2.0 + LR | **98.01** | **99.69** | **2.82** | 0.64 |
| | Mel-CNN | 69.98 | 95.64 | 10.47 | 25.00 |
| Video / FaceForensics++ | all | – | – | – | – |

**Takeaway:** on the test split that looks like the training data, every branch reaches near-perfect AUC.
Even the cheap TF-IDF model scores 99.8 AUC on text. These numbers alone would make the system look "solved".
The rest of this page shows why it is not.

Video is empty because FaceForensics++ needs an access request (see `03_DATASETS.md`). The code is tested end to end
on synthetic video in the test suite; once you have the data, run `scripts/run_all_experiments.sh` again
and the tables fill in automatically.

---

## 2. Main contribution: the cross-modal reliability report card

Strongest detector per branch, evaluated clean and under shift (unseen domains, generators, attacks and post-processing):

| Branch | AUC clean | AUC OOD (mean) | AUC perturbed (mean) | Reliability gap ↓ | Coverage clean | Coverage under shift (mean / worst) | False accusation under shift |
|---|---|---|---|---|---|---|---|
| Text (RoBERTa) | 100.0 | 94.6 | 99.0 | 27.0 | 95.2 | 56.0 / **8.0** | **19.0** |
| Image (ResNet-18, trained on SD1.5) | 96.7 | **67.0** | 96.8 | **52.3** | 98.3 | 84.2 / 59.0 | 1.8 |
| Audio (wav2vec 2.0) | 99.7 | 99.7 | 90.8 | 20.4 | 75.7 | 83.3 / 60.3 | 4.9 |
| Video | – | – | – | – | – | – | – |

*Reliability gap* = clean AUC − worst AUC over all shifted conditions. *Coverage* should be ≥ 95% if the conformal 95% guarantee holds.

**Key findings (use these for your `[FILL]` paragraphs, in your own words):**

1. **High clean accuracy does not mean reliable.** Every branch is 96.7–100 AUC clean, but the worst-case drop is
   20–52 AUC points.
2. **Images are the weakest under generator shift.** A detector trained on Stable Diffusion 1.5 averages only 67 AUC on
   unseen generators. Robustness to JPEG, blur and rescale is fine (96.8), so the problem is *which generator*, not
   *post-processing*.
3. **The conformal guarantee breaks under shift.** In-distribution, text coverage is 95.2% with **0** false accusations.
   That matches the theory. Across domains, mean coverage falls to 56% and in the worst pair to 8%, and **19% of human texts
   get wrongly flagged** as synthetic. Conformal prediction is only valid under exchangeability, and domain shift breaks it.
4. **Audio is the opposite case.** The eval set is already made of unseen attacks, so OOD ≈ clean (99.7). Additive noise
   is what hurts it (perturbed mean 90.8).

---

## 3. Text: cross-domain generalisation (RoBERTa, AUC)

Rows = trained on, columns = tested on (ELI5, OpenQA, WikiCS, Finance, Medicine).

| train \ test | ELI5 | OpenQA | WikiCS | Fin. | Med. |
|---|---|---|---|---|---|
| ELI5 | **100.00** | 99.55 | 94.87 | 99.23 | 99.34 |
| OpenQA | 96.47 | **100.00** | 95.01 | 72.97 | 98.09 |
| WikiCS | 98.52 | 99.18 | **99.38** | 96.09 | 98.98 |
| Finance | 99.50 | 86.60 | 90.70 | **99.98** | 97.39 |
| Medicine | 97.78 | 94.27 | 84.15 | 93.26 | **99.99** |

**Meaning:** AUC (ranking) mostly survives, falling to 73 at worst (OpenQA→Finance). The *threshold*, however, does not
transfer, which is why conformal coverage collapses even when AUC still looks fine. Viva line: *"AUC measures ranking;
the guarantee depends on the threshold, and the threshold is what shift breaks."*

Robustness to typos: AUC 99.94 / 99.67 / 97.49 at 5 / 10 / 20% character noise, so text is robust to typos.

---

## 4. Image

**Post-processing robustness (AUC):**

| Model | clean | JPEG q75 | JPEG q50 | blur σ=1 | rescale 0.5 |
|---|---|---|---|---|---|
| ResNet-18 (CIFAKE) | 99.79 | 99.78 | 99.40 | **81.12** | **84.53** |
| ResNet-18 + degradation aug. | 99.75 | 99.75 | 99.45 | 98.94 | 98.83 |
| ResNet-18 (GenImage SD1.5) | 96.71 | 96.68 | 96.70 | 96.82 | 96.85 |

- Blur and downscaling remove the high-frequency traces the CIFAKE model relies on (−15 to −19 AUC).
  **Training with random degradation fixes it almost completely** for free (clean AUC is unchanged).
- The GenImage model does *not* collapse under JPEG. This shows we avoided the known JPEG-vs-PNG shortcut
  (Grommelt et al., 2024): we kept the original file bytes for both classes.

**Unseen generators (trained on SD1.5, GenImage):** SD1.5 96.7 → Wukong 96.4 (a similar diffusion model),
GLIDE 67.7, Midjourney 65.2, VQDM 65.1, BigGAN 63.0, **ADM 44.4** (worse than chance). Conformal coverage ranges from 59% to 98%.
**Meaning:** the detector learns "SD-family fingerprints", not "AI-ness".

**Fix used in the app: train on all 7 generators** (ResNet-18, 224 px, degradation augmentation; held-out GenImage images):

| | SD1.5 | ADM | BigGAN | GLIDE | Midjourney | VQDM | Wukong |
|---|---|---|---|---|---|---|---|
| AUC, trained on SD1.5 only | 96.7 | 44.4 | 63.0 | 67.7 | 65.2 | 65.1 | 96.4 |
| **AUC, trained on all 7** | **97.6** | **99.2** | **99.0** | **98.5** | **94.9** | **94.4** | **97.6** |

Seeing more generators is what makes an image detector generalise. It still only knows these 7: brand-new
generators (e.g. the latest DALL-E / Gemini / Flux models) may still fool it.

---

## 5. Audio (ASVspoof 2019 LA)

Pooled EER: LFCC 15.20, **wav2vec 2.82**, Mel-CNN 10.47, Mel-CNN + silence trim 19.50.

- **Silence shortcut:** trimming leading and trailing silence makes Mel-CNN *worse* (10.5 → 19.5 EER). Part of what the plain
  Mel-CNN "detects" is silence length, a known dataset artefact. Good viva point: *we controlled for it and measured it.*
- Hardest attacks: A17 (EER 32–37% for LFCC/Mel-CNN), A12, A13, A10. wav2vec stays ≤ 5.3% EER on every attack.
- Noise is the weak spot: Mel-CNN AUC 95.6 → 73.1 (20 dB) → **33.1 (10 dB)**. Resampling to 8 kHz barely matters (94.4).
- Mel-CNN calibration is poor (ECE 25%, coverage 49.7%), so the app now uses **wav2vec 2.0 + LR** (Mel-CNN only on
  laptops with ≤ 4 GB RAM). Through the app (60 real + 60 AI clips from unseen attacks):

| App speech model | Real voices: correct / not sure / wrong | AI voices: correct / not sure / wrong |
|---|---|---|
| Mel-CNN (old) | 97% / 3% / 0% | 57% / 37% / **7%** |
| **wav2vec 2.0 + LR (new)** | 97% / 2% / 2% | **65%** / 33% / **2%** |

  The many "not sure" answers on AI voices are the conformal layer doing its job: these attacks were never seen in
  training, so it abstains instead of guessing. The app also scores the **whole recording** (up to 8 windows of 4 s)
  instead of only the first 4 seconds.

---

## 6. System testing and CPU cost

- **Automated tests:** 38 / 38 pass (`pytest`, about 60 s). They cover metrics, conformal maths, every branch (train → save
  → load → predict on synthetic data), the `Mirage` system and the UI functions. Report: `results/tests/junit.xml`.
- **First real-user test (Dec 2026) and what it changed.** Testing the app with everyday inputs showed three problems:
  1. **Short text** (one 9-word sentence) was judged although text detectors are near-random there. Measured on HC3
     test answers cut short: TF-IDF 60.5% / 68.3% / 83.0% / 98.7% accuracy at 10 / 20 / 40 / all words
     (RoBERTa 52.8 / 59.3 / 91.0 / 98.3). **Fix:** fewer than 40 words is answered "Not sure, too short".
  2. **Images** from generators outside CIFAKE were mostly missed: the light CNN flagged only 28% of Midjourney
     images. The CIFAKE ResNet-18 flagged 100% of real photos. **Fix:** ResNet-18 trained on all 7 GenImage generators (§4).
  3. **Speech** used the weakest model and only the first 4 seconds. **Fix:** wav2vec 2.0 over the whole clip (§5).
- **CPU benchmark (2 threads, no GPU):**

| Model | Size | Latency / sample | Extra RAM |
|---|---|---|---|
| TF-IDF + LR | 4.8 MB | 0.3 ms | 81 MB |
| RoBERTa | 502 MB | 28.1 ms | 525 MB |
| Small CNN | 1.2 MB | 1.2 ms | small |
| ResNet-18 (CIFAKE, 128 px) | 44.8 MB | 6.5 ms | 65 MB |
| **ResNet-18 (GenImage, 224 px), used in the app** | 44.8 MB | 10.8 ms | ~65 MB |
| Mel-CNN | 1.3 MB | 5.3 ms | small |
| **wav2vec 2.0 + LR, used in the app** | 380 MB | 84 ms per 4 s window | 494 MB |

Lite mode (`start_app.bat`) needs about **430 MB** of model files and under **1 GB of RAM** in total, and answers in
well under a second per item on 2 CPU threads. On a 4 GB laptop, `start_app_low_ram.bat` swaps wav2vec for the 1 MB
Mel-CNN (see `09_WINDOWS_LAPTOP.md`).

---

## 7. Limitations (say these before the examiner does)

- No video results yet (dataset access pending).
- CIFAKE images are 32×32, far smaller than real-world images. GenImage partly addresses this.
- Tiny-GenImage has no SD1.4 split, so we trained on SD1.5 instead of the original protocol's SD1.4.
- Conformal guarantees hold only under exchangeability. We *measure* the failure but do not fix it. Future work:
  adaptive or weighted conformal prediction, and test-time recalibration.
- Text data is from ChatGPT (2022–23). Newer LLMs may be harder to detect.
