# MIRAGE: Complete Project Guide (read this before your viva)

This folder explains the whole project end to end, in simple language, so you can explain and
defend every part of it. Read the files in order.

| # | File | What you learn | Time to read |
|---|------|----------------|--------------|
| 1 | [01_PROJECT_OVERVIEW.md](01_PROJECT_OVERVIEW.md) | What MIRAGE is, the problem, objectives, what is new, how it differs from existing work | 15 min |
| 2 | [02_HOW_IT_WORKS.md](02_HOW_IT_WORKS.md) | The architecture, every model, calibration, conformal prediction, all metrics, explained simply | 45 min |
| 3 | [03_DATASETS.md](03_DATASETS.md) | The four datasets, how they are split, and the "shortcut" problems we control for | 15 min |
| 4 | [04_HOW_TO_RUN.md](04_HOW_TO_RUN.md) | Setup, downloading data, running experiments, starting the UI, building the paper | 10 min |
| 5 | [05_CODE_WALKTHROUGH.md](05_CODE_WALKTHROUGH.md) | Every file and the important functions, so you can answer "show me where X happens" | 30 min |
| 6 | [06_RESULTS.md](06_RESULTS.md) | The actual numbers we obtained and what they mean | 20 min |
| 7 | [07_VIVA_QUESTIONS.md](07_VIVA_QUESTIONS.md) | 60+ likely viva questions with model answers | 60 min |
| 8 | [08_GLOSSARY.md](08_GLOSSARY.md) | Every technical term in one place | reference |
| 9 | [09_WINDOWS_LAPTOP.md](09_WINDOWS_LAPTOP.md) | Running MIRAGE on a low-end Windows laptop (lite mode) | 5 min |
| 10 | [10_DEPLOY_ONLINE.md](10_DEPLOY_ONLINE.md) | Putting it online: results website (Vercel) + live app (Hugging Face Spaces) | 10 min |

**One-line pitch (memorise this):**
> MIRAGE is one plug-in framework that detects AI-generated text, images, speech and video. It gives
> every decision a calibrated probability and a *statistical guarantee* on how often real content is
> falsely flagged. We use it to test, across all four modalities with one protocol, *when that
> guarantee breaks*: on new domains, unseen generators and compressed or noisy files.

**30-second version for the examiner:**
> Deepfake and AI-text detectors are usually reported with very high accuracy, but only on data that
> looks like their training data. In real life they meet new generators and re-compressed uploads, and
> then their confidence becomes unreliable. That is dangerous: a student can be falsely accused of using
> ChatGPT. MIRAGE puts the same reliability layer (temperature calibration and conformal prediction)
> on detectors for all four media types. It also adds an "uncertain" answer, so the system says
> "I don't know" instead of guessing. We then measure, side by side, how each modality's reliability
> degrades under its realistic kind of shift, and summarise this in a reliability report card.
