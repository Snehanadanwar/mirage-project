# 1. Project Overview

## 1.1 Title
**MIRAGE: A Unified and Extensible Framework for Detecting AI-Generated Text, Images, Audio, and Video**

MIRAGE = **M**ulti-modal **I**dentification of **R**ealistic **A**I-**G**enerated **E**vidence.
(A mirage is something that looks real but is not, which is exactly what AI-generated content is.)

## 1.2 The problem (why this project matters)
Generative AI can now create:
- **Text**: ChatGPT-style essays, answers and news articles.
- **Images**: photorealistic pictures from Stable Diffusion, Midjourney and similar tools.
- **Speech**: cloned voices that sound like a real person (used in phone scams).
- **Video**: "deepfakes" where one person's face is swapped onto another's.

This content is used for misinformation, fraud (fake voice calls asking for money), harassment and
cheating. People cannot reliably tell it apart from real content, so automatic detectors are needed.

**But detectors have three practical problems:**
1. **They are separate.** Each media type has its own tools, datasets and score formats, and a
   moderator has to juggle them all.
2. **They are over-confident.** A detector may say "99% fake" when it is actually right only 70% of
   the time. Raw neural-network probabilities are usually not trustworthy.
3. **They break on new data.** A detector trained on one generator (e.g. ChatGPT) or one dataset is
   usually tested on more data from the same source. On a new generator, a new topic or a
   compressed WhatsApp-forwarded file, its accuracy and its confidence both collapse.
   Papers rarely measure this.

A false "this is fake" can wrongly accuse a student, or get a real piece of evidence dismissed. So
the *reliability* of the decision matters as much as accuracy.

## 1.3 Objectives
1. Build detectors for **four modalities** (text, image, speech, video), each comparing a simple,
   classical baseline with a deep-learning model.
2. Put all of them behind **one shared decision layer**:
   - *temperature scaling* → calibrated probabilities;
   - *class-conditional conformal prediction* → decisions with a **guaranteed maximum false-accusation
     rate** (e.g. ≤ 5% of real content is flagged as fake), plus an **"uncertain"** answer when the
     detector cannot decide safely.
3. **Stress-test** every modality under its realistic form of distribution shift:
   - text → new topic domains (train on Reddit, test on medicine/finance...);
   - speech → voice-synthesis attacks never seen in training;
   - video → face-manipulation methods held out from training;
   - all → compression, blur, noise, typos.
4. Compare the modalities **side by side** with a **reliability report card**.
5. Control for known **dataset shortcuts** that make detectors look better than they are.
6. Provide a **working web UI** (detect + results dashboard) and **reproducible code**.

## 1.4 What is new (our contribution) and what is NOT new
Be honest about this in the viva; examiners respect it.

**Already exists (we cite these, and do NOT claim them):**
- Unified multi-modal detection toolkits/benchmarks: LOKI (ICLR 2025), DetectZoo (2026), the Media
  Intelligence Platform (ECCV-W 2026), IVT-Guard (2026), "Multimodal AI Detection in Two Words"
  (NeurIPS 2026).
- Conformal prediction for AI-*text* detection: Zhu et al. 2025 (MCP), TriBet 2026, Janga & Zhan 2026.
- Calibration under shift *within one modality*: Pascu et al. 2024 (speech), CDTS 2026 (images).

**What MIRAGE adds (our claims):**
1. **One modality-agnostic decision layer** (calibration + class-conditional conformal abstention)
   applied identically to text, image, speech and video.
2. **A cross-modal reliability audit**: the first side-by-side comparison, under one protocol, of how
   calibration and conformal guarantees degrade under each modality's native shift. Earlier works
   did this for one modality at a time.
3. **A reliability report card** (clean AUC, OOD AUC, perturbed AUC, worst-case gap, ECE under
   shift) as a practical tool to decide which detector to trust.
4. **Shortcut controls** (HC3 spacing artefacts, ASVspoof silence) measured on accuracy *and*
   calibration.

If asked "isn't this just combining existing models?", answer: *the detectors themselves are
standard on purpose. The contribution is the shared reliability layer and the controlled
cross-modal study of when the guarantees fail, which no prior single-modality paper could show.*

## 1.5 How it differs from typical student/senior projects
| Typical project | MIRAGE |
|---|---|
| One modality (usually images or text) | Four modalities, one framework |
| Reports accuracy only | Accuracy + AUC + EER + calibration (ECE) + conformal coverage |
| Tests on the same dataset it trained on | Tests on unseen domains, unseen attacks, held-out methods, compressed/noisy data |
| Always gives an answer | Says "uncertain" when it cannot decide within a guaranteed error rate |
| Explains predictions with heat-maps | Focus is on *trustworthiness of the decision*, not visual explanation |

## 1.6 Scope and limitations (say these before the examiner does)
- Datasets are older (ChatGPT-3.5 text, Stable Diffusion 1.4 images, ASVspoof 2019, FaceForensics++).
  Newer generators may fool the detectors. Our shift experiments estimate that risk.
- The four detectors are trained separately. There is no dataset where the same post has text,
  image, audio and video, so the combination uses a simple noisy-OR rule, not learned fusion.
- The conformal guarantee is mathematically valid only when test data resembles the calibration data
  ("exchangeability"). Showing *how much it breaks* when that is not true is part of our results.
- CIFAKE images are 32×32 pixels. High-resolution performance is untested.
