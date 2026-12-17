# 3. Datasets

All datasets are public research datasets. Cite them in the paper; they are in `paper/references.bib`.

## 3.1 HC3: Human ChatGPT Comparison Corpus (text)
- **Paper:** Guo et al., 2023, "How Close is ChatGPT to Human Experts?"
- **Content:** questions from 5 domains: `reddit_eli5` (Explain Like I'm Five), `open_qa`, `wiki_csai`
  (computer science), `finance`, `medicine`. Each question has human answers and ChatGPT answers.
- **Size after our filtering (≥ 10 words):** 84,792 answers (26,822 AI, 57,970 human).
- **Download:** automatic from Hugging Face (`Hello-SimpleAI/HC3`).
- **Split:** 70/10/20 **by question**. *Why:* answers to the same question share vocabulary, so if
  one answer were in training and another in test, the test would be too easy ("leakage").
- **Balancing:** each split is down-sampled to 50% human / 50% AI.
- **Shortcut:** human answers contain spacing artefacts (" ." , "( "), so we normalise them.
- **Cross-domain protocol:** train on one domain, test on the other four (5×5 table).

## 3.2 CIFAKE (images)
- **Paper:** Bird & Lotfi, IEEE Access 2024.
- **Content:** 60,000 real images (from CIFAR-10) and 60,000 images generated with Stable Diffusion v1.4
  to look like the same 10 classes (planes, cars, birds...). All 32×32 pixels.
- **Split:** official 100k train / 20k test; we hold out 10% of train for validation.
- **Download:** `python scripts/download_data.py cifake` (public Hugging Face mirror).
- **Limitation:** only one generator, so no cross-generator test on CIFAKE itself (hence GenImage below). Tiny resolution.

## 3.2b GenImage (images, unseen-generator test)
- **Paper:** Zhu et al., NeurIPS 2023 Datasets & Benchmarks ("GenImage: A Million-Scale Benchmark...").
  We use the public **Tiny-GenImage** subset (28k train / 7k test, licence CC BY-NC-SA 4.0: OK for
  academic, non-commercial use).
- **Content:** real ImageNet photos + images from **7 generators**: ADM, BigGAN (a GAN), GLIDE,
  Midjourney, Stable Diffusion 1.5, VQDM, Wukong (7 generators; this subset has no SD 1.4).
- **Protocol (standard for GenImage):** train on real vs **SD 1.5 only** (the GenImage protocol uses SD 1.4, which this subset lacks), test on each generator
  separately. This is the image equivalent of "unseen attacks" in speech, and the image row of the
  reliability report card uses this model.
- **Known bias:** real ImageNet photos are JPEG files while many generated images are PNG, so a model
  can learn "JPEG artefacts = real" (Grommelt et al., 2024, "Fake or JPEG?"). Our JPEG-perturbation
  test on this model checks exactly that: if AUC collapses after JPEG compression, the model relied
  on the format shortcut.
- **Download:** `python scripts/download_data.py genimage` (~8.4 GB).

## 3.3 ASVspoof 2019 Logical Access (speech)
- **Paper:** Wang et al., Computer Speech & Language 2020. Licence ODC-By (free with attribution).
- **Content:** English speech from 107 speakers. "Spoofed" utterances are made with 19 different
  text-to-speech and voice-conversion systems (A01–A19).
- **Split (official):** train 25,380 (attacks A01–A06) · dev 24,844 (A01–A06) · eval 71,237
  (attacks A07–A19). Most eval attacks are **unseen in training**. A16 and A19 reuse the algorithms
  of A04 and A06; the rest are new. This tests generalisation built into the benchmark.
- **We use:** train → training, dev → validation (temperature and conformal thresholds), eval → test
  (subsampled to ≤ 1,000 utterances per attack and 1,000 bona fide for speed).
- **Download:** `python scripts/download_data.py asvspoof` (~7.5 GB; mirror of the official release).
- **Shortcut:** silence duration differs between real and spoofed files (Müller et al., 2021), so we
  run a silence-trimmed variant.

## 3.4 FaceForensics++ (video)
- **Paper:** Rössler et al., ICCV 2019.
- **Content:** 1,000 real YouTube videos, each manipulated with 4 methods: **Deepfakes** and
  **FaceSwap** (identity swap), **Face2Face** and **NeuralTextures** (expression re-enactment).
- **Access:** you must fill the request form at https://github.com/ondyari/FaceForensics. Its licence
  forbids redistribution, so we do not use unofficial mirrors. Download the c23 (light compression)
  version.
- **Split:** 70/10/20 by target video ID, so a fake and its source video stay in the same split.
- **Layout expected:** `data/video/real/*.mp4` and `data/video/fake/<Method>/*.mp4`.
- **Quick alternative:** Kaggle DFDC `train_sample_videos` (400 videos, needs a Kaggle account and
  accepting the competition rules) → `python scripts/prepare_dfdc_sample.py <folder> data/video`.
  It has no method labels, so there is no leave-one-method-out table.

## 3.5 Why these four?
They are the **standard, most-cited** benchmarks of their modality, which lets examiners compare our
numbers with published ones. They also each provide a natural **distribution shift**: domains in HC3,
unseen attacks in ASVspoof and different methods in FF++. That shift is what our reliability audit needs.
