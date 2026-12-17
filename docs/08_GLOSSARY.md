# 8. Glossary

| Term | Meaning |
|---|---|
| **AIGC** | AI-Generated Content |
| **Deepfake** | media (usually video/face) manipulated or generated with deep learning |
| **Spoof / bona fide** | speech-security terms for fake vs genuine speech |
| **Modality** | type of data: text, image, audio, video |
| **Logit** | the raw score before the sigmoid; positive = synthetic |
| **Sigmoid** | σ(z) = 1/(1+e^(−z)); turns a logit into a probability between 0 and 1 |
| **Logistic regression (LR)** | linear model + sigmoid; simple, fast, interpretable baseline |
| **TF-IDF** | term frequency × inverse document frequency; word-importance features for text |
| **GPT-2** | small open language model (OpenAI, 2019), used here only to compute text statistics |
| **GLTR** | Giant Language model Test Room: detection by token rank statistics (Gehrmann et al., 2019) |
| **Transformer** | neural architecture based on self-attention (Vaswani et al., 2017) |
| **RoBERTa** | Robustly-optimised BERT, a pretrained Transformer encoder (Liu et al., 2019) |
| **Fine-tuning** | continuing to train a pretrained model on your own labelled task |
| **Transfer learning** | reusing knowledge from a model trained on a different, larger dataset (ImageNet) |
| **CNN** | convolutional neural network; learns local patterns in images or spectrograms |
| **ResNet-18** | 18-layer CNN with residual (skip) connections (He et al., 2016) |
| **EfficientNet-B0** | CNN scaled for efficiency (Tan & Le, 2019) |
| **Fourier transform (FFT)** | splits a signal/image into frequencies; reveals generator up-sampling artefacts |
| **Spectrogram / log-mel** | image of audio energy over time and frequency (mel = human-hearing-like scale) |
| **LFCC** | linear-frequency cepstral coefficients; classic spoofing features |
| **wav2vec 2.0** | self-supervised speech Transformer (Baevski et al., 2020) |
| **GRU / BiGRU** | gated recurrent unit; bidirectional = reads the sequence forwards and backwards |
| **Viola-Jones / Haar cascade** | classic fast face detector (2001) used for cropping faces |
| **Epoch** | one full pass over the training data |
| **AdamW** | the optimiser (Adam with decoupled weight decay) |
| **Learning rate / warm-up / one-cycle** | step size of training and how it changes over time |
| **Class imbalance / pos_weight** | unequal class counts; the loss is re-weighted to compensate |
| **Data leakage** | test information sneaking into training (e.g. same question in both splits) |
| **Shortcut learning** | model uses a spurious cue (spacing, silence) instead of the real signal |
| **Distribution shift / OOD** | test data differs from training data (out-of-distribution) |
| **Ablation** | removing or changing one component to measure its effect |
| **Accuracy / F1** | correct fraction / harmonic mean of precision and recall |
| **ROC / AUC** | curve of TPR vs FPR over thresholds / area under it |
| **EER** | error rate where false-acceptance equals false-rejection |
| **Calibration** | probabilities match real frequencies (80% confidence → right 80% of the time) |
| **ECE** | expected calibration error: average confidence-accuracy gap |
| **Temperature scaling** | divide logits by T fitted on validation data to fix over-confidence |
| **Reliability diagram** | plot of predicted probability vs observed frequency |
| **Conformal prediction** | method that outputs prediction *sets* with guaranteed coverage |
| **Split conformal** | thresholds computed on a held-out calibration set (our validation set) |
| **Mondrian / class-conditional** | separate thresholds per class, so the guarantee holds per class |
| **Coverage** | fraction of items whose set contains the true label (target 1−α = 95%) |
| **α (alpha)** | allowed error level (0.05) |
| **Exchangeability** | the assumption behind conformal guarantees: test and calibration data are interchangeable (same distribution) |
| **False-accusation rate** | fraction of genuine items declared synthetic with certainty |
| **Abstention / "uncertain"** | the model declines to decide |
| **Noisy-OR** | P(any) = 1 − Π(1 − p_i); combines independent probabilities |
| **Reliability gap** | clean AUC minus worst AUC under shift/perturbation |
| **Gradio** | Python library used for the web UI |
| **Checkpoint** | saved model weights |
| **MPS** | Apple's GPU backend for PyTorch (what this Mac uses) |
