# 7. Viva Questions and Model Answers

Answer in your own words. These are guides, not scripts. For any number, check `06_RESULTS.md`.

## A. Motivation and novelty
**1. What is your project in one sentence?**
A plug-in framework that detects AI-generated text, images, speech and video, gives each decision a
calibrated probability and a guaranteed bound on false accusations, and measures across all four
modalities when that guarantee breaks under realistic shifts.

**2. Why is this problem important?**
Synthetic media drives misinformation, voice-cloning fraud and academic dishonesty. Detectors are
deployed in high-stakes settings, and a wrong "this is fake" can harm an innocent person. So we need
not just accuracy but *trustworthy confidence*.

**3. What is novel? Many people have built deepfake detectors.**
The detectors are deliberately standard. Our contribution is (i) one shared reliability layer
(temperature scaling + class-conditional conformal prediction with abstention) applied identically to
four modalities, and (ii) a controlled cross-modal audit of how calibration and conformal coverage
degrade under each modality's native shift, summarised in a reliability report card. Previous work
studied calibration or conformal guarantees in one modality at a time.

**4. Isn't a unified multi-modal detector already published?**
Yes: LOKI (ICLR 2025), DetectZoo, the Media Intelligence Platform, IVT-Guard and "Two Words" (2026).
We cite them and do not claim to be the first unified detector. They focus on accuracy and coverage
of modalities; none compares the validity of confidence and guarantees across modalities under shift.

**5. Has conformal prediction been used for AI detection before?**
For text, yes (Zhu et al. 2025; TriBet 2026; Janga & Zhan 2026). We found no conformal prediction-set
study for image, speech or video detection, and none comparing modalities. So our claim is the
cross-modal comparison, not the method.

**6. Why did you not make a single model that takes all modalities?**
There is no public dataset where the same item has text, image, audio and video labels, and
separate branches let each use the best architecture. The shared layer still makes the outputs
comparable and combinable (noisy-OR). Learned fusion is future work.

## B. Methods
**7. Why use simple baselines?**
They show how hard each task really is. If TF-IDF reaches ~98% on HC3, the dataset has strong style
cues. Baselines also show whether deep models generalise better under shift.

**8. Explain TF-IDF.**
Each document becomes a vector over words/bigrams. TF counts how often a term appears; IDF
down-weights terms common to all documents. Logistic regression then learns a weight per term.

**9. What does the GPT-2 feature model capture?**
How "predictable" a text is to a language model: average log-probability, entropy, and how often the
actual token is GPT-2's top-1/10/100/1000 guess. Machine text tends to choose highly ranked tokens.

**10. Why RoBERTa and not ChatGPT itself as a detector?**
RoBERTa is open, small (125M parameters), fine-tunable on a laptop and a strong published detector
baseline. Large chat models are expensive, closed, and not reliably calibrated as classifiers.

**11. Why does a Fourier transform help detect generated images?**
Generators up-sample feature maps, which leaves periodic high-frequency artefacts that natural photos
lack. They show up as anomalies in the radially averaged spectrum.

**12. Why ImageNet pretraining for 32×32 images?**
Pretrained filters (edges, textures) transfer well and speed up training. We up-sample to 128×128 to
match the network's expected scale and compare against a CNN trained from scratch on 32×32.

**13. What is a log-mel spectrogram?**
The short-time Fourier transform of audio, mapped to the mel scale (spacing similar to human hearing)
and log-compressed. It is a 2-D image (frequency × time) that a CNN can process.

**14. LFCC vs MFCC?**
MFCC uses mel (log-spaced) filters that compress high frequencies. LFCC uses linear spacing, which
keeps high-frequency detail where vocoder artefacts appear. It is the standard ASVspoof baseline.

**15. Why wav2vec 2.0 layer 5?**
Lower and middle layers of self-supervised speech models keep acoustic detail (useful for artefacts),
while top layers become more linguistic. Middle layers are commonly best for spoofing detection.

**16. How does your video model use time?**
ResNet-18 encodes each of 8 frames. A bidirectional GRU reads the sequence forwards and backwards to
model temporal consistency, and a linear head gives the logit. The frame-average variant ignores
order, so comparing the two isolates the benefit of temporal modelling.

**17. Why crop faces?**
FaceForensics++ manipulations affect only the face. Cropping removes irrelevant background and makes
the manipulation a larger part of the input.

**18. How do you handle class imbalance?**
Text and image splits are balanced by down-sampling. In audio and video we weight the loss
(`pos_weight` = #real/#fake) and use class-balanced logistic regression.

## C. Calibration and conformal prediction (expect deep questions here)
**19. What is calibration?**
A model is calibrated if, among all items it gives 80%, about 80% are truly positive. We measure it
with ECE and reliability diagrams.

**20. How does temperature scaling work, and does it change accuracy?**
Logits are divided by a scalar T fitted on validation data to minimise negative log-likelihood. It is
monotonic, so the ranking (AUC, EER) and the 0.5-threshold decisions are unchanged; only the
confidence values change.

**21. Explain conformal prediction simply.**
Instead of one label, output a set of labels that contains the true one with probability ≥ 1−α.
Using held-out data, we find how unusual true labels typically look (non-conformity scores) and
include any label that looks at least that usual.

**22. Why class-conditional (Mondrian)?**
Standard conformal guarantees coverage on average over classes. A detector could then over-cover fakes
and under-cover real items. Computing separate thresholds per class guarantees ≥ 95% coverage for
real items specifically, which bounds the false-accusation rate.

**23. What exactly is guaranteed?**
If test data is exchangeable with the calibration (validation) data, P(true label ∈ set | class c)
≥ 1−α for each class. With α = 0.05, at most 5% of genuine items are flagged as synthetic with
certainty (in expectation).

**24. What happens under distribution shift?**
The exchangeability assumption fails, so the guarantee can break: coverage drops below 95%. Measuring
how much, and for which modality, is our main experimental question.

**25. Where does the ⌈(n+1)(1−α)⌉/n come from?**
It is the finite-sample correction. With n calibration scores plus one test score, the test score's
rank is uniform among n+1 positions, so this quantile guarantees coverage ≥ 1−α exactly, not just
asymptotically.

**26. What is the difference between "uncertain" and a 50% probability?**
"Uncertain" means the conformal set contains both labels (or none), so the model cannot commit while
keeping the error guarantee. It is decided by thresholds calibrated per class, not by a fixed 0.5.

**27. Why not just pick a threshold yourself?**
A hand-picked threshold has no error guarantee. Conformal thresholds come from data and have a
provable error bound under exchangeability.

## D. Evaluation
**28. Why AUC and EER instead of only accuracy?**
Accuracy depends on one threshold and on class balance. AUC summarises all thresholds. EER is the
standard metric in speech anti-spoofing, so we can compare with published ASVspoof results.

**29. How did you prevent data leakage?**
HC3 is split by question, and FaceForensics++ by source video ID. ASVspoof uses the official
speaker-disjoint partitions. Calibration and conformal thresholds use only validation data, never test.

**30. What are the shortcuts you controlled?**
HC3 human answers have spacing artefacts, so we normalise text. In ASVspoof 2019, silence duration
correlates with the label, so we train a silence-trimmed model and compare.

**31. Why are the ASVspoof eval attacks "unseen"?**
Training uses A01–A06. Evaluation uses A07–A19, generated with different TTS/VC systems; only A16 and
A19 reuse earlier algorithms. So pooled eval EER already measures generalisation.

**32. What is leave-one-method-out?**
Train the video model on three of the four FaceForensics++ methods and test on the fourth, to
simulate a new deepfake tool appearing after deployment.

**33. Why test JPEG/blur/noise/typos?**
Real content is re-compressed by social media, recorded over phones or typed with errors. A detector
that only works on pristine files is not useful in practice.

**34. What is the reliability report card?**
One table: per modality, clean AUC, mean OOD AUC, mean perturbed AUC, reliability gap (clean minus
worst AUC) and ECE clean vs under shift. It shows which detector to trust in deployment, which may
differ from which has the best benchmark score.

**35. CIFAKE has only one generator. How do you test images on unseen generators?**
With GenImage: we train on real ImageNet photos vs Stable Diffusion 1.5 only, then test on 6 other
generators (Midjourney, ADM, GLIDE, VQDM, Wukong, BigGAN). We also check the known JPEG-vs-PNG
bias of GenImage with the JPEG-compression test.

## E. Results (fill in from 06_RESULTS.md)
**36. What were your best in-distribution results?** → see Table 1 in `06_RESULTS.md`.
**37. Which modality was most fragile under shift?** → see the report card.
**38. Did the conformal guarantee hold in-distribution?** → yes/no, with the coverage numbers.
**39. Did temperature scaling help?** → compare raw vs calibrated ECE.
**40. Did degradation augmentation help image robustness?** → compare `resnet18` vs `resnet18_aug`.
**41. Did silence trimming change audio EER?** → compare `melcnn` vs `melcnn_trim`.
**42. Why is TF-IDF so strong on HC3?** ChatGPT has a consistent style (formal connectives, structured
lists, hedging) and HC3 human answers are informal (Reddit), so word statistics separate them. This
says more about the dataset than about real-world difficulty, which is why cross-domain tests matter.

## F. Implementation
**43. Which libraries did you use?** PyTorch, torchvision, torchaudio, Hugging Face Transformers,
scikit-learn, SciPy, OpenCV, Gradio, Matplotlib.
**44. Hardware?** Apple M3 Pro (MPS GPU backend), 36 GB RAM; Kaggle T4 GPU for full-size runs.
**45. Training details?** RoBERTa: AdamW, lr 2e-5, 2 epochs, batch 16, max 256 tokens. ResNet-18:
AdamW, lr 1e-4, one-cycle schedule, batch 128. Mel-CNN: lr 1e-3, batch 64. Best checkpoint by
validation AUC/EER. Seed 42.
**46. How long does it take?** See `results/logs/` timestamps (roughly 3–4 h for everything on the Mac).
**47. How do you add a new modality?** Write `<new>_detector.py` that returns logits and calls
`evaluate_and_save`, and add one loader line to `BRANCHES` in `system.py`.
**48. How does the UI get the verdict?** `Mirage.analyze` → branch logit → divide by stored T →
sigmoid → compare with stored conformal thresholds → verdict.
**49. Is the demo exposed to the internet?** No. It binds to 127.0.0.1 (local only) deliberately.

## G. Limitations, ethics and future work
**50. Main limitations?** Older generators in the datasets, separately trained branches with a
noisy-OR combination, small images (32×32), 8 video frames, and the conformal guarantee only valid
under exchangeability.
**51. Ethical risks?** False accusations, possible bias against non-native English writers in text
detection, and an arms race with generators. We mitigate with calibrated outputs, an explicit
"uncertain" answer, and the recommendation that a human makes the final decision.
**52. Could an attacker fool your system?** Yes: paraphrasing text, adding noise or compression, or
using newer generators. Our robustness experiments quantify some of this; adversarial robustness is
future work.
**53. Future work?** Shift-adaptive conformal methods (weighted/online), newer generators (SDXL,
modern TTS, newer LLMs), learned cross-modal fusion, lip-sync consistency for audio-visual deepfakes,
and a lightweight on-device version.
**54. What would you do with more compute?** Full-size training without subsampling, larger
backbones (RoBERTa-large, AASIST, Xception for video), more frames per video, and more seeds for
confidence intervals.

## H. Quick-fire definitions
55. Overfitting: memorising training data, so test performance drops. → validation-based checkpointing.
56. Precision vs recall: of predicted fakes, how many are fake / of real fakes, how many we caught.
57. Why a sigmoid and not softmax? Binary task with one logit (equivalent to a 2-class softmax).
58. What is a validation set used for here? Checkpoint selection, temperature, conformal thresholds.
59. Why fix a random seed? Reproducibility.
60. What is transfer learning? Starting from weights trained on a big dataset and fine-tuning.
61. What is dropout? Randomly zeroing activations during training to reduce overfitting.
62. What does "bidirectional" mean in BiGRU? Two GRUs, one forward and one backward in time,
outputs concatenated.

## Real-world testing (likely questions after a live demo)

**63. "I typed one sentence and it said Not sure. Why?"**
Text detectors need evidence. We measured it: on answers cut to 10–20 words, accuracy is only 53–68%, close to
a coin flip. Above 40 words it rises to 83–91%, and 98% on full answers. So below 40 words the app refuses to judge
instead of guessing. That is an honest answer, not a bug.

**64. Your first image model missed most Midjourney images. What did you change?**
Testing the app on everyday inputs showed that a model trained on CIFAKE (32×32 images) or on one generator only
(SD1.5) does not transfer: it flagged 28% of Midjourney images (light CNN) or 65 AUC (SD1.5-only ResNet-18).
Training the same ResNet-18 on all 7 GenImage generators at 224 px raised AUC to 94–99% on every generator, at
the same size (45 MB) and ~11 ms per image on 2 CPU threads. Lesson: *diversity of training generators* matters more
than model size.

**65. Will it detect images from the newest generators?**
Not guaranteed. It knows 7 generators. Brand-new ones can fool it, which is exactly the generalisation gap our
report card measures. The fix is periodic retraining with new generators. The conformal "Not sure" answer limits
the damage when inputs look unfamiliar.

**66. Why wav2vec 2.0 in the app instead of the Mel-CNN?**
On ASVspoof's unseen attacks, wav2vec+LR has 2.8% EER vs 10.5% for Mel-CNN, and much better calibration (ECE
0.6% vs 25%). Through the app it wrongly accepts 2% of AI voices vs 7%. The cost is a one-time 380 MB download and
~500 MB of RAM, so laptops with ≤ 4 GB RAM use `start_app_low_ram.bat` (Mel-CNN).

**67. A 13-second recording: does the model hear all of it?**
Yes. The clip is split into up to 8 evenly spaced 4-second windows, each is scored, and the scores are averaged.
Before this change only the first 4 seconds were used.
