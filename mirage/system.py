"""MIRAGE unified inference: one interface over every trained modality detector.

    from mirage.system import Mirage
    m = Mirage()
    report = m.analyze(text="...", image=PIL.Image.open("x.jpg"), audio="clip.wav", video="clip.mp4")

Each branch is a plug-in that turns an input into a single logit. MIRAGE calibrates it with the
branch's temperature, returns P(synthetic) and a three-way verdict (likely authentic / uncertain /
likely synthetic) from class-conditional conformal thresholds fitted on validation data. With several inputs, it also reports a noisy-OR aggregate
P(any synthetic) = 1 - prod_i (1 - p_i). Adding a modality = adding one entry to BRANCHES.
"""
import json
import os

import numpy as np

from .common import ABSTAIN_HIGH, ABSTAIN_LOW, CKPT_DIR, RESULTS_DIR, conformal_verdict, get_device


def verdict(p, conformal=None):
    """Conformal verdict if thresholds were fitted (bounded false-accusation rate), else a fixed band."""
    if conformal:
        return conformal_verdict(p, conformal)
    if p >= ABSTAIN_HIGH:
        return "likely synthetic"
    if p <= ABSTAIN_LOW:
        return "likely authentic"
    return "uncertain"


def combine_verdicts(verdicts):
    """Post-level verdict from the per-branch (conformal) verdicts: synthetic if any item is confidently
    synthetic, authentic only if every item is confidently authentic, otherwise uncertain.
    The combined verdict therefore never contradicts the branches' guarantees."""
    if "likely synthetic" in verdicts:
        return "likely synthetic"
    if verdicts and all(v == "likely authentic" for v in verdicts):
        return "likely authentic"
    return "uncertain"


def _calibration(modality, tag):
    """Temperature and conformal thresholds fitted on the validation set during training."""
    path = os.path.join(RESULTS_DIR, modality, f"{tag}.json")
    if os.path.exists(path):
        with open(path) as f:
            r = json.load(f)
        return r.get("temperature", 1.0), r.get("conformal")
    return 1.0, None


# --------------------------------------------------------------------- branch loaders
class Branch:
    """A loaded detector. Calling it returns one logit (higher = more likely AI-generated).
    Optional extras used by the forensic analyses (mirage/forensics.py):
      embed(x)       -> 1-D feature vector of the input (for the trust check and attribution)
      score_many(xs) -> logits of several inputs (text windows, image regions)
      segments(path) -> [(t_start, t_end, logit, feature)] for audio windows"""

    def __init__(self, score, embed=None, score_many=None, segments=None, kind=""):
        self._score, self.embed, self.score_many, self.segments, self.kind = score, embed, score_many, segments, kind

    def __call__(self, x):
        return self._score(x)


def load_text(tag, device):
    jl = os.path.join(CKPT_DIR, f"text_{tag}.joblib")
    if os.path.exists(jl):  # TF-IDF + LR: a few MB, no PyTorch or Transformers needed
        import joblib

        from .text_detector import clean_text

        vec, clf = joblib.load(jl)
        many = lambda xs: clf.decision_function(vec.transform([clean_text(x) for x in xs]))  # noqa: E731
        return Branch(lambda t: float(many([t])[0]), embed=lambda t: vec.transform([clean_text(t)]),
                      score_many=many, kind="tfidf")
    path = os.path.join(CKPT_DIR, f"text_{tag}")
    if not os.path.isdir(path):
        return None
    from .text_detector import TransformerDetector

    det = TransformerDetector(path, device)
    return Branch(lambda t: float(det.logits([t])[0]), embed=lambda t: det.embed([t])[0],
                  score_many=det.logits, kind="transformer")


def load_image(tag, device):
    path = os.path.join(CKPT_DIR, f"image_{tag}.pt")
    if not os.path.exists(path):
        return None
    import torch

    from .image_detector import build_model, transforms_for

    ck = torch.load(path, map_location="cpu")
    model, _ = build_model(ck["arch"], pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    tf = transforms_for(ck["img_size"], False)
    head = [m for m in model.modules() if isinstance(m, torch.nn.Linear)][-1]
    feats = {}
    head.register_forward_hook(lambda mod, inp, out: feats.__setitem__("x", inp[0].detach()))

    def many(imgs):
        with torch.no_grad():
            x = torch.stack([tf(im.convert("RGB")) for im in imgs]).to(device)
            return model(x).reshape(-1).float().cpu().numpy()

    def embed(img):
        many([img])
        return feats["x"][0].float().cpu().numpy()

    return Branch(lambda im: float(many([im])[0]), embed=embed, score_many=many, kind="cnn")


_W2V = {}
AUDIO_ENSEMBLE = {"w2v_ens": ("w2v_chan", "w2v_trim_chan")}


def load_audio_ensemble(tag, device):
    """Average of the temperature-scaled logits of two speech heads on the same wav2vec model:
    one sees the whole recording (strong on AI voices), one ignores leading/trailing silence
    (does not mistake a real recording's pauses for an AI trace). Timeline/features come from the first."""
    a_tag, b_tag = AUDIO_ENSEMBLE[tag]
    a, b = load_audio(a_tag, device), load_audio(b_tag, device)
    if a is None or b is None:
        return None
    ta, tb = _calibration("audio", a_tag)[0], _calibration("audio", b_tag)[0]

    def score(p):
        return 0.5 * (a(p) / ta + b(p) / tb)

    def segments(p):
        sa, clip = a.segments(p), score(p)
        mean_a = np.mean([s[2] for s in sa]) / ta
        return [(t0, t1, clip + z / ta - mean_a, f) for t0, t1, z, f in sa]

    return Branch(score, embed=a.embed, segments=segments, kind="w2v")


def load_audio(tag, device):
    """Speech branch. Long recordings are cut into up to 8 windows; the clip logit is the mean window logit."""
    import torch

    from .audio_detector import SR, read_full, windows

    if tag in AUDIO_ENSEMBLE:
        return load_audio_ensemble(tag, device)
    jl, pt = os.path.join(CKPT_DIR, f"audio_{tag}.joblib"), os.path.join(CKPT_DIR, f"audio_{tag}.pt")

    def window_times(wav, seconds, n):
        if len(wav) <= int(SR * seconds):
            return [(0.0, len(wav) / SR)]
        starts = np.linspace(0, len(wav) / SR - seconds, n)
        return [(float(a), float(a + seconds)) for a in starts]

    if os.path.exists(jl):  # wav2vec 2.0 features + logistic regression
        if os.environ.get("MIRAGE_AUDIO_LIGHT", "0").lower() in ("1", "true", "yes"):
            return None  # very low-RAM laptops: skip the ~400 MB wav2vec model, use the small Mel-CNN
        import joblib

        from .audio_detector import load_w2v, w2v_embed

        ck = joblib.load(jl)
        try:  # uses the copy downloaded by setup (offline); downloads it once if it is missing
            key = (ck["w2v_name"], str(device))
            if key not in _W2V:  # one shared copy when several speech heads use the same wav2vec model
                try:
                    _W2V[key] = load_w2v(device, ck["w2v_name"], local_only=True)
                except OSError:
                    _W2V[key] = load_w2v(device, ck["w2v_name"])
            w2v = _W2V[key]
        except Exception as e:  # not installed / no internet: let the caller fall back to the Mel-CNN
            print(f"[mirage] audio model '{tag}' unavailable ({type(e).__name__}); using the lighter model")
            return None

        cache = {}

        def segments(wav_path):
            key = (str(wav_path), os.path.getmtime(wav_path), os.path.getsize(wav_path))
            if key not in cache:  # the trust check and attribution reuse the same windows
                wav = read_full(wav_path, ck["trim_silence"])
                ws = windows(wav, ck["seconds"])
                f = w2v_embed(w2v, torch.from_numpy(np.stack(ws)), ck["w2v_layer"], device)
                z = ck["pipe"].decision_function(f)
                cache.clear()
                cache[key] = [(a, b, float(zz), ff)
                              for (a, b), zz, ff in zip(window_times(wav, ck["seconds"], len(ws)), z, f)]
            return cache[key]

        return Branch(lambda p: float(np.mean([s[2] for s in segments(p)])),
                      embed=lambda p: np.mean([s[3] for s in segments(p)], 0), segments=segments, kind="w2v")
    if not os.path.exists(pt):
        return None
    from .audio_detector import build_melcnn

    ck = torch.load(pt, map_location="cpu")
    model = build_melcnn()
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()

    def segments(wav_path):
        wav = read_full(wav_path, ck["trim_silence"])
        ws = windows(wav, ck["seconds"])
        with torch.no_grad():
            z = model(torch.from_numpy(np.stack(ws)).to(device)).reshape(-1).float().cpu().numpy()
        return [(a, b, float(zz), None) for (a, b), zz in zip(window_times(wav, ck["seconds"], len(ws)), z)]

    return Branch(lambda p: float(np.mean([s[2] for s in segments(p)])), segments=segments, kind="melcnn")


def load_video(tag, device):
    path = os.path.join(CKPT_DIR, f"video_{tag}.pt")
    if not os.path.exists(path):
        return None
    import torch
    from PIL import Image

    from .video_detector import build_videonet, extract_frames, frame_transform

    ck = torch.load(path, map_location="cpu")
    model = build_videonet(ck["temporal"], ck["arch"], pretrained=False)
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    tf = frame_transform()

    def run(video_path):
        frames = extract_frames(video_path, ck["frames"], ck["img_size"], ck["face_crop"])
        x = torch.stack([tf(Image.fromarray(f)) for f in frames]).unsqueeze(0).to(device)
        with torch.no_grad():
            return float(model(x)[0])

    return run


# Checkpoint preference per modality: the first one that exists is used.
# LITE mode (weak laptops: CPU only, little RAM) skips the heavy RoBERTa text model.
BRANCHES = {"text": (load_text, ["distilroberta_mage", "tfidf_mage", "roberta", "tfidf"]), "image": (load_image, ["resnet18_genimage_all", "resnet18", "cnn"]),
            "audio": (load_audio, ["w2v_ens", "w2v_chan", "w2v", "melcnn"]), "video": (load_video, ["temporal", "frame"])}
LITE_TAGS = {"text": ["distilroberta_mage", "tfidf_mage", "tfidf"], "image": ["resnet18_genimage_all", "cnn"],
             "audio": ["w2v_ens", "w2v_chan", "w2v", "melcnn"], "video": ["frame", "temporal"]}


MIN_TEXT_WORDS = 40  # below this the text detectors are close to guessing (measured on HC3, see results/text)


def is_lite():
    return os.environ.get("MIRAGE_LITE", "0").lower() in ("1", "true", "yes")


class Mirage:
    def __init__(self, tags=None, device=None, lite=None):
        lite = is_lite() if lite is None else lite
        if lite:
            import torch

            torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        self.device = device or ("cpu" if lite else get_device())
        self.lite, self.branches, self.tags = lite, {}, {}
        for modality, (loader, prefs) in BRANCHES.items():
            order = [tags[modality]] if tags and modality in tags else (LITE_TAGS[modality] if lite else prefs)
            if modality == "text" and os.environ.get("MIRAGE_TEXT_LIGHT", "0").lower() in ("1", "true", "yes"):
                order = [t for t in order if not t.startswith(("roberta", "distilroberta"))]  # 4 GB laptops: TF-IDF only
            for tag in order:
                fn = loader(tag, self.device)
                if fn is not None:
                    self.branches[modality] = (fn, *_calibration(modality, tag))
                    self.tags[modality] = tag
                    break

    def available(self):
        return {m: m in self.branches for m in BRANCHES}

    def analyze(self, **inputs):
        """Keyword args: text=str, image=PIL.Image, audio=path, video=path. Missing ones are skipped."""
        report = {}
        for modality, x in inputs.items():
            if x is None or (isinstance(x, str) and not x.strip()) or modality not in self.branches:
                continue
            fn, t, conf = self.branches[modality]
            p = float(1.0 / (1.0 + np.exp(-fn(x) / t)))
            report[modality] = {"p_synthetic": p, "verdict": verdict(p, conf),
                                "guarantee": f"{1 - conf['alpha']:.0%} conformal" if conf else "fixed band"}
            n_words = len(x.split()) if modality == "text" else None
            if n_words is not None and n_words < MIN_TEXT_WORDS:
                # Measured on HC3: with 10-20 words accuracy is only 53-68%, i.e. close to guessing.
                report[modality]["verdict"] = "uncertain"
                report[modality]["note"] = (f"Too short to judge ({n_words} words). "
                                            f"Paste at least {MIN_TEXT_WORDS} words for a reliable answer.")
        ps = [r["p_synthetic"] for r in report.values()]
        if ps:
            report["aggregate"] = {"p_any_synthetic": 1.0 - float(np.prod([1 - p for p in ps])),
                                   "max_p": max(ps), "verdict": combine_verdicts([r["verdict"] for r in report.values()])}
        return report
