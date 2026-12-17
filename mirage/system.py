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
# Each loader returns a function input -> logit, or None if no checkpoint exists.
def load_text(tag, device):
    if tag == "tfidf":  # lightweight: a few MB, no PyTorch or Transformers needed
        path = os.path.join(CKPT_DIR, "text_tfidf.joblib")
        if not os.path.exists(path):
            return None
        import joblib

        from .text_detector import clean_text

        vec, clf = joblib.load(path)
        return lambda text: float(clf.decision_function(vec.transform([clean_text(text)]))[0])
    path = os.path.join(CKPT_DIR, f"text_{tag}")
    if not os.path.isdir(path):
        return None
    from .text_detector import TransformerDetector

    det = TransformerDetector(path, device)
    return lambda text: float(det.logits([text])[0])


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

    def run(img):
        with torch.no_grad():
            return float(model(tf(img.convert("RGB")).unsqueeze(0).to(device)).reshape(-1)[0])

    return run


def load_audio(tag, device):
    path = os.path.join(CKPT_DIR, f"audio_{tag}.pt")
    if not os.path.exists(path):
        return None
    import torch

    from .audio_detector import build_melcnn
    from .audio_detector import load_audio as read_wav

    ck = torch.load(path, map_location="cpu")
    model = build_melcnn()
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()

    def run(wav_path):
        wav = read_wav(wav_path, ck["seconds"], ck["trim_silence"], False)
        with torch.no_grad():
            return float(model(torch.from_numpy(wav).unsqueeze(0).to(device))[0])

    return run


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
BRANCHES = {"text": (load_text, ["roberta", "tfidf"]), "image": (load_image, ["resnet18", "cnn"]),
            "audio": (load_audio, ["melcnn"]), "video": (load_video, ["temporal", "frame"])}
LITE_TAGS = {"text": ["tfidf"], "image": ["cnn", "resnet18"], "audio": ["melcnn"], "video": ["frame", "temporal"]}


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
        ps = [r["p_synthetic"] for r in report.values()]
        if ps:
            report["aggregate"] = {"p_any_synthetic": 1.0 - float(np.prod([1 - p for p in ps])),
                                   "max_p": max(ps), "verdict": combine_verdicts([r["verdict"] for r in report.values()])}
        return report
