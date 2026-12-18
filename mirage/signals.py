"""Measured forensic signals: the "why" behind a verdict, using only quantities we can actually measure.

Every signal is a number computed from the input (no saliency maps, no generated explanations). Reference ranges
for genuine vs AI-generated content are measured on the datasets by scripts/build_forensic_refs.py and stored in
results/forensics/reference.json; the app shows each value against those ranges and says which side it leans to.
Signals with little separating power on the reference data (AUC < 0.6) are shown as "weak signal".
"""
import json
import os
import re

import numpy as np

from .common import RESULTS_DIR

REF_PATH = os.path.join(RESULTS_DIR, "forensics", "reference.json")

# Words whose frequency rose sharply in LLM-written text (Liang et al., 2024; Kobak et al., 2024).
STOCK_AI_WORDS = ["delve", "delves", "intricate", "pivotal", "realm", "showcasing", "underscore", "underscores",
                  "tapestry", "multifaceted", "meticulous", "meticulously", "commendable", "notably", "furthermore",
                  "moreover", "additionally", "crucial", "comprehensive", "landscape", "foster", "leverage",
                  "navigate", "nuanced", "seamless", "testament", "vibrant", "paramount", "embark", "endeavor"]
_SENT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[A-Za-z']+")


# ----------------------------------------------------------------------------- text
def sentences(text):
    return [s.strip() for s in _SENT.split(text.strip()) if len(_WORD.findall(s)) >= 2]


def text_signals(text):
    words = [w.lower() for w in _WORD.findall(text)]
    sents = sentences(text)
    lens = np.array([len(_WORD.findall(s)) for s in sents]) if sents else np.array([len(words)])
    n = max(len(words), 1)
    win = min(50, n)
    mattr = np.mean([len(set(words[i:i + win])) / win for i in range(0, max(1, n - win + 1), 5)]) if words else 0
    tri = list(zip(words, words[1:], words[2:]))
    rep = (1 - len(set(tri)) / len(tri)) if tri else 0.0
    return {
        "burstiness": float(lens.std() / (lens.mean() + 1e-9)),
        "avg_sentence_len": float(lens.mean()),
        "vocab_variety": float(mattr),
        "repeated_phrases": float(rep),
        "stock_ai_words": float(100 * sum(w in STOCK_AI_WORDS for w in words) / n),
        "punctuation_rate": float(100 * len(re.findall(r"[,;:()\-\"!?]", text)) / n),
    }


# ----------------------------------------------------------------------------- image
AI_TOOL_NAMES = ["midjourney", "dall-e", "dall·e", "dalle", "stable diffusion", "stablediffusion", "firefly", "imagen",
                 "gemini", "comfyui", "automatic1111", "novelai", "leonardo", "ideogram", "flux", "sdxl", "openai"]


def _spectrum(img, size=256):
    g = np.asarray(img.convert("L").resize((size, size)), dtype=np.float64)
    g = g - g.mean()
    mag = np.log(np.abs(np.fft.fftshift(np.fft.fft2(g * np.outer(np.hanning(size), np.hanning(size))))) + 1e-8)
    yy, xx = np.indices((size, size))
    r = np.hypot(yy - size // 2, xx - size // 2).astype(int)
    radial = np.bincount(r.ravel(), mag.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    return mag, r, radial


def image_signals(img, raw_bytes=None):
    """Spectral traces of AI up-sampling + provenance metadata (EXIF camera, AI-tool tags, C2PA, IPTC)."""
    mag, r, radial = _spectrum(img)
    size = mag.shape[0]
    resid = mag - radial[r]
    outer = r > size // 4
    peak = float(np.percentile(resid[outer], 99.9) - np.median(resid[outer]))
    hf = float(np.mean(radial[size // 4: size // 2]) - np.mean(radial[2: size // 8]))
    meta = image_metadata(img, raw_bytes)
    return {"spectral_peaks": peak, "high_freq_energy": hf}, meta


def image_metadata(img, raw_bytes=None):
    out = {"camera": None, "software": None, "ai_tool_tag": None, "c2pa": False, "iptc_ai": False}
    try:
        exif = img.getexif()
        make, model, soft = exif.get(271), exif.get(272), exif.get(305)
        if make or model:
            out["camera"] = " ".join(str(x) for x in (make, model) if x).strip()
        if soft:
            out["software"] = str(soft)
    except Exception:
        pass
    blob = " ".join(f"{k}={v}" for k, v in (img.info or {}).items() if isinstance(v, (str, bytes)))[:20000].lower()
    raw = (raw_bytes or b"")[:4_000_000]
    low = raw.lower()
    for name in AI_TOOL_NAMES:
        if name in blob or name.encode() in low or (out["software"] and name in out["software"].lower()):
            out["ai_tool_tag"] = name
            break
    if "parameters" in (img.info or {}) or "prompt" in (img.info or {}):
        out["ai_tool_tag"] = out["ai_tool_tag"] or "generation parameters (prompt) embedded"
    out["c2pa"] = b"c2pa" in low or b"jumb" in low  # Content Credentials manifest (presence only, not verified)
    out["iptc_ai"] = b"trainedalgorithmicmedia" in low or b"compositesynthetic" in low  # IPTC DigitalSourceType
    return out


# ----------------------------------------------------------------------------- audio
def audio_signals(path):
    import soundfile as sf

    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(1)
    if len(wav) < sr // 2:
        return {}
    frame, hop = int(0.04 * sr), int(0.01 * sr)
    n = 1 + (len(wav) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    fr = wav[idx] * np.hanning(frame)
    energy = 10 * np.log10(np.mean(fr ** 2, 1) + 1e-12)
    voiced = energy > energy.max() - 30
    # pitch by autocorrelation on voiced frames, 70-400 Hz
    lo, hi = int(sr / 400), int(sr / 70)
    f0 = []
    for x in fr[voiced][:: max(1, voiced.sum() // 400)]:
        ac = np.correlate(x, x, "full")[frame - 1:]
        if ac[0] <= 0:
            continue
        seg = ac[lo:hi] / ac[0]
        k = int(np.argmax(seg))
        if seg[k] > 0.4:
            f0.append(sr / (lo + k))
    f0 = np.array(f0)
    semis = 12 * np.log2(f0 / np.median(f0)) if len(f0) > 5 else np.array([0.0])
    spec = np.abs(np.fft.rfft(fr[voiced] if voiced.any() else fr, axis=1)) ** 2
    freqs = np.fft.rfftfreq(frame, 1 / sr)
    total = spec.sum(1) + 1e-12
    hf = float(np.median(spec[:, freqs >= 4000].sum(1) / total)) if sr >= 8000 else 0.0
    flat = float(np.median(np.exp(np.mean(np.log(spec + 1e-12), 1)) / (np.mean(spec, 1) + 1e-12)))
    speech = np.where(voiced)[0]
    span = energy[speech[0]: speech[-1] + 1] if len(speech) else energy
    pause = float(np.mean(span < energy.max() - 35))
    return {"pitch_variation": float(np.std(semis)), "pause_ratio": pause, "high_freq_energy": hf,
            "spectral_flatness": flat}


# ----------------------------------------------------------------------------- reference ranges
LABELS = {
    "burstiness": "Sentence-length variety (burstiness)",
    "avg_sentence_len": "Average sentence length (words)",
    "vocab_variety": "Vocabulary variety (moving type-token ratio)",
    "repeated_phrases": "Repeated 3-word phrases (fraction)",
    "stock_ai_words": "Typical LLM words per 100 words (delve, pivotal, ...)",
    "punctuation_rate": "Punctuation marks per 100 words",
    "spectral_peaks": "Periodic frequency peaks (AI up-sampling trace)",
    "high_freq_energy": "High-frequency energy",
    "pitch_variation": "Pitch (intonation) variation, semitones",
    "pause_ratio": "Share of pauses / breathing gaps",
    "spectral_flatness": "Spectral flatness (noise-likeness)",
    "blink_rate": "Blinks per minute",
    "mouth_motion": "Mouth movement",
}


def load_reference():
    if os.path.exists(REF_PATH):
        with open(REF_PATH) as f:
            return json.load(f)
    return {}


def interpret(modality, values, ref=None):
    """[(label, value, human_range, ai_range, leaning, strength)] for display. leaning: 'AI' | 'human' | 'neutral'."""
    ref = (ref if ref is not None else load_reference()).get(modality, {})
    out = []
    for k, v in values.items():
        r = ref.get(k)
        if not r:
            out.append((LABELS.get(k, k), v, None, None, "neutral", "no reference"))
            continue
        h, a = r["human"], r["ai"]
        zh = abs(v - h["q50"]) / (h["q75"] - h["q25"] + 1e-9)
        za = abs(v - a["q50"]) / (a["q75"] - a["q25"] + 1e-9)
        lean = "AI" if za < 0.7 * zh else ("human" if zh < 0.7 * za else "neutral")
        strength = "weak signal" if r.get("auc", 0.5) < 0.6 else ("strong signal" if r["auc"] >= 0.75 else "moderate")
        out.append((LABELS.get(k, k), v, (h["q25"], h["q75"]), (a["q25"], a["q75"]), lean, strength))
    return out
