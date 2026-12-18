"""Cross-modal consistency checks for a talking video (all offline, CPU).

* Lips vs. voice    - mouth opening over time (MediaPipe face landmarks) correlated with the loudness of the
                      audio track, searched over +-0.5 s. Dubbed / lip-synced / shifted audio gives a low or
                      displaced correlation.
* Blinking          - blinks per minute from the eye aspect ratio (early face-swap deepfakes blinked rarely).
* Same voice        - wav2vec 2.0 embeddings of consecutive audio windows; a sudden drop in similarity suggests a
                      splice or a voice change.
* Transcript check  - Whisper-tiny transcribes the audio; the transcript a user provides (e.g. a caption or a
                      quote) is compared word by word.
Decision thresholds are calibrated on GRID (real talking faces) vs. constructed mismatches by
scripts/build_forensic_refs.py and stored in results/forensics/reference.json.
"""
import difflib
import os

import numpy as np

from .common import CKPT_DIR

FACE_MODEL = os.path.join(CKPT_DIR, "face_landmarker.task")
_LANDMARKER = None
_ASR = None
ASR_MODEL = "openai/whisper-tiny"


def landmarker():
    global _LANDMARKER
    if _LANDMARKER is None:
        from mediapipe.tasks.python import BaseOptions, vision

        opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=FACE_MODEL),
                                            running_mode=vision.RunningMode.IMAGE, num_faces=1,
                                            output_face_blendshapes=True)
        _LANDMARKER = vision.FaceLandmarker.create_from_options(opts)
    return _LANDMARKER


def face_tracks(frames):
    """Per frame: mouth opening (relative to face height) and eye closure (0 open .. 1 closed, MediaPipe's
    eyeBlink blendshapes, more reliable than eyelid landmark distances on small faces); NaN where no face is found."""
    import mediapipe as mp

    mouth, closure, found = [], [], []
    det = landmarker()
    for f in frames:
        res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(f)))
        if not res.face_landmarks:
            mouth.append(np.nan)
            closure.append(np.nan)
            found.append(False)
            continue
        p = np.array([[q.x, q.y] for q in res.face_landmarks[0]])
        face_h = np.linalg.norm(p[10] - p[152]) + 1e-6
        mouth.append(np.linalg.norm(p[13] - p[14]) / face_h)
        if res.face_blendshapes:
            bs = {c.category_name: c.score for c in res.face_blendshapes[0]}
            closure.append((bs.get("eyeBlinkLeft", 0.0) + bs.get("eyeBlinkRight", 0.0)) / 2)
        else:
            closure.append(np.nan)
        found.append(True)
    return np.array(mouth), np.array(closure), np.array(found)


def _fill(x):
    x = np.asarray(x, dtype=float)
    ok = ~np.isnan(x)
    if ok.sum() < 2:
        return np.zeros_like(x)
    return np.interp(np.arange(len(x)), np.where(ok)[0], x[ok])


def _corr_curve(m, e, L):
    c = {}
    for lag in range(-L, L + 1):
        a, b = (m[lag:], e[:len(e) - lag]) if lag >= 0 else (m[:lag], e[-lag:])
        if len(a) < 8:
            continue
        a = (a - a.mean()) / (a.std() + 1e-9)
        b = (b - b.mean()) / (b.std() + 1e-9)
        c[lag] = float(np.mean(a * b))
    return c


def lip_sync(mouth, envelope, fps, max_offset_s=0.85, side_s=0.16):
    """Lip-sync score and estimated audio offset.

    Mouth opening and log-loudness are correlated at every lag. Speech vs. silence alone produces a broad bump
    in that curve for ANY speech audio; genuine synchrony adds a sharp peak at zero lag. The score is the peak's
    prominence (correlation minus the mean of its neighbours +-160 ms) within +-40 ms of zero; the offset is the
    lag where the prominence is largest (negative = the audio comes late). Returns (score, offset_s)."""
    m = _fill(mouth)
    e = np.log(np.asarray(envelope) + 1e-4)
    L, d = int(round(max_offset_s * fps)) + int(round(side_s * fps)), max(1, int(round(side_s * fps)))
    c = _corr_curve(m, e, L)
    prom = {l: c[l] - 0.5 * (c.get(l - d, c[l]) + c.get(l + d, c[l]))
            for l in c if abs(l) <= int(round(max_offset_s * fps))}
    if not prom:
        return 0.0, 0.0
    near = max(prom.get(l, -1.0) for l in (-1, 0, 1))
    return float(near), float(max(prom, key=prom.get) / fps)


def blink_rate(closure, fps, on=0.45, off=0.3):
    """Blinks per minute: eye closure rising above `on` (and reopening below `off` before the next blink)."""
    e = _fill(closure)
    if not len(e):
        return 0.0
    blinks, closed = 0, False
    for v in e:
        if not closed and v > on:
            blinks, closed = blinks + 1, True
        elif closed and v < off:
            closed = False
    return 60.0 * blinks / (len(e) / fps)


def voice_consistency(segments):
    """Lowest cosine similarity between an audio window's wav2vec embedding and the clip average."""
    feats = [s[3] for s in segments if s[3] is not None]
    if len(feats) < 2:
        return None
    f = np.asarray(feats, dtype=np.float32)
    f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-9)
    mean = f.mean(0)
    mean /= np.linalg.norm(mean) + 1e-9
    return float(np.min(f @ mean))


# ----------------------------------------------------------------------------- transcript
def asr():
    """Whisper-tiny (~150 MB, downloaded once). Returns None if transformers / the model are unavailable."""
    global _ASR
    if _ASR is None:
        try:
            from transformers import pipeline
            from transformers.utils import logging as hf_logging

            hf_logging.set_verbosity_error()
            from huggingface_hub import snapshot_download

            try:  # the copy downloaded by setup (offline); downloads it once if it is missing
                path = snapshot_download(ASR_MODEL, local_files_only=True)
            except Exception:
                path = snapshot_download(ASR_MODEL)
            _ASR = pipeline("automatic-speech-recognition", model=path, device=-1)
        except Exception as e:
            print(f"[mirage] speech recognition unavailable ({type(e).__name__})")
            _ASR = False
    return _ASR or None


def transcribe(wav, sr=16000):
    model = asr()
    if model is None:
        return None
    out = model({"raw": np.asarray(wav, dtype=np.float32), "sampling_rate": sr},
                return_timestamps=len(wav) > 30 * sr, generate_kwargs={"language": "en", "task": "transcribe"})
    return out["text"].strip()


NUMBERS = {str(i): w for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}


def _words(s):
    """Lower-case words; digits spelled out and letter+digit tokens split ("G6" -> "g six") so that
    "g six" and "G6" count as the same words."""
    import re

    s = re.sub(r"([a-z])(\d)", r"\1 \2", s.lower())
    out = []
    for w in re.findall(r"[a-z0-9']+", s):
        out += [NUMBERS.get(w, w)] if not w.isdigit() or w in NUMBERS else list(map(NUMBERS.get, w))
    return out


def compare_transcripts(heard, claimed):
    """Word error rate of the claimed transcript vs. what is actually said, and the differing words."""
    a, b = _words(heard), _words(claimed)
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    edits, diffs = 0, []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op != "equal":
            edits += max(i2 - i1, j2 - j1)
            diffs.append((op, " ".join(a[i1:i2]), " ".join(b[j1:j2])))
    return {"wer": edits / max(len(a), 1), "differences": diffs[:12]}
