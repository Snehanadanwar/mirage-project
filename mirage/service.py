"""Analysis service behind the MIRAGE web app (server.py).

Keeps the machine-learning side separate from the presentation side:
  * loads the detectors once, in the background, so the web page opens immediately;
  * runs one analysis at a time (memory-safe on a weak laptop) through the unchanged Forensics pipeline;
  * turns the result into plain JSON for the browser;
  * stores the analysis history and settings as small JSON files on this computer only
    (default folder ~/.mirage, change with MIRAGE_DATA_DIR). Nothing is uploaded anywhere.
"""
import datetime as _dt
import io
import json
import math
import os
import re
import shutil
import tempfile
import threading
import time
import uuid

import numpy as np

from . import report as R
from .names import nice

DATA_DIR = os.environ.get("MIRAGE_DATA_DIR", os.path.join(os.path.expanduser("~"), ".mirage"))
HIST_DIR = os.path.join(DATA_DIR, "history")
SETTINGS_PATH = os.path.join(DATA_DIR, "settings.json")
DEFAULT_SETTINGS = {"save_history": True, "stability": True}
# Public demo (Hugging Face Space): many visitors share one server, so nothing is listed or saved to disk and
# settings are fixed. A result can only be reopened with its random 128-bit id, which only its visitor has.
PUBLIC = bool(os.environ.get("MIRAGE_PUBLIC") or os.environ.get("SPACE_ID"))
ID_RE = re.compile(r"^[0-9a-f]{32}$")  # history ids are uuid4 hex: never a path component chosen by the user

MODALITIES = ["text", "image", "speech", "audio", "video"]
EXTENSIONS = {
    "image": {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"},
    "speech": {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".webm", ".opus"},
    "audio": {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".webm", ".opus"},
    "video": {".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"},
}
SOUNDFILE_OK = {".wav", ".flac", ".mp3", ".ogg"}  # read directly; other audio is converted to WAV with ffmpeg
MAX_TEXT_CHARS = 50_000
SESSION_KEEP = 30  # results kept in memory when history saving is off


class AnalysisError(Exception):
    """A problem with the user's input (shown to the user as a validation message)."""


def jsonable(x):
    """numpy / tuples / NaN -> plain JSON. Per-window embeddings (large, internal) are dropped."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items() if k != "segments"}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if math.isnan(v) or math.isinf(v) else v
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def _now():
    return _dt.datetime.now().astimezone()


class Service:
    def __init__(self):
        self.state, self.error = "loading", None
        self.M = self.F = None
        self.lock = threading.Lock()
        self.session = {}  # id -> record, for results that are not saved to disk
        os.makedirs(HIST_DIR, exist_ok=True)
        self.settings = self._load_settings()

    # ------------------------------------------------------------------ model loading
    def load(self):
        try:
            from .forensics import Forensics
            from .system import Mirage

            self.M = Mirage()
            self.F = Forensics(self.M, stability=self.settings["stability"])
            self.state = "ready"
        except Exception as e:  # shown on the page instead of a silent crash
            self.state, self.error = "error", f"{type(e).__name__}: {e}"

    def load_in_background(self):
        threading.Thread(target=self.load, daemon=True).start()

    def available(self):
        if self.state != "ready":
            return {m: False for m in MODALITIES}
        b = self.M.branches
        return {"text": "text" in b, "image": "image" in b, "speech": "audio" in b, "audio": "audio" in b,
                "video": "image" in b or "audio" in b}

    def models(self):
        if self.state != "ready":
            return {}
        t = self.M.tags
        out = {m: nice(t[m]) for m in ("text", "image") if m in t}
        if "audio" in t:
            out["speech"] = out["audio"] = nice(t["audio"])
        out["video"] = " + ".join(x for x in (
            f"picture: {nice(t['image'])}" if "image" in t else "", f"voice: {nice(t['audio'])}" if "audio" in t else "",
            "lips/voice/transcript cross-checks (MediaPipe, Whisper-tiny)") if x)
        return out

    def status(self):
        from .system import MIN_TEXT_WORDS

        return {"state": self.state, "error": self.error, "lite": bool(self.M and self.M.lite),
                "available": self.available(), "models": self.models(), "settings": self.settings,
                "min_text_words": MIN_TEXT_WORDS, "max_upload_mb": 25, "public": PUBLIC,
                "data_dir": None if PUBLIC else DATA_DIR,
                "history_count": len(self._meta_files())}

    # ------------------------------------------------------------------ settings
    def _load_settings(self):
        s = dict(DEFAULT_SETTINGS)
        try:
            with open(SETTINGS_PATH, encoding="utf-8") as f:
                s.update({k: bool(v) for k, v in json.load(f).items() if k in DEFAULT_SETTINGS})
        except (OSError, ValueError):
            pass
        if PUBLIC:
            s["save_history"] = False
        return s

    def update_settings(self, new):
        if PUBLIC:
            raise PermissionError("Settings are fixed in the public demo.")
        for k, v in new.items():
            if k in DEFAULT_SETTINGS:
                self.settings[k] = bool(v)
        if self.F is not None:
            self.F.stability = self.settings["stability"]
        with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump(self.settings, f)
        return self.settings

    # ------------------------------------------------------------------ analysis
    def analyze(self, modality, text=None, file_path=None, filename=None, transcript=None, ext=None):
        if self.state != "ready":
            raise AnalysisError("The detectors are still loading. Please wait a few seconds and try again.")
        if modality not in MODALITIES:
            raise AnalysisError("Unknown content type.")
        if not self.available().get(modality):
            raise AnalysisError(f"No {modality} detector is installed on this computer.")
        started = time.perf_counter()
        extra, file_info = {}, {}
        with self.lock:  # one analysis at a time keeps memory use predictable on a 4-8 GB laptop
            if modality == "text":
                text = (text or "").strip()
                if not text:
                    raise AnalysisError("Please paste some text first.")
                if len(text) > MAX_TEXT_CHARS:
                    raise AnalysisError(f"Text is too long (max {MAX_TEXT_CHARS:,} characters).")
                res = self.F.analyze(text=text)
                extra["text"] = text
                file_info = {"words": len(text.split()), "characters": len(text)}
            elif modality == "image":
                img, raw = self._open_image(file_path)
                res = self.F.analyze(image=img, image_bytes=raw)
                extra["thumb"] = R.thumbnail(img, size=720)
                file_info = {"width": img.size[0], "height": img.size[1], "format": img.format or ext.lstrip(".")}
            elif modality in ("speech", "audio"):
                res, file_info, extra["waveform"] = self._audio(file_path, ext)
            else:
                res = self.F.analyze(video=file_path, transcript=transcript)
                if "video" not in res["parts"]:
                    raise AnalysisError("Could not read frames from this video. Try an MP4 (H.264) file.")
                v = res["parts"]["video"]
                file_info = {"duration_s": v.get("duration"), "width": (v.get("size") or [None])[0],
                             "height": (v.get("size") or [None, None])[1], "frames_read": v.get("n_frames")}
                if transcript:
                    extra["transcript"] = transcript
        if not res.get("parts"):
            raise AnalysisError("Nothing could be analysed in this input.")
        if file_path:
            file_info["bytes"] = os.path.getsize(file_path)
        rid = uuid.uuid4().hex
        part = next(iter(res["parts"].values()))
        rec = {"id": rid, "created": _now().isoformat(timespec="seconds"), "modality": modality,
               "label": filename or (text[:90] + ("…" if text and len(text) > 90 else "")),
               "filename": filename, "file": jsonable(file_info),
               "duration_ms": round(1000 * (time.perf_counter() - started)),
               "model": self.models().get(modality), "lite": bool(self.M.lite),
               "verdict": res["summary"].get("verdict"), "p": jsonable(part.get("p")),
               "sha256": part.get("sha256"), "result": jsonable(res), **extra}
        report_html = R.render(res, standalone=True, thumb=extra.get("thumb"),
                               models={modality: self.models().get(modality)})
        self._store(rec, report_html)
        return rec

    @staticmethod
    def _open_image(path):
        from PIL import Image, UnidentifiedImageError

        with open(path, "rb") as f:
            raw = f.read()
        try:
            img = Image.open(io.BytesIO(raw))
            img.load()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise AnalysisError("This file is not an image MIRAGE can read (use JPG, PNG or WebP).")
        return img, raw

    def _audio(self, path, ext):
        import soundfile as sf

        from .forensics import sha256_file
        from .media import extract_audio

        wav_path, converted = path, None
        if ext not in SOUNDFILE_OK or not _readable(path):
            converted = extract_audio(path)  # ffmpeg from imageio-ffmpeg: m4a, aac, webm/opus recordings, ...
            if not converted:
                raise AnalysisError("Could not read this audio file. Try WAV, MP3, FLAC or OGG.")
            wav_path = converted
        try:
            wav, sr = sf.read(wav_path, dtype="float32", always_2d=True)
            wav = wav.mean(1)
            if len(wav) < sr * 0.5:
                raise AnalysisError("The recording is shorter than half a second.")
            res = self.F.analyze(audio=wav_path)
            if "audio" in res["parts"]:
                res["parts"]["audio"]["sha256"] = sha256_file(path)  # fingerprint of the file the user gave
            info = {"duration_s": len(wav) / sr, "sample_rate": sr, "converted": bool(converted)}
            return res, info, _peaks(wav, 480)
        finally:
            if converted:
                os.remove(converted)

    # ------------------------------------------------------------------ history
    def _paths(self, rid):
        if not ID_RE.match(rid or ""):
            raise KeyError(rid)
        return (os.path.join(HIST_DIR, f"{rid}.json"), os.path.join(HIST_DIR, f"{rid}.meta.json"),
                os.path.join(HIST_DIR, f"{rid}.html"))

    def _store(self, rec, html):
        if self.settings["save_history"] and not PUBLIC:
            full, meta, rep = self._paths(rec["id"])
            with open(full, "w", encoding="utf-8") as f:
                json.dump(rec, f)
            with open(meta, "w", encoding="utf-8") as f:
                json.dump(_meta(rec), f)
            with open(rep, "w", encoding="utf-8") as f:
                f.write(html)
            rec["saved"] = True
        else:
            rec["saved"] = False
            self.session[rec["id"]] = (rec, html)
            while len(self.session) > SESSION_KEEP:
                self.session.pop(next(iter(self.session)))

    def _meta_files(self):
        try:
            return [f for f in os.listdir(HIST_DIR) if f.endswith(".meta.json")]
        except OSError:
            return []

    def history(self):
        if PUBLIC:
            return []
        items = []
        for f in self._meta_files():
            try:
                with open(os.path.join(HIST_DIR, f), encoding="utf-8") as fh:
                    items.append(json.load(fh))
            except (OSError, ValueError):
                continue
        items.sort(key=lambda m: m.get("created", ""), reverse=True)
        return items

    def get(self, rid):
        if rid in self.session:
            return self.session[rid][0]
        full, _, _ = self._paths(rid)
        try:
            with open(full, encoding="utf-8") as f:
                rec = json.load(f)
        except OSError:
            raise KeyError(rid)
        rec["saved"] = True
        return rec

    def report(self, rid):
        if rid in self.session:
            return self.session[rid][1]
        _, _, rep = self._paths(rid)
        try:
            with open(rep, encoding="utf-8") as f:
                return f.read()
        except OSError:
            raise KeyError(rid)

    def delete(self, rid):
        self.session.pop(rid, None)
        found = False
        for p in self._paths(rid):
            if os.path.exists(p):
                os.remove(p)
                found = True
        return found

    def clear(self):
        if PUBLIC:
            raise PermissionError("Not available in the public demo.")
        n = len(self._meta_files())
        shutil.rmtree(HIST_DIR, ignore_errors=True)
        os.makedirs(HIST_DIR, exist_ok=True)
        self.session.clear()
        return n

    def stats(self):
        h = self.history()
        by_mod = {m: 0 for m in MODALITIES}
        by_verdict = {"likely synthetic": 0, "likely authentic": 0, "uncertain": 0}
        for m in h:
            by_mod[m["modality"]] = by_mod.get(m["modality"], 0) + 1
            if m.get("verdict") in by_verdict:
                by_verdict[m["verdict"]] += 1
        return {"total": len(h), "by_modality": by_mod, "by_verdict": by_verdict, "recent": h[:5],
                "saving": self.settings["save_history"]}


def _readable(path):
    import soundfile as sf

    try:
        sf.info(path)
        return True
    except Exception:
        return False


def _peaks(wav, n):
    """Peak amplitude in n equal slices, for drawing the waveform (works for history views without the file)."""
    if len(wav) == 0:
        return []
    edges = np.linspace(0, len(wav), n + 1).astype(int)
    p = np.array([np.abs(wav[a:b]).max() if b > a else 0.0 for a, b in zip(edges[:-1], edges[1:])])
    p = p / (p.max() + 1e-9)
    return [round(float(x), 3) for x in p]


def _meta(rec):
    keys = ("id", "created", "modality", "label", "filename", "file", "duration_ms", "model", "verdict", "p")
    m = {k: rec.get(k) for k in keys}
    s = rec["result"].get("summary", {})
    m["authenticity"] = s.get("authenticity")
    v = rec["result"]["parts"].get("video")
    if v:
        m["video_type"] = v.get("type")
    return m


def save_upload(stream, ext, limit_bytes):
    """Copy an upload to a private temp file (name chosen by us, never by the user); refuse files over the limit."""
    fd, path = tempfile.mkstemp(suffix=ext, prefix="mirage_up_")
    size = 0
    try:
        with os.fdopen(fd, "wb") as out:
            while True:
                chunk = stream.read(1 << 20)
                if not chunk:
                    break
                size += len(chunk)
                if size > limit_bytes:
                    raise AnalysisError(f"File is larger than {limit_bytes // (1 << 20)} MB.")
                out.write(chunk)
        if size == 0:
            raise AnalysisError("The file is empty.")
        return path
    except Exception:
        os.remove(path)
        raise
