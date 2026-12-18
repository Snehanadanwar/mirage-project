"""MIRAGE forensic analysis: what happens AFTER the detector's probability.

For every input MIRAGE reports
  1. verdict        - calibrated P(AI) + 95% conformal three-way verdict (mirage/system.py)
  2. trust check    - is the input familiar to the detector, and is the verdict stable? (mirage/trust.py)
  3. attribution    - which generator family probably made it, or "unknown / newer tool"
  4. localisation   - which sentences / image regions / seconds / frames look AI-generated
  5. measured signals - the "why", as measured quantities against human and AI reference ranges (mirage/signals.py)
and, for a talking video,
  6. cross-modal consistency - picture vs. voice vs. lip movement vs. transcript (mirage/consistency.py)
  7. deepfake type  - e.g. "real footage with an AI voice"
Everything is combined into an authenticity report (mirage/report.py).
"""
import hashlib
import os

import numpy as np

from . import signals as S
from . import trust as T
from .common import CKPT_DIR
from .system import MIN_TEXT_WORDS, combine_verdicts, verdict

MIN_VIDEO_SIDE = 480  # below this the photo detector is not used for video frames (see build_forensics.py video part)
ATTRIB_MIN_PROB = 0.4  # below this the top attribution is reported as "unknown / newer tool"
# Familiarity may withhold a verdict only where it was measured not to backfire. For speech it flagged 99-100% of
# genuine clips with room echo, a laptop microphone or 10 dB noise (build_forensics.py audio part), i.e. every real
# laptop recording, so for speech it is reported as information only and the stability check does the gating.
FAMILIARITY_GATES = {"text": True, "image": True, "audio": False}
AUDIO_ATTACKS = {
    "A01": "neural text-to-speech (WaveNet vocoder)", "A02": "neural text-to-speech (WORLD vocoder)",
    "A03": "text-to-speech (WORLD vocoder)", "A04": "unit-selection text-to-speech (waveform concatenation)",
    "A05": "voice conversion (VAE, WORLD vocoder)", "A06": "voice conversion (spectral filtering)"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _sig(z, t):
    return float(1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float) / t))) if np.ndim(z) == 0 else \
        1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float) / t))


class Forensics:
    def __init__(self, mirage, stability=True):
        self.M, self.stability = mirage, stability
        self.fam = {m: T.Familiarity(m, tag) for m, tag in mirage.tags.items()}
        self.attrib = {}
        import joblib

        for m in ("text", "image", "audio"):
            tag = mirage.tags.get(m)
            for name in ([f"{m}_attrib_{tag}.joblib"] if tag else []) + [f"{m}_attrib.joblib"]:
                p = os.path.join(CKPT_DIR, name)
                if os.path.exists(p):
                    self.attrib[m] = joblib.load(p)
                    break
        self.ref = S.load_reference()

    # ------------------------------------------------------------------ shared pieces
    def _branch(self, m):
        fn, t, conf = self.M.branches[m]
        return fn, t, conf

    def _decide(self, m, x, embed_input=None):
        """Verdict + trust check for one input of modality m."""
        fn, t, conf = self._branch(m)
        z = fn(x)
        p = _sig(z, t)
        v = verdict(p, conf)
        out = {"p": p, "verdict": v, "base_verdict": v, "trust": {"familiar": None, "stable": None, "reasons": []}}
        fam = self.fam.get(m)
        if fam is not None and fam.ok and getattr(fn, "embed", None) is not None:
            ok, d, pct = fam(fn.embed(embed_input if embed_input is not None else x))
            out["trust"].update(familiar=bool(ok), familiarity_pct=pct)
            if not FAMILIARITY_GATES.get(m, True):
                out["trust"]["familiarity_info_only"] = True
            elif not ok:
                out["trust"]["reasons"].append(
                    f"Unfamiliar input: less similar to the training data than {pct:.0f}% of normal inputs")
        return out, fn, t, conf

    def _stability(self, out, m, variants, fn, t, conf, base=None):
        if not self.stability or not variants:
            return
        base = base or out["base_verdict"]
        flips, ps = [], []
        for name, xv in variants.items():
            pv = _sig(fn(xv), t)
            ps.append(pv)
            if verdict(pv, conf) != base:
                flips.append(name)
        out["trust"]["stable"] = not flips
        out["trust"]["variant_p"] = {n: float(p) for n, p in zip(variants, ps)}
        if flips:
            out["trust"]["reasons"].append("Verdict changes when the input is " + ", ".join(flips))

    @staticmethod
    def _apply_trust(out):
        tr = out["trust"]
        tr["level"] = "low" if tr["reasons"] else ("high" if tr["familiar"] or tr["stable"] else "unknown")
        if tr["reasons"] and out["verdict"] != "uncertain":
            out["verdict"] = "uncertain"  # a confident verdict that fails the trust check is withheld

    def _attribution(self, m, emb_or_text, out):
        a = self.attrib.get(m)
        if a is None or out["p"] < 0.5:
            return
        if m == "text":
            vec, clf = a
            proba = clf.predict_proba(vec.transform([emb_or_text]))[0]
            classes = list(clf.classes_)
        else:
            clf, classes = a["clf"], a["classes"]
            proba = clf.predict_proba(np.asarray(emb_or_text, dtype=np.float32).reshape(1, -1))[0]
        order = np.argsort(proba)[::-1][:3]
        top = [(classes[i], float(proba[i])) for i in order]
        names = a.get("names", {}) if isinstance(a, dict) else {}
        top = [(names.get(c, c), pr) for c, pr in top]
        unfamiliar = out["trust"].get("familiar") is False and FAMILIARITY_GATES.get(m, True)
        known = top[0][1] >= ATTRIB_MIN_PROB and not unfamiliar
        out["attribution"] = {"top": top, "best": top[0][0] if known else "unknown / newer tool",
                              "known_classes": [names.get(c, c) for c in classes]}

    # ------------------------------------------------------------------ text
    def text(self, text):
        if "text" not in self.M.branches or not text or not text.strip():
            return None
        n_words = len(text.split())
        out, fn, t, conf = self._decide("text", text)
        out["n_words"] = n_words
        if n_words < MIN_TEXT_WORDS:
            out["verdict"] = "uncertain"
            out["trust"]["reasons"].append(f"Too short to judge ({n_words} words; at least {MIN_TEXT_WORDS} needed)")
        else:
            self._stability(out, "text", T.text_variants(text), fn, t, conf)
        self._apply_trust(out)
        self._attribution("text", text, out)
        # localisation: windows of 3 sentences, each sentence gets the mean P(AI) of the windows covering it
        sents = S.sentences(text)
        if len(sents) >= 3 and getattr(fn, "score_many", None) is not None:
            wins = [(i, i + 3) for i in range(len(sents) - 2)]
            z = fn.score_many([" ".join(sents[a:b]) for a, b in wins])
            ps = _sig(np.asarray(z), t)
            per = [float(np.mean([ps[k] for k, (a, b) in enumerate(wins) if a <= i < b])) for i in range(len(sents))]
            out["localisation"] = [{"sentence": s, "p": p} for s, p in zip(sents, per)]
        out["signals"] = S.interpret("text", S.text_signals(text), self.ref)
        return out

    # ------------------------------------------------------------------ image
    def image(self, img, raw_bytes=None):
        if "image" not in self.M.branches or img is None:
            return None
        img = img.convert("RGB")
        out, fn, t, conf = self._decide("image", img)
        self._stability(out, "image", T.image_variants(img), fn, t, conf)
        self._apply_trust(out)
        if getattr(fn, "embed", None) is not None:
            self._attribution("image", fn.embed(img), out)
        w, h = img.size
        crops, boxes = [], []
        for r in range(3):
            for c in range(3):
                box = (c * w // 3, r * h // 3, (c + 1) * w // 3, (r + 1) * h // 3)
                crops.append(img.crop(box))
                boxes.append(box)
        if getattr(fn, "score_many", None) is not None and min(w, h) >= 96:
            # Each region is zoomed in for the detector, which raises every region's score, so regions are shown
            # relative to each other: rel = P(AI) of (region logit - median region logit). 50% = typical region.
            z = np.asarray(fn.score_many(crops))
            rel = _sig(z - np.median(z), t)
            out["localisation"] = [{"box": b, "p": float(r), "p_zoomed": float(_sig(zz, t))}
                                   for b, r, zz in zip(boxes, rel, z)]
            gap = float(z.max() - np.median(z))
            thr = self.ref.get("image", {}).get("region_gap_threshold")
            names = ["top-left", "top-centre", "top-right", "middle-left", "centre", "middle-right",
                     "bottom-left", "bottom-centre", "bottom-right"]
            # a "local edit" flag from the gap was tested and is no better than chance (AUC 0.51), so none is raised
            out["local_edit"] = {"gap": gap, "threshold": thr, "region": names[int(np.argmax(z))], "flag": False}
        vals, meta = S.image_signals(img, raw_bytes)
        out["signals"] = S.interpret("image", vals, self.ref)
        out["metadata"] = meta
        out["provenance"] = provenance_findings(meta)
        if raw_bytes:
            out["sha256"] = sha256_bytes(raw_bytes)
        return out

    # ------------------------------------------------------------------ audio
    def audio(self, path):
        if "audio" not in self.M.branches or not path:
            return None
        out, fn, t, conf = self._decide("audio", path)
        variants = T.audio_variants(path) if self.stability else {}
        ref = variants.pop("_reference", None)
        try:
            base = verdict(_sig(fn(ref), t), conf) if ref else None
            self._stability(out, "audio", variants, fn, t, conf, base)
        finally:
            for p in list(variants.values()) + ([ref] if ref else []):
                os.remove(p)
        self._apply_trust(out)
        segs = fn.segments(path) if getattr(fn, "segments", None) is not None else []
        if segs and segs[0][3] is not None:
            self._attribution("audio", np.mean([s[3] for s in segs], 0), out)
        out["localisation"] = [{"start": a, "end": b, "p": _sig(z, t)} for a, b, z, _ in segs]
        out["segments"] = segs
        out["signals"] = S.interpret("audio", S.audio_signals(path), self.ref)
        out["sha256"] = sha256_file(path)
        return out

    # ------------------------------------------------------------------ video
    def video(self, path, transcript=None, max_seconds=20.0):
        """Picture (frames through the image detector), voice (audio track through the speech detector),
        and their consistency (lips vs. voice, blinking, same voice throughout, transcript)."""
        import soundfile as sf
        from PIL import Image

        from . import consistency as C
        from .media import audio_envelope, extract_audio, read_frames

        size = {}
        lite = getattr(self.M, "lite", False)  # weak laptops: smaller frames (~200 MB for 20 s instead of ~450 MB)
        frames, times, duration = read_frames(path, fps=25.0, max_seconds=max_seconds,
                                              max_side=480 if lite else 640, info=size)
        if not frames:
            return None
        fps = float(1.0 / np.median(np.diff(times))) if len(times) > 1 else 10.0
        res = {"duration": duration, "sha256": sha256_file(path), "n_frames": len(frames), "fps": fps,
               "size": [size.get("width"), size.get("height")]}
        # picture: 12 evenly spaced frames through the image detector
        if "image" in self.M.branches:
            fn, t, conf = self._branch("image")
            pick = np.linspace(0, len(frames) - 1, min(12, len(frames))).astype(int)
            zs = fn.score_many([Image.fromarray(frames[i]) for i in pick])
            ps = _sig(np.asarray(zs), t)
            p_pic = float(np.median(ps))
            res["picture"] = {"p": p_pic, "verdict": verdict(p_pic, conf), "trust": {"reasons": []},
                              "timeline": [{"t": float(times[i]), "p": float(p)} for i, p in zip(pick, ps)]}
            fam = self.fam.get("image")
            if fam is not None and fam.ok and getattr(fn, "embed", None) is not None:
                ok = [fam(fn.embed(Image.fromarray(frames[i])))[0] for i in pick]
                res["picture"]["trust"]["familiar_frames"] = float(np.mean(ok))
                if np.mean(ok) < 0.5:
                    res["picture"]["trust"]["reasons"].append(
                        "The video frames look unlike the photos the image detector was trained on "
                        "(e.g. low resolution or strong video compression)")
            if min(size.get("width", 0), size.get("height", 0)) < MIN_VIDEO_SIDE:
                res["picture"]["trust"]["reasons"].append(
                    f"Low-resolution video ({size.get('width')}x{size.get('height')}): the photo detector is not "
                    f"reliable on small, compressed video frames (it flags genuine low-resolution footage)")
            if res["picture"]["trust"]["reasons"] and res["picture"]["verdict"] != "uncertain":
                res["picture"]["verdict"] = "uncertain"
        if "video" in self.M.branches:  # trained face-manipulation model (needs FaceForensics++)
            fnv, tv, confv = self._branch("video")
            pv = _sig(fnv(path), tv)
            res["face_swap"] = {"p": pv, "verdict": verdict(pv, confv)}
        # voice: the audio track through the speech branch
        wav_path = extract_audio(path)
        wav = None
        if wav_path:
            try:
                res["voice"] = self.audio(wav_path)
                wav, sr = sf.read(wav_path, dtype="float32")
                if res["voice"] is not None:
                    res["voice"].pop("sha256", None)
            finally:
                os.remove(wav_path)
        # consistency
        cons = {}
        try:
            mouth, ear, found = C.face_tracks(frames)
            cons["face_found"] = float(np.mean(found))
            if found.mean() > 0.5:
                cons["blink_rate"] = C.blink_rate(ear, fps)
                cons["seconds"] = float(len(frames) / fps)
                cons["mouth_motion"] = float(np.nanstd(mouth))
                if wav is not None:
                    score, offset = C.lip_sync(mouth, audio_envelope(wav, 16000, times, win=0.06), fps)
                    cons["lip_sync"] = {"score": score, "offset_s": offset}
        except Exception as e:  # MediaPipe missing or failed: skip the face checks
            cons["face_error"] = type(e).__name__
        if res.get("voice") and res["voice"].get("segments"):
            cons["voice_similarity"] = C.voice_consistency(res["voice"]["segments"])
        if wav is not None and transcript and transcript.strip():
            heard = C.transcribe(wav)
            if heard is not None:
                cons["transcript"] = dict(C.compare_transcripts(heard, transcript), heard=heard)
        res["consistency"] = judge_consistency(cons, self.ref.get("video", {}))
        res["type"], res["verdict"], res["p"] = deepfake_type(res)
        return res

    # ------------------------------------------------------------------ everything
    def analyze(self, text=None, image=None, image_bytes=None, audio=None, video=None, transcript=None):
        parts = {"text": self.text(text) if text else None,
                 "image": self.image(image, image_bytes) if image is not None else None,
                 "audio": self.audio(audio) if audio else None,
                 "video": self.video(video, transcript) if video else None}
        parts = {k: v for k, v in parts.items() if v}
        return {"parts": parts, "summary": summarize(parts)}


# ----------------------------------------------------------------------------- helpers
def provenance_findings(meta):
    f = []
    if meta.get("ai_tool_tag"):
        f.append(("AI", f"Metadata names an AI tool: {meta['ai_tool_tag']}"))
    if meta.get("iptc_ai"):
        f.append(("AI", "IPTC 'digital source type' says the image was made by a generative model"))
    if meta.get("c2pa"):
        f.append(("info", "Content Credentials (C2PA) manifest present: verify its signature at contentcredentials.org"))
    if meta.get("camera"):
        f.append(("human", f"Camera metadata present: {meta['camera']} (can be copied or faked)"))
    if not f:
        f.append(("info", "No provenance metadata (normal for screenshots and images from social media)"))
    return f


def judge_consistency(c, ref):
    """Turn raw consistency measurements into findings [(status, text)] with calibrated thresholds."""
    th = {"lip": ref.get("lip_sync_threshold", 0.11),
          "voice_sim": ref.get("voice_sim_threshold", 0.80), "blink_low": 2.0, "wer": ref.get("wer_threshold", 0.5)}
    findings = []
    if c.get("face_found", 0) <= 0.5:
        findings.append(("info", "No face visible in most frames: lip-sync and blink checks skipped"))
    ls = c.get("lip_sync")
    if ls:
        ok = ls["score"] >= th["lip"]
        off = ls["offset_s"]
        where = "" if ok or abs(off) < 0.06 else f"; the voice seems {abs(off) * 1000:.0f} ms " + \
            ("late" if off < 0 else "early")
        findings.append(("ok" if ok else "warn",
                         f"Lips vs. voice: sync score {ls['score']:.2f} (threshold {th['lip']:.2f}) "
                         + ("(in sync)" if ok else "(out of sync: possible dubbing, lip-sync deepfake or audio from "
                                                   f"another recording{where})")))
        c["lip_sync_ok"] = ok
    if "blink_rate" in c:  # people blink far less while reading or speaking, so only long clips are judged
        long_clip = c.get("seconds", 0) >= 20
        low = long_clip and c["blink_rate"] < th["blink_low"]
        findings.append(("warn" if low else "info", f"Blinking: {c['blink_rate']:.0f} per minute over "
                         f"{c.get('seconds', 0):.0f} s" + (" (unusually low for a 20+ s clip)" if low else
                                                          "" if long_clip else " (too short to judge blinking)")))
    vs = c.get("voice_similarity")
    if vs is not None:
        ok = vs >= th["voice_sim"]
        findings.append(("ok" if ok else "warn", f"Same voice throughout: lowest similarity {vs:.2f} "
                         + ("(consistent)" if ok else "(voice changes: possible splice)")))
        c["voice_ok"] = ok
    tr = c.get("transcript")
    if tr:
        ok = tr["wer"] <= th["wer"]
        findings.append(("ok" if ok else "warn", f"Transcript vs. speech: {100 * tr['wer']:.0f}% of words differ"
                         + ("" if ok else " (the provided transcript does not match what is said)")))
        c["transcript_ok"] = ok
    c["findings"] = findings
    return c


def deepfake_type(v):
    pic = v.get("picture", {}).get("verdict")
    voi = (v.get("voice") or {}).get("verdict")
    fs = v.get("face_swap", {}).get("verdict")
    c = v.get("consistency", {})
    pic_ai = pic == "likely synthetic" or fs == "likely synthetic"
    voi_ai = voi == "likely synthetic"
    mismatch = c.get("lip_sync_ok") is False or c.get("voice_ok") is False or c.get("transcript_ok") is False
    if pic_ai and voi_ai:
        typ = "Fully AI-generated: picture and voice"
    elif pic_ai:
        typ = "AI-generated or manipulated picture with a genuine-sounding voice"
    elif voi_ai:
        typ = "Real-looking footage with an AI-generated / cloned voice (voice-over deepfake)"
    elif mismatch:
        typ = "Picture and voice look genuine, but they do not match each other (dubbing, lip-sync edit or spliced audio)"
    elif pic == "likely authentic" and voi in ("likely authentic", None):
        typ = "No manipulation found"
    else:
        typ = "Inconclusive"
    verds = [x for x in (pic, voi, fs) if x]
    vd = combine_verdicts(verds) if verds else "uncertain"
    if mismatch and vd == "likely authentic":
        vd = "uncertain"
    pic_p = None if (v.get("picture", {}).get("trust") or {}).get("reasons") else v.get("picture", {}).get("p")
    ps = [x for x in (pic_p, (v.get("voice") or {}).get("p"), v.get("face_swap", {}).get("p")) if x is not None]
    return typ, vd, float(1 - np.prod([1 - p for p in ps])) if ps else 0.5


def summarize(parts):
    """Authenticity score, most suspicious component, confidence."""
    if not parts:
        return {}
    comp = {}
    for m, r in parts.items():
        comp[m] = r["p"]
        if m == "video":
            for sub in ("picture", "voice"):
                if r.get(sub) and not (r[sub].get("trust") or {}).get("reasons"):  # withheld scores are not counted
                    comp[f"video {sub}"] = r[sub]["p"]
    p_any = 1.0 - float(np.prod([1 - parts[m]["p"] for m in parts]))
    verds = [parts[m]["verdict"] for m in parts]
    worst = max(comp, key=comp.get)
    low_trust = [m for m, r in parts.items() if r.get("trust", {}).get("level") == "low"]
    return {"p_any_ai": p_any, "authenticity": 100 * (1 - p_any), "verdict": combine_verdicts(verds),
            "most_suspicious": worst, "most_suspicious_p": comp[worst], "components": comp,
            "low_trust": low_trust}
