"""Trust check: can this particular verdict be trusted?

Two per-input tests, both cheap enough for a CPU laptop:
1. Familiarity: is the input similar to the data the detector was trained on? We keep a reference bank of
   training-set feature vectors and measure the mean cosine distance to the k nearest neighbours. The threshold is
   the 95th percentile of that distance on held-out in-distribution data, so about 5% of familiar inputs are flagged.
2. Stability: does the verdict survive small, meaning-preserving changes (re-compression, resizing, light noise,
   a few typos)? A verdict that flips under such changes is fragile.
If either fails, MIRAGE reports "Not sure" with the reason instead of a confident verdict.
"""
import os

import numpy as np

from .common import CKPT_DIR

K = 10


def bank_path(modality, tag):
    return os.path.join(CKPT_DIR, f"trust_{modality}_{tag}.npz")


def _knn_distance(bank, emb, sparse):
    if sparse:
        sims = (bank @ emb.T).toarray().ravel()
    else:
        e = np.asarray(emb, dtype=np.float32).ravel()
        e = e / (np.linalg.norm(e) + 1e-9)
        sims = bank @ e
    k = min(K, len(sims))
    return float(1.0 - np.mean(np.partition(sims, -k)[-k:]))


def build_bank(embeddings, val_embeddings, sparse=False, n_max=3000, seed=0):
    """Reference bank + threshold (95th percentile of held-out distances). Returns a dict for save_bank()."""
    rng = np.random.default_rng(seed)
    if sparse:
        import scipy.sparse as sp

        bank = sp.vstack(embeddings).tocsr() if isinstance(embeddings, list) else embeddings.tocsr()
        if bank.shape[0] > n_max:
            bank = bank[rng.choice(bank.shape[0], n_max, replace=False)]
        vals = [_knn_distance(bank, v, True) for v in val_embeddings]
    else:
        bank = np.asarray(embeddings, dtype=np.float32)
        if len(bank) > n_max:
            bank = bank[rng.choice(len(bank), n_max, replace=False)]
        bank = bank / (np.linalg.norm(bank, axis=1, keepdims=True) + 1e-9)
        vals = [_knn_distance(bank, v, False) for v in val_embeddings]
    vals = np.sort(np.array(vals))
    return {"bank": bank, "threshold": float(np.percentile(vals, 95)), "val": vals, "sparse": sparse}


def save_bank(b, modality, tag):
    path = bank_path(modality, tag)
    if b["sparse"]:
        import scipy.sparse as sp

        sp.save_npz(path.replace(".npz", "_bank.npz"), b["bank"])
        np.savez_compressed(path, threshold=b["threshold"], val=b["val"], sparse=True)
    else:
        np.savez_compressed(path, bank=b["bank"].astype(np.float16), threshold=b["threshold"], val=b["val"],
                            sparse=False)
    return path


class Familiarity:
    def __init__(self, modality, tag):
        path = bank_path(modality, tag)
        self.ok = os.path.exists(path)
        if not self.ok:
            return
        z = np.load(path)
        self.threshold, self.val, self.sparse = float(z["threshold"]), z["val"], bool(z["sparse"])
        if self.sparse:
            import scipy.sparse as sp

            self.bank = sp.load_npz(path.replace(".npz", "_bank.npz")).tocsr()
        else:
            self.bank = z["bank"].astype(np.float32)

    def __call__(self, emb):
        """(familiar?, distance, percentile among in-distribution inputs)."""
        d = _knn_distance(self.bank, emb, self.sparse)
        pct = float(100 * np.searchsorted(self.val, d) / max(len(self.val), 1))
        return d <= self.threshold, d, pct


# ----------------------------------------------------------------------------- stability perturbations
def image_variants(img):
    import io

    from PIL import Image

    out = {}
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=60)
    out["re-saved as JPEG (quality 60)"] = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    w, h = img.size
    out["downscaled to 50%"] = img.resize((max(1, w // 2), max(1, h // 2))).resize((w, h))
    out["cropped 10% border"] = img.crop((w // 20, h // 20, w - w // 20, h - h // 20))
    out["mirrored"] = img.transpose(Image.FLIP_LEFT_RIGHT)
    return out


def audio_variants(path):
    import tempfile

    import soundfile as sf

    from .audio_detector import SR, add_noise, read_full, room_echo

    full = read_full(path, False)
    wav = full[: 12 * SR]  # the stability check uses the first 12 s (keeps it fast on a weak CPU)
    out = {}
    if len(full) > len(wav):  # longer clip: the unchanged first 12 s are the reference for the comparison
        fd, p = tempfile.mkstemp(suffix=".wav", prefix="mirage_var_")
        os.close(fd)
        sf.write(p, wav, SR)
        out["_reference"] = p
    for name, w in (("light background noise (30 dB)", add_noise(wav, 30, 1)),
                    ("light room echo", room_echo(wav, 2, 0.25)),
                    ("quieter (-6 dB)", (wav * 0.5).astype(np.float32))):
        fd, p = tempfile.mkstemp(suffix=".wav", prefix="mirage_var_")
        os.close(fd)
        sf.write(p, w, SR)
        out[name] = p
    return out


def text_variants(text):
    from .signals import sentences
    from .text_detector import perturb_text

    out = {"a few typos (3%)": perturb_text(text, 0.03, 1), "all lower-case": text.lower()}
    s = sentences(text)
    if len(s) >= 4:
        out["first sentence removed"] = " ".join(s[1:])
    return out
