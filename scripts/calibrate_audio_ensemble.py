"""Calibrates and evaluates the speech ensemble (mirage/system.py: AUDIO_ENSEMBLE) like every other model:
temperature + conformal thresholds on ASVspoof dev, metrics on eval, robustness (noise, 8 kHz, room echo, laptop mic,
1 s of silence before/after). Writes results/audio/w2v_ens.json.
    python scripts/calibrate_audio_ensemble.py --n-val 1500 --n-test 2000
"""
import argparse
import os
import random
import sys
import tempfile

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mirage.audio_detector import PERTURBATIONS, SR, read_asvspoof, read_full  # noqa: E402
from mirage.common import evaluate_and_save, get_device  # noqa: E402
from mirage.system import load_audio  # noqa: E402


def pick(items, n, seed):
    random.Random(seed).shuffle(items)
    bona = [x for x in items if x[1] == 0][: n // 2]
    spoof = [x for x in items if x[1] == 1][: n // 2]
    return [p for p, _, _ in bona + spoof], np.array([0] * len(bona) + [1] * len(spoof))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="w2v_ens")
    ap.add_argument("--n-val", type=int, default=1500)
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--n-robust", type=int, default=600)
    a = ap.parse_args()
    br = load_audio(a.tag, get_device())
    LA = os.path.join(ROOT, "data", "LA")
    val = pick(read_asvspoof(LA, "dev"), a.n_val, 0)
    test = pick(read_asvspoof(LA, "eval"), a.n_test, 1)
    tmp = tempfile.mkdtemp()
    rng = np.random.default_rng(0)

    def pad(w, i):
        return np.concatenate([rng.standard_normal(SR) * 1e-3, w, rng.standard_normal(SR) * 1e-3])

    conds = {k: PERTURBATIONS[k] for k in ("noise_20dB", "noise_10dB", "resample_8k", "room_echo", "laptop_mic")
             if k in PERTURBATIONS}
    conds["silence_1s"] = pad
    rob_idx = np.r_[np.arange(a.n_robust // 2), len(test[0]) // 2 + np.arange(a.n_robust // 2)]
    perturbed = {}
    for name, fn in conds.items():
        paths = []
        for j, i in enumerate(rob_idx):
            out = os.path.join(tmp, f"{name}_{j}.wav")
            sf.write(out, fn(read_full(test[0][i], False), j).astype(np.float32), SR)
            paths.append(out)
        perturbed[name] = (paths, test[1][rob_idx])
    score = lambda paths: np.array([br(p) for p in paths])  # noqa: E731
    evaluate_and_save("audio", a.tag, score, val, test, perturbations=perturbed,
                      extra_info={"members": "w2v_chan + w2v_trim_chan (mean of temperature-scaled logits)"})


if __name__ == "__main__":
    main()
