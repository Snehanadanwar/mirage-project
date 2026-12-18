"""Shared test fixtures. All tests run offline on small synthetic data (no datasets, no GPU needed).

The environment variables below are set BEFORE mirage is imported, so every test writes results and
checkpoints into a temporary folder and never touches the real results/ or checkpoints/.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest

TMP = tempfile.mkdtemp(prefix="mirage_tests_")
os.environ["MIRAGE_RESULTS"] = os.path.join(TMP, "results")
os.environ["MIRAGE_CKPT"] = os.path.join(TMP, "checkpoints")
os.environ["MIRAGE_FRAME_CACHE"] = os.path.join(TMP, "frame_cache")
os.environ["MIRAGE_DATA_DIR"] = os.path.join(TMP, "appdata")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(TMP, "data")


def run_module(*args, timeout=600):
    """Run `python -m <module> args...` from the project root; fail the test with its output on error."""
    proc = subprocess.run([sys.executable, "-m", *args], cwd=ROOT, env=os.environ.copy(),
                          capture_output=True, text=True, timeout=timeout)
    assert proc.returncode == 0, f"command failed: {' '.join(args)}\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}"
    return proc.stdout


# ----------------------------------------------------------------------------- synthetic datasets
@pytest.fixture(scope="session")
def text_csv():
    import random

    import pandas as pd

    r = random.Random(0)
    human = "i think yeah lol my guess kinda the car broke when we went honestly dunno".split()
    ai = "furthermore it is important to note that overall in summary additionally crucial".split()
    rows = []
    for g in range(240):
        rows.append(dict(text=" ".join(r.choice(human) for _ in range(30)), label=0, domain="reddit_eli5", group=g))
        rows.append(dict(text=" ".join(r.choice(ai) for _ in range(30)), label=1, domain="reddit_eli5", group=g))
    path = os.path.join(DATA, "text.csv")
    os.makedirs(DATA, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _img(fake, rng):
    if fake:  # high-frequency noise
        return rng.integers(0, 255, (32, 32, 3)).astype(np.uint8)
    base = np.linspace(0, 255, 32)[None, :, None] * np.ones((32, 1, 3))  # smooth gradient
    return np.clip(base + rng.normal(0, 3, (32, 32, 3)), 0, 255).astype(np.uint8)


@pytest.fixture(scope="session")
def image_folder():
    from PIL import Image

    rng = np.random.default_rng(0)
    root = os.path.join(DATA, "img")
    for split, n in (("train", 60), ("test", 30)):
        for cls in ("REAL", "FAKE"):
            d = os.path.join(root, split, cls)
            os.makedirs(d, exist_ok=True)
            for i in range(n):
                Image.fromarray(_img(cls == "FAKE", rng)).save(os.path.join(d, f"{i}.png"))
    return root


@pytest.fixture(scope="session")
def genimage_folder():
    from PIL import Image

    rng = np.random.default_rng(1)
    root = os.path.join(DATA, "genimage")
    for split, n in (("train", 40), ("val", 20)):
        for g in ("Real", "SD15", "Midjourney", "BigGAN"):
            d = os.path.join(root, split, g)
            os.makedirs(d, exist_ok=True)
            for i in range(n * (2 if g == "Real" else 1)):
                Image.fromarray(_img(g != "Real", rng)).save(os.path.join(d, f"{i}.png"))
    return root


@pytest.fixture(scope="session")
def audio_folder():
    import soundfile as sf

    rng = np.random.default_rng(0)
    root = os.path.join(DATA, "aud")
    t = np.arange(16000) / 16000
    for split in ("train", "val", "test"):
        for cls in ("real", "fake"):
            d = os.path.join(root, split, cls)
            os.makedirs(d, exist_ok=True)
            for i in range(16):
                w = 0.3 * np.sin(2 * np.pi * (180 + 15 * i) * t) if cls == "real" else 0.3 * rng.standard_normal(16000)
                sf.write(os.path.join(d, f"{i}.wav"), w.astype(np.float32), 16000)
    return root


@pytest.fixture(scope="session")
def video_folder():
    import cv2

    rng = np.random.default_rng(0)
    root = os.path.join(DATA, "vid")

    def write(path, fake):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 64))
        base = _img(False, rng)
        for k in range(12):
            frame = rng.integers(0, 255, (64, 64, 3)).astype(np.uint8) if fake else \
                cv2.resize(np.roll(base, k, axis=1), (64, 64))
            w.write(frame)
        w.release()

    for i in range(20):
        write(os.path.join(root, "real", f"{i:03d}.mp4"), False)
        write(os.path.join(root, "fake", "Deepfakes", f"{i:03d}_{(i + 1) % 20:03d}.mp4"), True)
        write(os.path.join(root, "fake", "FaceSwap", f"{i:03d}_{(i + 2) % 20:03d}.mp4"), True)
    return root


# ----------------------------------------------------------------------------- trained models
@pytest.fixture(scope="session")
def trained(text_csv, image_folder, audio_folder, video_folder):
    """Train one light model per modality end-to-end (also used by the system and UI tests)."""
    run_module("mirage.text_detector", "--model", "tfidf", "--csv", text_csv)
    run_module("mirage.image_detector", "--data", image_folder, "--model", "cnn", "--epochs", "2",
               "--batch-size", "16", "--workers", "0")
    run_module("mirage.audio_detector", "--data", audio_folder, "--format", "folder", "--model", "melcnn",
               "--seconds", "1", "--epochs", "2", "--batch-size", "8", "--workers", "0")
    run_module("mirage.video_detector", "--data", video_folder, "--model", "frame", "--epochs", "1",
               "--frames", "4", "--img-size", "32", "--batch-size", "4", "--workers", "0", "--no-pretrained")
    return {"results": os.environ["MIRAGE_RESULTS"], "ckpt": os.environ["MIRAGE_CKPT"]}
