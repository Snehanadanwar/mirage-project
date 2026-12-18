"""Unit + end-to-end tests for the four modality branches (text, image, audio, video)."""
import json
import os
import random

import numpy as np
import pytest

from conftest import run_module

RESULTS = lambda *p: os.path.join(os.environ["MIRAGE_RESULTS"], *p)  # noqa: E731


def load_result(mod, tag):
    with open(RESULTS(mod, f"{tag}.json")) as f:
        return json.load(f)


# ----------------------------------------------------------------------------- text
def test_clean_text_removes_spacing_shortcut():
    from mirage.text_detector import clean_text

    assert clean_text("Hello , world ( yes ) .") == "Hello, world (yes)."


def test_group_split_has_no_question_leakage():
    from mirage.text_detector import group_split

    rows = [dict(text="x", label=i % 2, domain="d", group=f"q{i // 4}") for i in range(400)]
    sp = group_split(rows, seed=0)
    groups = {k: {r["group"] for r in v} for k, v in sp.items()}
    assert not (groups["train"] & groups["test"]) and not (groups["train"] & groups["val"])
    assert sum(len(v) for v in sp.values()) == 400


def test_balance_and_perturbation():
    from mirage.text_detector import balance, perturb_text

    rows = [dict(label=0)] * 30 + [dict(label=1)] * 10
    out = balance(rows, seed=0)
    assert sum(r["label"] for r in out) == 10 and len(out) == 20
    s = "the quick brown fox jumps over the lazy dog " * 5
    assert perturb_text(s, 0.0, 1) == " ".join(s.split())
    assert perturb_text(s, 0.3, 1) == perturb_text(s, 0.3, 1) != perturb_text(s, 0.0, 1)


def test_text_tfidf_end_to_end(text_csv):
    run_module("mirage.text_detector", "--model", "tfidf", "--csv", text_csv)
    r = load_result("text", "tfidf")
    assert r["test"]["auc"] > 0.95 and set(r["robustness"]) == {"typo_5pct", "typo_10pct", "typo_20pct"}
    assert "conformal" in r and os.path.exists(RESULTS("text", "preds", "tfidf.json"))


# ----------------------------------------------------------------------------- image
def test_spectrum_features_shape():
    from PIL import Image

    from mirage.image_detector import spectrum_features

    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (40, 40, 3)).astype(np.uint8))
    assert spectrum_features(img, 32).shape == (48,)


@pytest.mark.parametrize("arch,size", [("cnn", 32), ("resnet18", 64), ("efficientnet_b0", 64)])
def test_image_models_output_one_logit(arch, size):
    import torch

    from mirage.image_detector import build_model

    model, _ = build_model(arch, pretrained=False)
    model.eval()
    with torch.no_grad():
        assert model(torch.zeros(2, 3, size, size)).reshape(-1).shape == (2,)


def test_image_perturbations_keep_size():
    from PIL import Image

    from mirage.image_detector import PERTURBATIONS

    img = Image.new("RGB", (32, 32), (120, 30, 200))
    for name, fn in PERTURBATIONS.items():
        assert fn(img).size == (32, 32), name


def test_image_fft_and_cnn_end_to_end(image_folder):
    run_module("mirage.image_detector", "--data", image_folder, "--model", "fft")
    run_module("mirage.image_detector", "--data", image_folder, "--model", "cnn", "--epochs", "2",
               "--batch-size", "16", "--workers", "0")
    assert load_result("image", "fft")["test"]["auc"] > 0.9
    assert set(load_result("image", "cnn")["robustness"]) == {"jpeg_q75", "jpeg_q50", "blur_s1", "rescale_0.5"}


def test_image_genimage_unseen_generators(genimage_folder):
    run_module("mirage.image_detector", "--data", genimage_folder, "--format", "genimage", "--model", "fft")
    r = load_result("image", "fft_genimage_SD15")
    assert set(r["extra_splits"]) == {"Midjourney", "BigGAN"}  # every generator except the training one


# ----------------------------------------------------------------------------- audio
def test_trim_silence_and_noise():
    from mirage.audio_detector import add_noise, trim_silence

    speech = 0.5 * np.sin(np.arange(8000) / 5.0)
    padded = np.r_[np.zeros(8000), speech, np.zeros(8000)].astype(np.float32)
    assert len(trim_silence(padded)) < len(padded) * 0.6
    noisy = add_noise(speech.astype(np.float32), 10, seed=0)
    snr = 10 * np.log10(np.mean(speech ** 2) / np.mean((noisy - speech) ** 2))
    assert snr == pytest.approx(10, abs=0.5)


def test_melcnn_forward():
    import torch

    from mirage.audio_detector import build_melcnn

    model = build_melcnn().eval()
    with torch.no_grad():
        assert model(torch.zeros(3, 16000)).shape == (3,)


def test_audio_lfcc_and_melcnn_end_to_end(audio_folder):
    run_module("mirage.audio_detector", "--data", audio_folder, "--format", "folder", "--model", "lfcc",
               "--seconds", "1", "--workers", "0")
    r = load_result("audio", "lfcc")
    assert r["test"]["auc"] > 0.9 and "fake" in r["extra_splits"]
    run_module("mirage.audio_detector", "--data", audio_folder, "--format", "folder", "--model", "melcnn",
               "--seconds", "1", "--epochs", "1", "--batch-size", "8", "--workers", "0", "--trim-silence")
    assert set(load_result("audio", "melcnn_trim")["robustness"]) == {"noise_20dB", "noise_10dB", "resample_8k",
                                                                      "room_echo", "laptop_mic"}


# ----------------------------------------------------------------------------- video
def test_video_split_keeps_fakes_with_their_source(video_folder):
    from mirage.video_detector import load_splits, source_id

    splits = load_splits(video_folder, seed=0)
    ids = [{source_id(p) for p, _, _ in s} for s in splits]
    assert not (ids[0] & ids[2]) and not (ids[0] & ids[1])
    methods = {m for s in splits for _, y, m in s if y == 1}
    assert methods == {"Deepfakes", "FaceSwap"}


def test_extract_frames_shape_and_cache(video_folder):
    from mirage.video_detector import extract_frames

    path = os.path.join(video_folder, "real", "000.mp4")
    a = extract_frames(path, 4, 32, True)
    assert a.shape == (4, 32, 32, 3) and a.dtype == np.uint8
    assert np.array_equal(a, extract_frames(path, 4, 32, True))  # second call reads the cache


@pytest.mark.parametrize("temporal", [False, True])
def test_videonet_forward(temporal):
    import torch

    from mirage.video_detector import build_videonet

    model = build_videonet(temporal, pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.zeros(2, 4, 3, 32, 32)).shape == (2,)


def test_video_end_to_end_with_holdout(video_folder):
    run_module("mirage.video_detector", "--data", video_folder, "--model", "fft", "--frames", "4",
               "--img-size", "32", "--fft-size", "32", "--workers", "0")
    assert set(load_result("video", "fft")["extra_splits"]) == {"Deepfakes", "FaceSwap"}
    run_module("mirage.video_detector", "--data", video_folder, "--model", "temporal", "--frames", "4",
               "--img-size", "32", "--epochs", "1", "--batch-size", "4", "--workers", "0",
               "--no-pretrained", "--holdout-method", "FaceSwap")
    r = load_result("video", "temporal_holdout_FaceSwap")
    assert r["info"]["holdout"] == "FaceSwap" and "FaceSwap" in r["extra_splits"]


def test_seed_reproducibility():
    from mirage.common import set_seed

    set_seed(7)
    a = (random.random(), np.random.rand())
    set_seed(7)
    assert a == (random.random(), np.random.rand())
