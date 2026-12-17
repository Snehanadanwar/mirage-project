"""Integration tests: unified Mirage system (all four modalities at once) and the web UI functions."""
import glob
import os

import numpy as np
import pytest


@pytest.fixture(scope="module")
def mirage_system(trained):
    from mirage.system import Mirage

    return Mirage(tags={"text": "tfidf", "image": "cnn", "audio": "melcnn", "video": "frame"}, device="cpu")


def test_all_four_branches_load(mirage_system):
    assert mirage_system.available() == {"text": True, "image": True, "audio": True, "video": True}


def test_analyze_all_modalities(mirage_system, image_folder, audio_folder, video_folder):
    from PIL import Image

    img = Image.open(glob.glob(os.path.join(image_folder, "test", "FAKE", "*.png"))[0])
    wav = glob.glob(os.path.join(audio_folder, "test", "real", "*.wav"))[0]
    vid = glob.glob(os.path.join(video_folder, "real", "*.mp4"))[0]
    rep = mirage_system.analyze(text="furthermore it is important to note that overall", image=img,
                                audio=wav, video=vid)
    for m in ("text", "image", "audio", "video"):
        assert 0.0 <= rep[m]["p_synthetic"] <= 1.0
        assert rep[m]["verdict"] in ("likely synthetic", "likely authentic", "uncertain")
    ps = [rep[m]["p_synthetic"] for m in ("text", "image", "audio", "video")]
    assert rep["aggregate"]["p_any_synthetic"] == pytest.approx(1 - np.prod([1 - p for p in ps]))
    from mirage.system import combine_verdicts
    assert rep["aggregate"]["verdict"] == combine_verdicts([rep[m]["verdict"] for m in ("text", "image", "audio", "video")])


def test_combined_verdict_never_contradicts_branches():
    from mirage.system import combine_verdicts
    assert combine_verdicts(["uncertain"]) == "uncertain"
    assert combine_verdicts(["likely authentic", "likely synthetic"]) == "likely synthetic"
    assert combine_verdicts(["likely authentic", "uncertain"]) == "uncertain"
    assert combine_verdicts(["likely authentic", "likely authentic"]) == "likely authentic"


def test_empty_inputs_are_skipped(mirage_system):
    assert mirage_system.analyze(text="   ", image=None) == {}


def test_lite_mode_uses_light_models(trained):
    from mirage.system import Mirage

    m = Mirage(lite=True)
    assert m.device == "cpu" and m.tags.get("text") == "tfidf"


def test_dashboard_functions(trained):
    import app

    for mod in ("text", "image", "audio", "video"):
        table, *figs = app.refresh(mod)
        assert len(table) >= 1 and all(f is not None for f in figs)
    md, probs = app.detect("it is important to note that overall", None, None, None)
    assert "text" in md.lower() and len(probs) == 1


def test_make_tables_runs(trained, tmp_path):
    import subprocess
    import sys

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    proc = subprocess.run([sys.executable, os.path.join(root, "scripts", "make_tables.py"), "--out", str(tmp_path)],
                          cwd=root, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert len(list(tmp_path.glob("*.tex"))) >= 8


def test_short_text_is_not_judged(mirage_system):
    from mirage.system import MIN_TEXT_WORDS

    rep = mirage_system.analyze(text="far too short to judge")
    assert rep["text"]["verdict"] == "uncertain" and "too short" in rep["text"]["note"].lower()
    long_text = " ".join(["word"] * MIN_TEXT_WORDS)
    assert "note" not in mirage_system.analyze(text=long_text)["text"]


def test_audio_windows_cover_whole_clip():
    import numpy as np

    from mirage.audio_detector import SR, windows

    assert len(windows(np.zeros(SR), 4)) == 1 and len(windows(np.zeros(SR), 4)[0]) == 4 * SR  # padded
    w = windows(np.arange(30 * SR, dtype=np.float32), 4)
    assert 1 < len(w) <= 8 and all(len(x) == 4 * SR for x in w)
    assert w[0][0] == 0 and w[-1][-1] == 30 * SR - 1  # first and last seconds are both used


def test_low_ram_switch_skips_wav2vec(monkeypatch):
    from mirage.system import load_audio

    monkeypatch.setenv("MIRAGE_AUDIO_LIGHT", "1")
    assert load_audio("w2v", "cpu") is None
