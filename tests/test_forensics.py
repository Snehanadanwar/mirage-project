"""Tests for the forensic layer: trust check, measured signals, localisation, cross-modal consistency, report."""
import numpy as np
import pytest
from PIL import Image

AI_TEXT = ("Artificial intelligence has transformed numerous industries by enabling machines to perform tasks that "
           "traditionally required human intelligence. Furthermore, it is important to note that these advancements "
           "offer significant benefits, including improved efficiency and enhanced decision-making. However, it is "
           "crucial to consider the ethical implications. In conclusion, a balanced approach is essential.")


@pytest.fixture(scope="module")
def forensics(trained):
    from mirage.forensics import Forensics
    from mirage.system import Mirage

    m = Mirage(tags={"text": "tfidf", "image": "cnn", "audio": "melcnn"}, device="cpu")
    return Forensics(m, stability=True)


# --------------------------------------------------------------------- measured signals
def test_text_signals_are_finite():
    from mirage.signals import text_signals

    s = text_signals(AI_TEXT)
    assert set(s) >= {"burstiness", "avg_sentence_len", "vocab_variety", "stock_ai_words"}
    assert all(np.isfinite(v) for v in s.values())
    assert s["stock_ai_words"] > 0  # "crucial", "furthermore", ... are on the list


def test_interpret_leaning():
    from mirage.signals import interpret

    ref = {"text": {"burstiness": {"human": {"q25": 0.5, "q50": 0.6, "q75": 0.7},
                                   "ai": {"q25": 0.1, "q50": 0.2, "q75": 0.3}, "auc": 0.8}}}
    (label, v, hr, ar, lean, strength), = interpret("text", {"burstiness": 0.18}, ref)
    assert lean == "AI" and strength == "strong signal"
    assert interpret("text", {"burstiness": 0.62}, ref)[0][4] == "human"


def test_image_metadata_finds_ai_tool_tag():
    import io

    from PIL.PngImagePlugin import PngInfo

    from mirage.signals import image_metadata

    info = PngInfo()
    info.add_text("parameters", "a cat, Steps: 20, Sampler: Euler a, Model: sd_xl_base")
    buf = io.BytesIO()
    Image.new("RGB", (64, 64)).save(buf, "PNG", pnginfo=info)
    meta = image_metadata(Image.open(io.BytesIO(buf.getvalue())), buf.getvalue())
    assert meta.get("ai_tool_tag")


# --------------------------------------------------------------------- trust check
def test_familiarity_bank_flags_outliers(tmp_path, monkeypatch):
    from mirage import trust as T

    monkeypatch.setattr(T, "CKPT_DIR", str(tmp_path))
    rng = np.random.default_rng(0)
    centre = rng.standard_normal(32)
    train = centre + 0.1 * rng.standard_normal((300, 32))
    val = centre + 0.1 * rng.standard_normal((100, 32))
    T.save_bank(T.build_bank(train, val), "image", "unit")
    fam = T.Familiarity("image", "unit")
    assert fam.ok
    assert fam(centre + 0.1 * rng.standard_normal(32))[0]
    assert not fam(rng.standard_normal(32))[0]  # a random direction is far from the bank


# --------------------------------------------------------------------- full pipeline (tiny trained models)
def test_text_forensics(forensics):
    r = forensics.text(AI_TEXT + " " + AI_TEXT)
    assert 0 <= r["p"] <= 1 and r["verdict"] in ("likely synthetic", "likely authentic", "uncertain")
    assert len(r["localisation"]) >= 3 and all(0 <= s["p"] <= 1 for s in r["localisation"])
    assert r["trust"]["level"] in ("high", "low", "unknown")
    assert r["signals"]


def test_short_text_is_never_confident(forensics):
    r = forensics.text("This is far too short to judge.")
    assert r["verdict"] == "uncertain" and r["trust"]["level"] == "low"


def test_image_forensics_regions(forensics):
    img = Image.fromarray((np.random.default_rng(0).random((192, 192, 3)) * 255).astype(np.uint8))
    r = forensics.image(img)
    assert len(r["localisation"]) == 9
    assert "local_edit" in r and r["provenance"]


def test_trust_failure_withholds_verdict():
    from mirage.forensics import Forensics

    out = {"verdict": "likely synthetic", "trust": {"familiar": False, "stable": True, "reasons": ["unfamiliar"]}}
    Forensics._apply_trust(out)
    assert out["verdict"] == "uncertain" and out["trust"]["level"] == "low"


# --------------------------------------------------------------------- cross-modal consistency
def test_lip_sync_detects_offset():
    from mirage.consistency import lip_sync

    fps, rng = 25.0, np.random.default_rng(1)
    speech = np.convolve(rng.random(400) > 0.7, np.ones(4) / 4, "same") + 0.01  # syllable-like bursts
    mouth = speech + 0.05 * rng.standard_normal(400)
    s_ok, off_ok = lip_sync(mouth, speech, fps)
    late = np.r_[np.full(8, 0.01), speech[:-8]]  # voice 320 ms late
    s_bad, off_bad = lip_sync(mouth, late, fps)
    assert s_ok > s_bad
    assert abs(off_ok) < 0.05 and off_bad == pytest.approx(-0.32, abs=0.05)


def test_voice_consistency_detects_splice():
    from mirage.consistency import voice_consistency

    rng = np.random.default_rng(0)
    a, b = rng.standard_normal(64), rng.standard_normal(64)
    same = [(0, 1, 0.0, a + 0.05 * rng.standard_normal(64)) for _ in range(4)]
    spliced = same[:2] + [(0, 1, 0.0, b + 0.05 * rng.standard_normal(64)) for _ in range(2)]
    assert voice_consistency(same) > voice_consistency(spliced)


def test_transcript_comparison():
    from mirage.consistency import compare_transcripts

    assert compare_transcripts("bin blue at f two now", "Bin blue at F two now.")["wer"] == 0
    assert compare_transcripts("place red by g nine soon", "bin blue at f two now")["wer"] > 0.5


def test_deepfake_type_rules():
    from mirage.forensics import deepfake_type

    voice_clone = {"picture": {"verdict": "likely authentic", "p": 0.05},
                   "voice": {"verdict": "likely synthetic", "p": 0.97}, "consistency": {}}
    assert "voice" in deepfake_type(voice_clone)[0].lower()
    dubbed = {"picture": {"verdict": "likely authentic", "p": 0.05}, "voice": {"verdict": "likely authentic", "p": 0.02},
              "consistency": {"lip_sync_ok": False}}
    typ, verdict, _ = deepfake_type(dubbed)
    assert "do not match" in typ and verdict == "uncertain"


# --------------------------------------------------------------------- report
def test_report_escapes_user_content(forensics):
    from mirage import report as R

    res = forensics.analyze(text="<script>alert(1)</script> " + AI_TEXT)
    html = R.render(res, standalone=True)
    assert "<script>alert(1)</script>" not in html and "&lt;script&gt;" in html
    assert "Authenticity score" in html and html.startswith("<!doctype html>")
