"""MIRAGE web UI (Gradio).  Run from the project root:   .venv/bin/python app.py
Opens http://127.0.0.1:7860 (local only). Keep share=False: a public link would let anyone use your machine.

Tabs
  1. Detect             - upload text / image / speech / video, get calibrated verdicts
  2. Results dashboard  - every experiment: metric tables, ROC curves, reliability diagrams,
                          robustness, generalisation and conformal-guarantee plots
  3. About              - what the project is and how it works
"""
import glob
import json
import os

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mirage import report as R  # noqa: E402
from mirage.common import RESULTS_DIR  # noqa: E402
from mirage.forensics import Forensics  # noqa: E402
from mirage.names import NICE  # noqa: E402
from mirage.system import MIN_TEXT_WORDS, Mirage  # noqa: E402

M = Mirage()
F = Forensics(M, stability=os.environ.get("MIRAGE_STABILITY", "1") == "1")
MODALITIES = ["text", "image", "audio", "video"]
NICE = dict(NICE)  # names live in mirage/names.py (shared with the web app)
MAIN = {"text": "roberta", "image": "resnet18", "audio": "melcnn", "video": "temporal"}
AUDIT = dict(MAIN, image="resnet18_genimage_SD15", audio="w2v")  # image audit uses the GenImage (unseen-generator) model


# ----------------------------------------------------------------------------- detect tab
ICON = {"text": "📝", "image": "🖼️", "audio": "🎙️", "video": "🎬"}
LABEL = {"likely synthetic": ("AI-generated", "syn"), "likely authentic": ("Human / real", "auth"),
         "uncertain": ("Not sure", "unc")}
EXPLAIN = {"syn": "The detector is confident this is AI-generated: genuine content is wrongly flagged at most "
                  "about 5% of the time on data like its training set.",
           "auth": "The detector is confident this is genuine.",
           "unc": "The score is in the grey zone: the detector cannot decide while keeping its 5% error "
                  "guarantee, so a human should check this item."}


def _card(title, model, p, verdict, note=None, big=False):
    label, cls = LABEL.get(verdict, ("Not sure", "unc"))
    pct = 100 * p
    return (f'<div class="mcard {cls}{" big" if big else ""}">'
            f'<div class="mrow"><span class="mtitle">{title}</span><span class="pill {cls}">{label}</span></div>'
            f'<div class="bar"><div class="fill {cls}" style="width:{max(pct, 1.5):.1f}%"></div></div>'
            f'<div class="mmeta">AI probability <b>{pct:.1f}%</b>{" · " + model if model else ""}</div>'
            f'<div class="mexp">{note or EXPLAIN[cls]}</div></div>')


def detect(text, image, audio, video):
    """Returns (HTML result cards, {modality: P(synthetic)})."""
    rep = M.analyze(text=text, image=image, audio=audio, video=video)
    if not rep:
        return ('<div class="empty">Add some text, an image, a speech clip or a video, then press '
                '<b>Analyze</b>.</div>'), {}
    cards, probs = [], {}
    items = [m for m in MODALITIES if m in rep]
    if len(items) > 1:
        a = rep["aggregate"]
        cards.append(_card("Overall", f"{len(items)} items combined", a["p_any_synthetic"], a["verdict"],
                           "Overall verdict: AI-generated if any item is confidently AI-generated, human/real only "
                           "if every item is confidently genuine.", big=True))
    for m in items:
        r = rep[m]
        cards.append(_card(f"{ICON[m]} {m.capitalize()}", NICE.get(M.tags[m], M.tags[m]), r["p_synthetic"],
                           r["verdict"], r.get("note")))
        probs[m] = r["p_synthetic"]
    return "".join(cards), probs


def detect_ui(text, image, audio, video):
    return detect(text, image, audio, video)[0]


def _open_image(path):
    from PIL import Image

    if not path:
        return None, None
    with open(path, "rb") as f:
        raw = f.read()
    import io

    return Image.open(io.BytesIO(raw)), raw


def forensic_ui(text, image_path, audio, video, transcript):
    """Full analysis: verdict, trust check, attribution, localisation, measured signals, cross-modal consistency.
    Returns (HTML shown in the app, path of the downloadable HTML report)."""
    img, raw = _open_image(image_path)
    if not any([text and text.strip(), img is not None, audio, video]):
        return ('<div class="empty">Add some text, an image, a speech clip or a video, then press '
                '<b>Analyze</b>.</div>'), None
    res = F.analyze(text=text if text and text.strip() else None, image=img, image_bytes=raw, audio=audio,
                    video=video, transcript=transcript)
    thumb = R.thumbnail(img) if img is not None else None
    models = {m: NICE.get(M.tags[m], M.tags[m]) for m in M.tags}
    import tempfile
    import time

    path = os.path.join(tempfile.mkdtemp(prefix="mirage_"), f"MIRAGE_report_{time.strftime('%Y%m%d_%H%M%S')}.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(R.render(res, standalone=True, thumb=thumb, models=models))
    return R.render(res, thumb=thumb), path


# ----------------------------------------------------------------------------- dashboard helpers
def load_results(mod):
    out = {}
    for p in sorted(glob.glob(os.path.join(RESULTS_DIR, mod, "*.json"))):
        with open(p) as f:
            out[os.path.basename(p)[:-5]] = json.load(f)
    return out


def load_preds(mod, tag):
    p = os.path.join(RESULTS_DIR, mod, "preds", f"{tag}.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        d = json.load(f)
    return np.array(d["y"]), np.array(d["p"])


def pct(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(100 * x, 2)


def metrics_table(mod):
    rows = []
    for tag, r in load_results(mod).items():
        t = r["test"]
        rows.append({"model": NICE.get(tag, tag), "run": tag, "n_test": int(t["n"]), "Acc %": pct(t["acc"]),
                     "F1 %": pct(t["f1"]), "AUC %": pct(t["auc"]), "EER %": pct(t["eer"]),
                     "ECE raw %": pct(r["test_uncalibrated"]["ece"]), "ECE cal. %": pct(t["ece"]),
                     "CP coverage %": pct(t.get("cp_coverage")),
                     "False-accusation %": pct(t.get("cp_false_accusation")),
                     "Decisive %": pct(t.get("cp_singleton_rate"))})
    return pd.DataFrame(rows) if rows else pd.DataFrame({"info": [f"No {mod} results yet. Run the experiments."]})


def roc_plot(mod):
    from sklearn.metrics import roc_curve

    fig, ax = plt.subplots(figsize=(5, 4.2))
    found = False
    for tag in load_results(mod):
        pr = load_preds(mod, tag)
        if pr is None or len(np.unique(pr[0])) < 2:
            continue
        fpr, tpr, _ = roc_curve(*pr)
        ax.plot(fpr, tpr, label=NICE.get(tag, tag))
        found = True
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="False positive rate (authentic flagged)", ylabel="True positive rate (synthetic caught)",
           title=f"ROC curves: {mod}")
    if found:
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    return fig


def reliability_plot(mod, tag):
    fig, ax = plt.subplots(figsize=(5, 4.2))
    pr = load_preds(mod, tag) if tag else None
    if pr is not None:
        y, p = pr
        bins = np.linspace(0, 1, 11)
        idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
        centers, freq = [], []
        counts = np.bincount(idx, minlength=10)  # samples per bin (including empty bins)
        for b in range(10):
            m = idx == b
            if m.any():
                centers.append(p[m].mean())
                freq.append(y[m].mean())
        ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect calibration")
        ax.plot(centers, freq, "o-", label="model")
        ax.bar(bins[:-1] + 0.05, counts / max(counts.max(), 1) * 0.25, width=0.09,
               alpha=0.25, color="gray", label="share of samples")
        ax.legend(fontsize=7)
    ax.set(xlabel="Predicted P(synthetic)", ylabel="Observed fraction synthetic",
           title=f"Reliability diagram: {NICE.get(tag, tag) if tag else '-'}", xlim=(0, 1), ylim=(0, 1))
    fig.tight_layout()
    return fig


def robustness_plot(mod):
    res = load_results(mod)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    tags = [t for t, r in res.items() if r.get("robustness")]
    if tags:
        conds = ["clean"] + list(res[tags[0]]["robustness"])
        w = 0.8 / len(tags)
        for i, t in enumerate(tags):
            vals = [res[t]["test"]["auc"]] + [res[t]["robustness"].get(c, {}).get("auc", np.nan) for c in conds[1:]]
            ax.bar(np.arange(len(conds)) + i * w, np.array(vals) * 100, w, label=NICE.get(t, t))
        ax.set_xticks(np.arange(len(conds)) + 0.4 - w / 2)
        ax.set_xticklabels(conds, rotation=20, fontsize=8)
        ax.set_ylim(40, 100)
        ax.legend(fontsize=7)
    ax.set(ylabel="AUC %", title=f"Robustness to post-processing: {mod}")
    fig.tight_layout()
    return fig


def generalisation_plot(mod):
    """Text: cross-domain heat-map. Audio: per-attack EER + conformal coverage. Video: per-method AUC."""
    res = load_results(mod)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    if mod == "text":
        doms = ["reddit_eli5", "open_qa", "wiki_csai", "finance", "medicine"]
        mat = np.full((5, 5), np.nan)
        for i, s in enumerate(doms):
            r = res.get(f"roberta_from_{s}")
            if r:
                for j, d in enumerate(doms):
                    mat[i, j] = r["test"]["auc"] if d == s else r.get("extra_splits", {}).get(d, {}).get("auc", np.nan)
        im = ax.imshow(mat * 100, cmap="viridis", vmin=50, vmax=100)
        ax.set_xticks(range(5), doms, rotation=30, fontsize=8)
        ax.set_yticks(range(5), doms, fontsize=8)
        for i in range(5):
            for j in range(5):
                if not np.isnan(mat[i, j]):
                    ax.text(j, i, f"{100 * mat[i, j]:.1f}", ha="center", va="center", fontsize=7, color="w")
        fig.colorbar(im, ax=ax, label="AUC %")
        ax.set(xlabel="test domain", ylabel="train domain", title="Cross-domain generalisation (RoBERTa)")
    else:
        tag = AUDIT[mod]
        r = res.get(tag, {})
        splits = r.get("extra_splits", {})
        if mod == "video":
            for meth in ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]:
                h = res.get(f"temporal_holdout_{meth}", {}).get("extra_splits", {}).get(meth)
                if h:
                    splits[f"{meth} (held out)"] = h
        if splits:
            names = list(splits)
            key = "eer" if mod == "audio" else "auc"
            ax.bar(names, [100 * splits[n][key] for n in names], color="tab:blue", label=key.upper())
            ax.plot(names, [100 * splits[n].get("cp_coverage", np.nan) for n in names], "ro-",
                    label="conformal coverage")
            ax.axhline(95, color="r", ls="--", lw=0.8, label="95% target")
            ax.set_xticks(range(len(names)), names, rotation=45, fontsize=7)
            ax.legend(fontsize=7)
        what = {"audio": "attacks", "image": "generators (trained on SD1.5)", "video": "methods"}[mod]
        ax.set(ylabel="%", title=f"Generalisation to unseen {what}")
    fig.tight_layout()
    return fig


def conformal_plot():
    """For each modality's main model: conformal coverage in-distribution vs every shifted condition."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, mod in enumerate(MODALITIES):
        res = load_results(mod)
        r = res.get(AUDIT[mod])
        if not r:
            continue
        ax.scatter([i], [100 * r["test"].get("cp_coverage", np.nan)], s=80, c="green", zorder=3,
                   label="in-distribution" if i == 0 else None)
        shifted = list((r.get("robustness") or {}).values()) + list((r.get("extra_splits") or {}).values())
        if mod == "text":
            for k, rr in res.items():
                if k.startswith("roberta_from_"):
                    shifted += list((rr.get("extra_splits") or {}).values())
        if mod == "video":
            for k, rr in res.items():
                if k.startswith("temporal_holdout_"):
                    shifted += list((rr.get("extra_splits") or {}).values())
        ys = [100 * m.get("cp_coverage", np.nan) for m in shifted]
        ax.scatter(np.full(len(ys), i) + np.random.default_rng(0).uniform(-0.15, 0.15, len(ys)), ys,
                   c="tab:red", alpha=0.6, label="under shift" if i == 0 else None)
    ax.axhline(95, color="k", ls="--", lw=0.8, label="guaranteed level (95%)")
    ax.set_xticks(range(4), MODALITIES)
    ax.set(ylabel="Coverage %", title="Does the conformal guarantee survive distribution shift?")
    ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def refresh(mod):
    tags = list(load_results(mod))
    main = MAIN[mod] if MAIN[mod] in tags else (tags[0] if tags else None)
    return (metrics_table(mod), roc_plot(mod), reliability_plot(mod, main), robustness_plot(mod),
            generalisation_plot(mod), conformal_plot())


ABOUT = """
## MIRAGE: Multi-modal Identification of Realistic AI-Generated Evidence
One framework that checks **text, images, speech and video** for AI generation.

**How it works**
1. Each modality has its own detector (a plug-in) that outputs one number, the *logit*: higher means more likely AI-generated.
2. **Temperature scaling** turns the logit into a calibrated probability.
3. **Conformal prediction** chooses decision thresholds on held-out data so that at most 5% of genuine
   content is flagged as AI-generated (when the input resembles the training data). If the detector cannot decide
   within that guarantee, it answers **Not sure** instead of guessing.
4. The **Results dashboard** shows how well each detector does on its benchmark and *where the guarantee breaks*:
   new text domains, unseen image generators, unseen voice-cloning attacks, and compressed or noisy files.

| Modality | Training data | Models in the study | Used in this app |
|---|---|---|---|
| Text | HC3 (human vs ChatGPT); MAGE (27 AI models, 10 domains) | TF-IDF, GPT-2 statistics, RoBERTa, DistilRoBERTa | TF-IDF + LR trained on MAGE + HC3 |
| Image | CIFAKE; GenImage (7 generators: SD, Midjourney, ADM, BigGAN, GLIDE, VQDM, Wukong) | Fourier, CNN, ResNet-18, EfficientNet | ResNet-18 trained on all 7 GenImage generators |
| Speech | ASVspoof 2019 LA (19 TTS / voice-conversion systems) | LFCC, wav2vec 2.0, Mel-CNN | 2 wav2vec 2.0 heads (whole clip + silence-trimmed, room/mic augmented); Mel-CNN on low-RAM laptops |
| Video | GRID audio-visual corpus (lip-sync, transcript checks); FaceForensics++ (face swaps, needs access) | lip-sync, voice consistency, Whisper-tiny transcript; frame / BiGRU models | picture + voice detectors + cross-modal checks |

**What MIRAGE does after the probability** (the Detect tab shows all of it, and you can download it as a report)
- **Trust check**: is this input like what the detector was trained on, and does the verdict survive small changes
  (re-saving, slight noise, typos)? If not, the verdict is withheld instead of guessed.
- **Who made it?**: the most likely generator family (8 text-model families, 7 image generators, 6 voice-cloning
  systems), or "unknown / newer tool" when none fits.
- **Where?**: the most AI-like sentences, image regions (incl. a local-edit warning), and seconds of a recording.
- **Why?**: measured signals (sentence-length variation, vocabulary, typical LLM words, frequency peaks, pitch
  variation, pauses ...) shown against the typical range of genuine and AI content.
- **Video cross-checks**: do the lips move with the voice (and by how many ms are they off)? Is it the same voice
  throughout? Does the claimed transcript match what is actually said? What kind of fake is it
  (AI voice-over, dubbing / lip-sync edit, fully generated)?
- **Authenticity report**: one score out of 100, the most suspicious part, and an HTML evidence report with the
  SHA-256 fingerprint of every analysed file.

**Limits (important):** detectors only know the generators they were trained on. Very new tools (e.g. the latest
image or voice models) and heavily edited or compressed files can fool them. Treat the output as a signal, not proof.
"""

CSS = """
.gradio-container {max-width: 1180px !important; margin: auto;}
#hero {padding: 26px 30px; border-radius: 16px; margin-bottom: 6px; color: #fff;
       background: linear-gradient(120deg, #312e81 0%, #4f46e5 55%, #7c3aed 100%);}
#hero h1 {margin: 0; font-size: 30px; letter-spacing: .5px; color: #fff;}
#hero p {margin: 6px 0 0; opacity: .9; font-size: 15px; color: #fff;}
#hero .chips {margin-top: 14px;}
#hero .chip {display: inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.25);
             padding: 3px 11px; border-radius: 999px; font-size: 12.5px; margin: 0 6px 6px 0; color: #fff !important;}
.tip {font-size: 13px; opacity: .75; margin: 2px 2px 8px;}
.empty {padding: 40px 18px; text-align: center; opacity: .7; border: 2px dashed var(--border-color-primary);
        border-radius: 14px;}
.mcard {border: 1px solid var(--border-color-primary); border-left: 6px solid #94a3b8; border-radius: 12px;
        padding: 14px 16px; margin-bottom: 12px; background: var(--block-background-fill);}
.mcard.big {padding: 18px; border-width: 2px; border-left-width: 8px;}
.mcard.syn {border-left-color: #dc2626;} .mcard.auth {border-left-color: #16a34a;} .mcard.unc {border-left-color: #d97706;}
.mrow {display: flex; justify-content: space-between; align-items: center; gap: 10px;}
.mtitle {font-weight: 700; font-size: 16px;}
.mcard.big .mtitle {font-size: 19px;}
.pill {padding: 4px 12px; border-radius: 999px; font-weight: 700; font-size: 13px; color: #fff; white-space: nowrap;}
.pill.syn {background: #dc2626;} .pill.auth {background: #16a34a;} .pill.unc {background: #d97706;}
.bar {height: 10px; border-radius: 99px; background: var(--border-color-primary); margin: 12px 0 8px; overflow: hidden;}
.fill {height: 100%; border-radius: 99px;}
.fill.syn {background: #dc2626;} .fill.auth {background: #16a34a;} .fill.unc {background: #d97706;}
.mmeta {font-size: 13.5px;} .mexp {font-size: 13px; opacity: .75; margin-top: 4px;}
#analyze {font-size: 16px; font-weight: 700;}
footer {opacity: .8;}
"""

THEME = gr.themes.Soft(primary_hue="indigo", secondary_hue="violet", neutral_hue="slate",
                       font=["system-ui", "Segoe UI", "Helvetica", "Arial", "sans-serif"])


def hero_html():
    chips = "".join(f'<span class="chip">{ICON[m]} {m.capitalize()}: {NICE.get(M.tags[m], M.tags[m])}</span>'
                    for m in MODALITIES if m in M.tags)
    chips += '<span class="chip">⚡ lite mode (CPU)</span>' if M.lite else ""
    return ('<div id="hero"><h1>🔍 MIRAGE</h1><p>Is it real or AI-generated? Check text, images, speech and video '
            'with calibrated verdicts and a 95% error guarantee.</p>'
            f'<div class="chips">{chips or "<span class=chip>No detectors loaded yet</span>"}</div></div>')


def build():
    avail = M.available()
    with gr.Blocks(title="MIRAGE: AI-generated content detector",
                   delete_cache=(1800, 3600)) as demo:  # temporary upload copies are deleted after about 1 hour
        gr.HTML(hero_html())
        with gr.Tab("🔎 Detect"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=3):
                    with gr.Tabs():
                        with gr.Tab("📝 Text"):
                            gr.HTML(f'<div class="tip">Paste at least {MIN_TEXT_WORDS} words; shorter text '
                                    'is too little evidence to judge.</div>')
                            t_in = gr.Textbox(show_label=False, lines=10, placeholder="Paste a paragraph here...")
                        with gr.Tab("🖼️ Image"):
                            gr.HTML('<div class="tip">A photo or picture (JPG/PNG). Best on unedited images.</div>')
                            # a file (not gr.Image) so the original bytes and metadata reach the provenance check
                            i_in = gr.File(show_label=False, file_types=["image"], type="filepath", height=90)
                            i_prev = gr.Image(show_label=False, interactive=False, height=260)
                            i_in.change(lambda p: p, i_in, i_prev)
                        with gr.Tab("🎙️ Speech"):
                            gr.HTML('<div class="tip">A voice recording (WAV/FLAC/MP3). The whole clip is scanned '
                                    'in short windows.</div>')
                            a_in = gr.Audio(show_label=False, type="filepath")
                        with gr.Tab("🎬 Video"):
                            gr.HTML('<div class="tip">' + ("A short face video (MP4)." if avail.get("video") else
                                    "A talking-face video (MP4, up to 20 s are analysed). MIRAGE checks the picture, "
                                    "the voice, and whether lips, voice and words match.") + '</div>')
                            v_in = gr.Video(show_label=False, height=300)
                            tr_in = gr.Textbox(label="What is said in the video (optional)", lines=2,
                                               placeholder="e.g. the caption or quote the video claims; MIRAGE "
                                                           "checks it against the actual speech")
                    with gr.Row():
                        clear = gr.Button("Clear", variant="secondary", scale=1)
                        btn = gr.Button("Analyze", variant="primary", scale=3, elem_id="analyze")
                with gr.Column(scale=2):
                    gr.Markdown("### Result")
                    out = gr.HTML('<div class="empty">Add something to check on the left, then press '
                                  '<b>Analyze</b>. You can combine several items (e.g. a post\'s text and its '
                                  'image).</div>')
                    rep = gr.File(label="Download the authenticity report (HTML)", interactive=False)
            btn.click(forensic_ui, [t_in, i_in, a_in, v_in, tr_in], [out, rep])
            clear.click(lambda: (None, None, None, None, None, None, '<div class="empty">Cleared.</div>', None), None,
                        [t_in, i_in, i_prev, a_in, v_in, tr_in, out, rep])
        with gr.Tab("📊 Results dashboard"):
            gr.Markdown("Every experiment of the study: test-set metrics, ROC curves, calibration, robustness to "
                        "compression/noise, generalisation to unseen data, and the conformal guarantee.")
            mod = gr.Radio(MODALITIES, value="text", label="Modality")
            table = gr.Dataframe(label="All runs (test set)", wrap=True)
            with gr.Row():
                roc = gr.Plot(label="ROC")
                rel = gr.Plot(label="Calibration")
            with gr.Row():
                rob = gr.Plot(label="Robustness")
                gen = gr.Plot(label="Generalisation")
            conf = gr.Plot(label="Conformal guarantee across modalities")
            outs = [table, roc, rel, rob, gen, conf]
            mod.change(refresh, mod, outs)
            demo.load(refresh, mod, outs)
        with gr.Tab("ℹ️ About"):
            gr.Markdown(ABOUT)
    return demo


def server_host():
    """Loopback by default: the app is only reachable from this computer.
    Exception: inside a Hugging Face Space container (HF sets SPACE_ID), the server must accept
    connections from the Space's own HTTPS proxy, which is the public entry point."""
    if os.environ.get("MIRAGE_HOST"):
        return os.environ["MIRAGE_HOST"]
    return "0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1"


if __name__ == "__main__":
    build().queue(default_concurrency_limit=2).launch(
        server_name=server_host(), server_port=int(os.environ.get("PORT", 7860)),
        inbrowser=os.environ.get("MIRAGE_OPEN_BROWSER") == "1",
        max_file_size="25mb", theme=THEME, css=CSS)  # uploads above 25 MB are rejected (protects the free public demo)
