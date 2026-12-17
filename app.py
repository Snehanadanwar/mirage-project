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

from mirage.common import RESULTS_DIR  # noqa: E402
from mirage.system import Mirage  # noqa: E402

M = Mirage()
MODALITIES = ["text", "image", "audio", "video"]
NICE = {"tfidf": "TF-IDF + LR", "gltr": "GPT-2 stats + LR", "roberta": "RoBERTa", "fft": "Fourier + LR",
        "cnn": "CNN (scratch)", "resnet18": "ResNet-18", "efficientnet_b0": "EfficientNet-B0",
        "resnet18_aug": "ResNet-18 + deg. aug.", "lfcc": "LFCC + LR", "w2v": "wav2vec 2.0 + LR",
        "melcnn": "Mel-CNN", "melcnn_trim": "Mel-CNN + silence trim", "frame": "ResNet-18 frame avg.",
        "temporal": "ResNet-18 + BiGRU", "fft_genimage_SD15": "Fourier + LR (GenImage, SD1.5)",
        "resnet18_genimage_SD15": "ResNet-18 (GenImage, SD1.5)"}
MAIN = {"text": "roberta", "image": "resnet18", "audio": "melcnn", "video": "temporal"}
AUDIT = dict(MAIN, image="resnet18_genimage_SD15", audio="w2v")  # image audit uses the GenImage (unseen-generator) model


# ----------------------------------------------------------------------------- detect tab
def detect(text, image, audio, video):
    rep = M.analyze(text=text, image=image, audio=audio, video=video)
    if not rep:
        return "Give at least one input (and make sure that modality has a trained model).", None
    lines = ["| Modality | P(synthetic) | Verdict | Decision rule |", "|---|---|---|---|"]
    probs = {}
    for m in MODALITIES:
        if m in rep:
            r = rep[m]
            icon = {"likely synthetic": "🔴", "likely authentic": "🟢"}.get(r["verdict"], "🟡")
            lines.append(f"| **{m}** | {r['p_synthetic']:.3f} | {icon} {r['verdict']} | {r['guarantee']} |")
            probs[f"{m}: synthetic"] = r["p_synthetic"]
    if len(rep) > 2:
        a = rep["aggregate"]
        icon = {"likely synthetic": "🔴", "likely authentic": "🟢"}.get(a["verdict"], "🟡")
        lines.append(f"| **combined** | {a['p_any_synthetic']:.3f} | {icon} {a['verdict']} | noisy-OR P; verdict from items |")
    if any(r.get("verdict") == "uncertain" for r in rep.values()):
        lines.append("\n🟡 *uncertain* means the detector cannot decide while keeping its error guarantee; "
                     "a human should check this item.")
    return "\n".join(lines), probs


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
1. Each modality has its own detector (a plug-in) that outputs one number, the *logit*: higher means more likely synthetic.
2. **Temperature scaling** turns the logit into a calibrated probability.
3. **Conformal prediction** chooses decision thresholds on held-out data so that at most 5% of genuine
   content is flagged as synthetic (when test data resembles the training data). If the detector cannot decide
   within that guarantee, it answers **uncertain**.
4. The **Results dashboard** shows how well each detector does on its benchmark and *where the guarantee breaks*:
   on new text domains, unseen voice-cloning attacks, new face-manipulation methods and compressed or noisy files.

| Modality | Dataset | Baselines | Main model |
|---|---|---|---|
| Text | HC3 (human vs ChatGPT) | TF-IDF, GPT-2 statistics | RoBERTa |
| Image | CIFAKE (real vs Stable Diffusion) | Fourier spectrum, small CNN | ResNet-18 |
| Speech | ASVspoof 2019 LA | LFCC, wav2vec 2.0 | Mel-spectrogram CNN |
| Video | FaceForensics++ | Fourier spectrum, frame average | ResNet-18 + BiGRU |
"""


def build():
    avail = M.available()
    with gr.Blocks(delete_cache=(1800, 3600)) as demo:  # temporary upload copies are deleted after about 1 hour
        loaded = ", ".join(f"{k} ({NICE.get(M.tags[k], M.tags[k])})" for k, v in avail.items() if v) or "none yet"
        gr.Markdown("# 🔍 MIRAGE: AI-generated content detection across text, image, audio and video\n"
                    f"Detectors loaded: **{loaded}**" + ("  ·  *lite mode (CPU)*" if M.lite else ""))
        with gr.Tab("Detect"):
            with gr.Row():
                t_in = gr.Textbox(label="Text", lines=8, placeholder="Paste a paragraph...")
                i_in = gr.Image(label="Image", type="pil")
            with gr.Row():
                a_in = gr.Audio(label="Speech (.wav/.flac)", type="filepath")
                v_in = gr.Video(label="Video (.mp4)")
            btn = gr.Button("Analyze", variant="primary")
            with gr.Row():
                out_md = gr.Markdown()
                out_lbl = gr.Label(label="P(synthetic) per modality", num_top_classes=4)
            btn.click(detect, [t_in, i_in, a_in, v_in], [out_md, out_lbl])
        with gr.Tab("Results dashboard"):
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
        with gr.Tab("About"):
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
        max_file_size="25mb")  # uploads above 25 MB are rejected (protects the free public demo)
