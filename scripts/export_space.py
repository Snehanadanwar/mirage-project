"""Build the folder to upload to a Hugging Face Space (the live, public detector app).

    python scripts/export_space.py          # -> hf_space/   (drag its contents into the Space)

The Space runs the same app.py in lite mode on a free CPU. It contains only the code, the saved results
(for the dashboard) and the light checkpoints. No datasets are included.
"""
import glob
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "hf_space")
LIGHT_CKPTS = ["text_tfidf_mage.joblib", "text_tfidf.joblib", "text_attrib.joblib", "image_resnet18_genimage_all.pt", "image_cnn.pt", "image_attrib_resnet18_genimage_all.joblib", "audio_w2v_chan.joblib", "audio_w2v_trim_chan.joblib", "audio_w2v.joblib", "audio_melcnn.pt", "audio_attrib_w2v_ens.joblib", "face_landmarker.task"] + [os.path.basename(p) for p in sorted(glob.glob(os.path.join(ROOT, "checkpoints", "trust_*.npz")))]

README = """---
title: MIRAGE
emoji: 🔍
colorFrom: indigo
colorTo: red
sdk: gradio
python_version: "3.11"
app_file: space_app.py
pinned: false
short_description: Detect AI-generated text, images and speech
---

# MIRAGE: AI-generated content detection

Live demo of MIRAGE (Multi-modal Identification of Realistic AI-Generated Evidence). Paste text or upload
an image or speech clip to get P(synthetic) and a three-way verdict (likely synthetic / likely authentic /
uncertain) backed by a 95% conformal guarantee. The **Results dashboard** tab shows the full evaluation.

This demo runs on a free CPU: TF-IDF text model, ResNet-18 image model trained on 7 image generators, and a
wav2vec 2.0 speech model.
Uploaded files are used only for the prediction. Temporary copies are deleted automatically within about 2 hours.
It is a research prototype. Do not use its output as proof that content is or is not AI-generated.
"""

SPACE_APP = '''"""Hugging Face Space entry point: runs app.py in lite mode (CPU, light models)."""
import glob
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
os.environ.setdefault("MIRAGE_LITE", "1")
runpy.run_path(os.path.join(HERE, "app.py"), run_name="__main__")
'''

REQUIREMENTS = """# CPU-only PyTorch (much smaller than the default CUDA build). Gradio is installed by the Space itself.
--extra-index-url https://download.pytorch.org/whl/cpu
torch>=2.2
torchvision>=0.17
torchaudio>=2.2
numpy>=1.22
scipy>=1.10
scikit-learn>=1.3
pandas>=1.5
pillow>=9.0
soundfile>=0.12
matplotlib>=3.6
joblib>=1.3
opencv-python-headless>=4.8,<5
transformers>=4.36   # wav2vec 2.0 speech model (weights, ~360 MB, are downloaded on first start)
mediapipe>=0.10.14
imageio-ffmpeg>=0.4.9
"""


def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(os.path.join(OUT, "checkpoints"))
    shutil.copy(os.path.join(ROOT, "app.py"), OUT)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "logs", "*.log")
    shutil.copytree(os.path.join(ROOT, "mirage"), os.path.join(OUT, "mirage"), ignore=ignore)
    shutil.copytree(os.path.join(ROOT, "results"), os.path.join(OUT, "results"), ignore=ignore)
    for c in LIGHT_CKPTS:
        src = os.path.join(ROOT, "checkpoints", c)
        if not os.path.exists(src):
            raise SystemExit(f"missing checkpoint {src}: train it first")
        shutil.copy(src, os.path.join(OUT, "checkpoints"))
    for name, text in (("README.md", README), ("space_app.py", SPACE_APP), ("requirements.txt", REQUIREMENTS)):
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
            f.write(text)
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(OUT) for f in fs)
    print(f"wrote {OUT} ({size / 1e6:.1f} MB). Upload everything inside it to your Hugging Face Space.")


if __name__ == "__main__":
    main()
