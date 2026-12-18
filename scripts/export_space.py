"""Build the folder to upload to a Hugging Face Space (the live, public detector app).

    python scripts/export_space.py          # -> hf_space/   (upload its contents to a *Docker* Space)

The Space runs the MIRAGE web app (server.py + web/) in lite mode on the free CPU, in public mode: nothing
is saved or listed, so visitors never see each other's results. No datasets are included.
"""
import glob
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "hf_space")
LIGHT_CKPTS = ["text_tfidf_mage.joblib", "text_tfidf.joblib", "text_attrib.joblib", "image_resnet18_genimage_all.pt", "image_cnn.pt", "image_attrib_resnet18_genimage_all.joblib", "audio_w2v_chan.joblib", "audio_w2v_trim_chan.joblib", "audio_w2v.joblib", "audio_melcnn.pt", "audio_attrib_w2v_ens.joblib", "face_landmarker.task"] + [os.path.basename(p) for p in sorted(glob.glob(os.path.join(ROOT, "checkpoints", "trust_*.npz")))]

DISTIL = "text_distilroberta_mage"  # folder checkpoint (~320 MB); Spaces store it with Git LFS

README = """---
title: MIRAGE
emoji: 🔍
colorFrom: indigo
colorTo: red
sdk: docker
app_port: 7860
pinned: false
short_description: Detect AI-generated text, images, speech and video
---

# MIRAGE: AI-generated content detection

Live demo of MIRAGE (Multi-modal Identification of Realistic AI-Generated Evidence). Paste text or upload
an image, a speech clip or a short video. MIRAGE gives P(synthetic), a three-way verdict (likely synthetic /
likely authentic / not sure) backed by a 95% conformal guarantee, and the measured evidence behind it.

This public demo runs on a free CPU (DistilRoBERTa text model, ResNet-18 image model trained on 7 image
generators, wav2vec 2.0 speech model, lip-sync / voice / transcript checks for video).
Uploads are deleted right after analysis and results are not saved or listed. It is a research prototype:
do not use its output as proof that content is or is not AI-generated.
"""

DOCKERFILE = """FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1 \\
    MIRAGE_LITE=1 MIRAGE_PUBLIC=1 MIRAGE_DATA_DIR=/tmp/mirage PORT=7860
WORKDIR /home/user/app
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt
RUN python -c "from transformers import Wav2Vec2Model; Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base')" && \\
    python -c "from huggingface_hub import snapshot_download; snapshot_download('openai/whisper-tiny')"
COPY --chown=user . .
EXPOSE 7860
# server.py listens on all interfaces only when SPACE_ID is set (inside the Space, behind its HTTPS proxy)
CMD ["python", "server.py"]
"""

REQUIREMENTS = """# CPU-only PyTorch (much smaller than the default CUDA build)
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
transformers>=4.36
mediapipe>=0.10.14
imageio-ffmpeg>=0.4.9
fastapi>=0.110
uvicorn>=0.27
python-multipart>=0.0.9
"""

GITATTRIBUTES = """*.safetensors filter=lfs diff=lfs merge=lfs -text
*.pt filter=lfs diff=lfs merge=lfs -text
*.joblib filter=lfs diff=lfs merge=lfs -text
*.npz filter=lfs diff=lfs merge=lfs -text
*.task filter=lfs diff=lfs merge=lfs -text
*.woff2 filter=lfs diff=lfs merge=lfs -text
"""


def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(os.path.join(OUT, "checkpoints"))
    shutil.copy(os.path.join(ROOT, "server.py"), OUT)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "logs", "*.log", ".DS_Store")
    shutil.copytree(os.path.join(ROOT, "web"), os.path.join(OUT, "web"), ignore=ignore)
    shutil.copytree(os.path.join(ROOT, "mirage"), os.path.join(OUT, "mirage"), ignore=ignore)
    shutil.copytree(os.path.join(ROOT, "results"), os.path.join(OUT, "results"), ignore=ignore)
    for c in LIGHT_CKPTS:
        src = os.path.join(ROOT, "checkpoints", c)
        if not os.path.exists(src):
            raise SystemExit(f"missing checkpoint {src}: train it first")
        shutil.copy(src, os.path.join(OUT, "checkpoints"))
    src = os.path.join(ROOT, "checkpoints", DISTIL)
    if os.path.isdir(src):
        shutil.copytree(src, os.path.join(OUT, "checkpoints", DISTIL))
    else:
        print(f"note: {DISTIL} not found; the Space will use the TF-IDF text model")
    for name, text in (("README.md", README), ("Dockerfile", DOCKERFILE), ("requirements.txt", REQUIREMENTS),
                       (".gitattributes", GITATTRIBUTES)):
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
            f.write(text)
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(OUT) for f in fs)
    print(f"wrote {OUT} ({size / 1e6:.1f} MB). Upload everything inside it to a Docker Hugging Face Space.")


if __name__ == "__main__":
    main()
