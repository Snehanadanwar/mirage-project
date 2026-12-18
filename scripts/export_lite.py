"""Package a small, ready-to-run copy of MIRAGE for a weak laptop (no datasets, no heavy models).

    python scripts/export_lite.py            # -> mirage-lite.zip in the project folder

Contents: code, UI, tests, all results (so the dashboard works) and only the light
checkpoints (TF-IDF, small CNN / ResNet-18, Mel-CNN, video frame model). The RoBERTa checkpoint
(~500 MB) and all datasets are left out. On the laptop: unzip → setup_windows.bat → start_app.bat.
"""
import glob
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INCLUDE_DIRS = ["mirage", "scripts", "tests", "results", "web"]
INCLUDE_FILES = ["app.py", "server.py", "start_classic.bat", "README.md", "report.html", "requirements.txt", "requirements-lite.txt", "setup_windows.bat", "start_app_low_ram.bat",
                 "start_app.bat", "run_tests.bat", "start_app.sh", ".gitignore"]
LIGHT_CKPTS = ["text_tfidf_mage.joblib", "text_tfidf.joblib", "text_attrib.joblib", "image_resnet18_genimage_all.pt", "image_cnn.pt", "image_attrib_resnet18_genimage_all.joblib", "audio_w2v_chan.joblib", "audio_w2v_trim_chan.joblib", "audio_w2v.joblib", "audio_melcnn.pt", "audio_attrib_w2v_ens.joblib", "face_landmarker.task"] + [os.path.basename(p) for p in sorted(glob.glob(os.path.join(ROOT, "checkpoints", "trust_*.npz")))]
SKIP_PARTS = ("__pycache__", ".aux", ".log", ".xdv")


def main():
    out = os.path.join(ROOT, "mirage-lite.zip")
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for d in INCLUDE_DIRS:
            for base, _, files in os.walk(os.path.join(ROOT, d)):
                for f in files:
                    p = os.path.join(base, f)
                    if any(s in p for s in SKIP_PARTS):
                        continue
                    z.write(p, os.path.join("mirage-project", os.path.relpath(p, ROOT)))
                    n += 1
        for f in INCLUDE_FILES:
            if os.path.exists(os.path.join(ROOT, f)):
                z.write(os.path.join(ROOT, f), os.path.join("mirage-project", f))
                n += 1
        for c in LIGHT_CKPTS:
            p = os.path.join(ROOT, "checkpoints", c)
            if os.path.exists(p):
                z.write(p, os.path.join("mirage-project", "checkpoints", c))
                n += 1
                print("included checkpoint", c, f"{os.path.getsize(p) / 1e6:.1f} MB")
        if "--with-distil" in sys.argv:
            d = os.path.join(ROOT, "checkpoints", "text_distilroberta_mage")
            for base, _, files in os.walk(d):
                for f in files:
                    p = os.path.join(base, f)
                    z.write(p, os.path.join("mirage-project", os.path.relpath(p, ROOT)))
                    n += 1
            print("included text_distilroberta_mage (pass --with-distil only for USB/Drive copies)")
    print(f"wrote {out}: {n} files, {os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
