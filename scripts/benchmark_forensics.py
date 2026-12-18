"""Weak-laptop check of the full forensic analysis: time and peak memory per input type, on the CPU with 2 threads
(like a budget dual-core laptop). Each case runs in a fresh process so memory is measured separately.
    python scripts/benchmark_forensics.py          -> results/forensics/benchmark.json
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES = ["text", "image", "audio", "video", "video_transcript", "all_low_ram"]

CHILD = r'''
import os, sys, time, json, glob, resource
os.environ.update(MIRAGE_LITE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", CUDA_VISIBLE_DEVICES="")
case = sys.argv[1]
if case == "all_low_ram":
    os.environ.update(MIRAGE_AUDIO_LIGHT="1", MIRAGE_TEXT_LIGHT="1")
sys.path.insert(0, os.getcwd())
import torch; torch.set_num_threads(2)
from PIL import Image
from mirage.system import Mirage
from mirage.forensics import Forensics
from mirage.audio_detector import read_asvspoof
t0 = time.time(); F = Forensics(Mirage(device="cpu")); load = time.time() - t0
text = open("tests/data/sample_text.txt").read() if os.path.exists("tests/data/sample_text.txt") else " ".join(
    ["Artificial intelligence has transformed numerous industries in recent years."] * 30)
img = sorted(glob.glob("data/genimage/val/Real/*"))[0]
wav = [p for p, y, _ in read_asvspoof("data/LA", "eval") if y == 0][0]
vid = sys.argv[2]
kw = {"text": dict(text=text), "image": dict(image=Image.open(img), image_bytes=open(img, "rb").read()),
      "audio": dict(audio=wav), "video": dict(video=vid), "video_transcript": dict(video=vid, transcript="bin white by g six soon"),
      "all_low_ram": dict(text=text, image=Image.open(img), audio=wav)}[case]
F.analyze(**kw)  # warm-up (first call loads lazily: MediaPipe, Whisper)
t0 = time.time(); F.analyze(**kw); run = time.time() - t0
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
rss_mb = rss / 1e6 if sys.platform == "darwin" else rss / 1e3
print(json.dumps({"case": case, "models": F.M.tags, "load_s": round(load, 1), "analyse_s": round(run, 2), "peak_ram_mb": round(rss_mb)}))
'''


def main():
    vid = sys.argv[1] if len(sys.argv) > 1 else "/tmp/vtest/real.mp4"
    out = []
    for c in CASES:
        r = subprocess.run([sys.executable, "-c", CHILD, c, vid], cwd=ROOT, capture_output=True, text=True)
        line = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
        out.append(json.loads(line[-1]) if line else {"case": c, "error": r.stderr[-500:]})
        print(out[-1])
    os.makedirs(os.path.join(ROOT, "results", "forensics"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "forensics", "benchmark.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
