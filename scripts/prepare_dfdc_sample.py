"""Arrange the Kaggle DFDC 'train_sample_videos' folder into MIRAGE's video layout.

    python scripts/prepare_dfdc_sample.py /kaggle/input/deepfake-detection-challenge/train_sample_videos data/dfdc

Creates OUT/real/<name>.mp4 and OUT/fake/<original>_<name>.mp4 as symlinks (no copying), so the
video split keeps each fake together with the real video it was generated from.
"""
import json
import os
import sys


def main(src, out):
    meta = json.load(open(os.path.join(src, "metadata.json")))
    for cls in ("real", "fake"):
        os.makedirs(os.path.join(out, cls), exist_ok=True)
    counts = {"real": 0, "fake": 0}
    for name, info in meta.items():
        path = os.path.join(src, name)
        if not os.path.exists(path):
            continue
        stem = os.path.splitext(name)[0].replace("_", "-")
        if info.get("label") == "REAL":
            cls, dst_name = "real", f"{stem}.mp4"
        else:
            orig = os.path.splitext(info.get("original") or stem)[0].replace("_", "-")
            cls, dst_name = "fake", f"{orig}_{stem}.mp4"
        dst = os.path.join(out, cls, dst_name)
        if not os.path.exists(dst):
            os.symlink(os.path.abspath(path), dst)
        counts[cls] += 1
    print(f"linked {counts['real']} real and {counts['fake']} fake videos into {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
