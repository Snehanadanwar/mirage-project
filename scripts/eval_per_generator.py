"""Per-generator evaluation of a GenImage-trained image model (adds "per_generator" to its results JSON).

    python scripts/eval_per_generator.py --tag resnet18_genimage_all

Uses the GenImage val split (never used for training): real photos vs. each generator, balanced, with the
temperature and conformal thresholds already fitted for that model.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="resnet18_genimage_all")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "genimage"))
    ap.add_argument("--max-eval", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import numpy as np
    from PIL import Image

    from mirage.common import RESULTS_DIR, compute_metrics, get_device
    from mirage.image_detector import GENIMAGE_GENERATORS, balanced, index_genimage
    from mirage.system import load_image

    path = os.path.join(RESULTS_DIR, "image", f"{args.tag}.json")
    res = json.load(open(path))
    score = load_image(args.tag, get_device())
    te = index_genimage(args.data, "val")
    real = [(p, 0) for p in te["Real"]]
    cache, out = {}, {}
    for g in GENIMAGE_GENERATORS:
        items = balanced(real + [(p, 1) for p in te[g]], args.max_eval, args.seed)
        z = np.array([cache.setdefault(p, score(Image.open(p).convert("RGB"))) for p, _ in items])
        y = np.array([lab for _, lab in items])
        out[g] = compute_metrics(y, z, res["temperature"], res["conformal"])
        print(f"{g:10s} AUC={out[g]['auc']:.4f} coverage={out[g]['cp_coverage']:.3f}")
    res["per_generator"] = out
    with open(path, "w") as f:
        json.dump(res, f, indent=2)
    print("updated", path)


if __name__ == "__main__":
    main()
