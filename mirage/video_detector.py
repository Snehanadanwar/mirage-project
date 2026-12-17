"""MIRAGE VIDEO branch: real vs. face-manipulated (deepfake) videos.

Detectors:
  fft       - per-frame Fourier spectrum statistics (mean/std over frames) + LR   (baseline)
  frame     - ImageNet-pretrained CNN on each frame, logits averaged over frames
  temporal  - same CNN backbone + bidirectional GRU over the frame sequence    (main detector)

Dataset layouts (auto-detected):
  A) pre-split:   DATA/{train,val,test}/{real,fake}/*.mp4
  B) unsplit:     DATA/real/*.mp4  and  DATA/fake/*.mp4  or  DATA/fake/<method>/*.mp4
     Split 70/10/20 by source-video id = the filename part before the first '_'
     (FaceForensics++ naming: real '000.mp4', fake '000_003.mp4'), so a fake and the real
     video it was made from never land in different splits.
Fakes in a sub-folder (e.g. fake/Deepfakes/, fake/FaceSwap/) are tagged with that method,
giving per-method results and leave-one-method-out generalisation (--holdout-method).

Datasets: FaceForensics++ (c23) or Celeb-DF v2 (request access from the authors, or use a
Kaggle mirror). Quick start: Kaggle "Deepfake Detection Challenge" train_sample_videos,
arranged with scripts/prepare_dfdc_sample.py.

Examples:
  python -m mirage.video_detector --data data/ffpp --model fft
  python -m mirage.video_detector --data data/ffpp --model frame
  python -m mirage.video_detector --data data/ffpp --model temporal
  python -m mirage.video_detector --data data/ffpp --model temporal --holdout-method NeuralTextures
"""
import argparse
import hashlib
import os
import random

import numpy as np
from PIL import Image

from .common import CKPT_DIR, ROOT, evaluate_and_save, get_device, set_seed
from .image_detector import MEAN, PERTURBATIONS, STD, build_model, spectrum_features

VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".webm")
CACHE_DIR = os.environ.get("MIRAGE_FRAME_CACHE", os.path.join(ROOT, "data_cache", "frames"))


# ----------------------------------------------------------------------------- data
def _videos(d):
    if not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(VIDEO_EXT))


def index_class_dirs(root):
    items = [(p, 0, "real") for p in _videos(os.path.join(root, "real"))]
    fake = os.path.join(root, "fake")
    items += [(p, 1, "fake") for p in _videos(fake)]
    if os.path.isdir(fake):
        for method in sorted(os.listdir(fake)):
            items += [(p, 1, method) for p in _videos(os.path.join(fake, method))]
    return items


def source_id(path):
    return os.path.splitext(os.path.basename(path))[0].split("_")[0]


def load_splits(root, seed):
    if os.path.isdir(os.path.join(root, "train")):
        return [index_class_dirs(os.path.join(root, s)) for s in ("train", "val", "test")]
    items = index_class_dirs(root)
    groups = sorted({source_id(p) for p, _, _ in items})
    random.Random(seed).shuffle(groups)
    n = len(groups)
    test_g, val_g = set(groups[: int(0.2 * n)]), set(groups[int(0.2 * n): int(0.3 * n)])
    split = ([], [], [])
    for it in items:
        g = source_id(it[0])
        split[2 if g in test_g else 1 if g in val_g else 0].append(it)
    return list(split)


def cap_per_class(items, n, seed):
    if not n:
        return items
    rng, out = random.Random(seed), []
    for c in (0, 1):
        cls = [it for it in items if it[1] == c]
        out += rng.sample(cls, min(n, len(cls)))
    rng.shuffle(out)
    return out


_FACE = None


def _face_detector():
    """Haar-cascade face detector (OpenCV 4.x). Returns False if unavailable (e.g. OpenCV 5)."""
    global _FACE
    if _FACE is None:
        import cv2

        if hasattr(cv2, "CascadeClassifier"):
            _FACE = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
        else:
            print("WARNING: this OpenCV build has no CascadeClassifier; using centre crops. "
                  "Install 'opencv-python-headless<5' for face cropping.")
            _FACE = False
    return _FACE


def crop_face(frame, size, face):
    """Crop the largest detected face (Viola-Jones, enlarged 1.3x); fall back to a centre crop."""
    import cv2

    h, w = frame.shape[:2]
    cx, cy, s = w / 2, h / 2, min(w, h)
    if face and _face_detector() is not False:
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        faces = _face_detector().detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        if len(faces):
            x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
            cx, cy, s = x + fw / 2, y + fh / 2, 1.3 * max(fw, fh)
    x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    x1, y1 = int(min(w, cx + s / 2)), int(min(h, cy + s / 2))
    return cv2.resize(frame[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)


def extract_frames(path, n_frames, size, face):
    """n_frames uniformly spaced face crops as uint8 [F,size,size,3]; cached on disk after first use."""
    key = hashlib.md5(f"{os.path.abspath(path)}|{n_frames}|{size}|{face}".encode()).hexdigest()
    cache = os.path.join(CACHE_DIR, key + ".npy")
    if os.path.exists(cache):
        return np.load(cache)
    import cv2

    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in np.linspace(0, max(total - 1, 0), n_frames).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            frames.append(crop_face(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), size, face))
    cap.release()
    if not frames:
        raise RuntimeError(f"could not decode any frame from {path}")
    while len(frames) < n_frames:
        frames.append(frames[-1])
    arr = np.stack(frames[:n_frames]).astype(np.uint8)
    os.makedirs(CACHE_DIR, exist_ok=True)
    tmp = f"{cache[:-4]}.{os.getpid()}.tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, cache)
    return arr


def frame_transform():
    import torchvision.transforms as T

    return T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])


class VideoDataset:
    def __init__(self, items, args, perturb=None, train=False):
        self.items, self.args, self.perturb, self.train = items, args, perturb, train
        self.tf = frame_transform()

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        import torch

        path, y, _ = self.items[i]
        a = self.args
        imgs = [Image.fromarray(f) for f in extract_frames(path, a.frames, a.img_size, not a.no_face_crop)]
        if self.perturb:
            imgs = [PERTURBATIONS[self.perturb](im) for im in imgs]
        if self.train and random.random() < 0.5:
            imgs = [im.transpose(Image.FLIP_LEFT_RIGHT) for im in imgs]
        return torch.stack([self.tf(im) for im in imgs]), y


# ----------------------------------------------------------------------------- FFT baseline
def run_fft(train_items, args):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from tqdm import tqdm

    def featurize(inp):
        items, perturb = inp
        out = []
        for path, _, _ in tqdm(items, desc="fft", leave=False):
            imgs = [Image.fromarray(f) for f in
                    extract_frames(path, args.frames, args.img_size, not args.no_face_crop)]
            if perturb:
                imgs = [PERTURBATIONS[perturb](im) for im in imgs]
            f = np.stack([spectrum_features(im, args.fft_size) for im in imgs])
            out.append(np.concatenate([f.mean(0), f.std(0)]))
        return np.array(out)

    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    pipe.fit(featurize((train_items, None)), [y for _, y, _ in train_items])
    return lambda inp: pipe.decision_function(featurize(inp))


# ----------------------------------------------------------------------------- CNN / CNN+GRU
def build_videonet(temporal, arch="resnet18", pretrained=True):
    import torch.nn as nn

    backbone, _ = build_model(arch, pretrained)
    if arch == "resnet18":
        dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
    else:
        dim = backbone.classifier[1].in_features
        backbone.classifier[1] = nn.Identity()

    class VideoNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone, self.temporal = backbone, temporal
            if temporal:
                self.gru = nn.GRU(dim, 256, batch_first=True, bidirectional=True)
                self.head = nn.Linear(512, 1)
            else:
                self.head = nn.Linear(dim, 1)

        def forward(self, x):  # x: [B, F, 3, H, W]
            b, f = x.shape[:2]
            feats = self.backbone(x.flatten(0, 1)).view(b, f, -1)
            if self.temporal:
                seq, _ = self.gru(feats)
                return self.head(seq.mean(1)).squeeze(1)
            return self.head(feats).squeeze(-1).mean(1)  # average of per-frame logits

    return VideoNet()


def run_cnn(train_items, val_items, args, device, tag):
    import torch
    from sklearn.metrics import roc_auc_score
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    model = build_videonet(args.model == "temporal", args.arch, pretrained=not args.no_pretrained).to(device)
    dl = DataLoader(VideoDataset(train_items, args, train=True), batch_size=args.batch_size, shuffle=True,
                    num_workers=args.workers, drop_last=len(train_items) > args.batch_size)
    n_fake = sum(y for _, y, _ in train_items)
    pos_weight = torch.tensor((len(train_items) - n_fake) / max(n_fake, 1), device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(dl))

    def score(inp):
        items, perturb = inp
        model.eval()
        out = []
        with torch.no_grad():
            for x, _ in DataLoader(VideoDataset(items, args, perturb), batch_size=args.batch_size,
                                   num_workers=args.workers):
                out.append(model(x.to(device)).float().cpu().numpy())
        return np.concatenate(out)

    best, best_state = -1.0, None
    for ep in range(args.epochs):
        model.train()
        bar = tqdm(dl, desc=f"epoch {ep + 1}/{args.epochs}")
        for x, y in bar:
            loss = loss_fn(model(x.to(device)), y.float().to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            bar.set_postfix(loss=f"{loss.item():.4f}")
        auc = roc_auc_score([y for _, y, _ in val_items], score((val_items, None)))
        print(f"epoch {ep + 1}: val AUC={auc:.4f}")
        if auc > best:
            best, best_state = auc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    os.makedirs(CKPT_DIR, exist_ok=True)
    torch.save({"temporal": args.model == "temporal", "arch": args.arch, "img_size": args.img_size,
                "frames": args.frames, "face_crop": not args.no_face_crop, "state_dict": best_state},
               os.path.join(CKPT_DIR, f"video_{tag}.pt"))
    return score


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", choices=["fft", "frame", "temporal"], required=True)
    ap.add_argument("--arch", choices=["resnet18", "efficientnet_b0"], default="resnet18")
    ap.add_argument("--frames", type=int, default=8, help="frames sampled uniformly per video")
    ap.add_argument("--img-size", type=int, default=128)
    ap.add_argument("--fft-size", type=int, default=64)
    ap.add_argument("--no-face-crop", action="store_true", help="use centre crops instead of face crops")
    ap.add_argument("--holdout-method", help="exclude this manipulation method from training (generalisation test)")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-per-class", type=int, default=None, help="cap training videos per class")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-pretrained", action="store_true", help="random init (offline use / tests)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    set_seed(args.seed)

    train_items, val_items, test_items = load_splits(args.data, args.seed)
    tag = args.model
    if args.holdout_method:
        tag = f"{args.model}_holdout_{args.holdout_method}"
        train_items = [it for it in train_items if it[2] != args.holdout_method]
        val_items = [it for it in val_items if it[2] != args.holdout_method]
    train_items = cap_per_class(train_items, args.max_per_class, args.seed)
    print(f"train={len(train_items)} val={len(val_items)} test={len(test_items)} videos")

    device = get_device()
    if args.model == "fft":
        score_fn = run_fft(train_items, args)
    else:
        score_fn = run_cnn(train_items, val_items, args, device, tag)

    labels = lambda items: np.array([y for _, y, _ in items])  # noqa: E731
    val, test = ((val_items, None), labels(val_items)), ((test_items, None), labels(test_items))
    perturbations = {name: ((test_items, name), test[1]) for name in PERTURBATIONS}
    real = [it for it in test_items if it[1] == 0]
    per_method = {}
    for m in sorted({it[2] for it in test_items if it[1] == 1}):
        items = real + [it for it in test_items if it[2] == m]
        per_method[m] = ((items, None), labels(items))
    evaluate_and_save("video", tag, score_fn, val, test, perturbations, per_method,
                      extra_info={"frames": args.frames, "img_size": args.img_size, "arch": args.arch,
                                  "face_crop": not args.no_face_crop, "holdout": args.holdout_method})


if __name__ == "__main__":
    main()
