"""MIRAGE IMAGE branch: real photographs vs. diffusion-generated images, evaluated on CIFAKE.

Detectors:
  fft       - radially-averaged Fourier power spectrum + LR   (frequency-artefact baseline)
  cnn       - small CNN trained from scratch on 32x32 inputs
  resnet18  - ImageNet-pretrained ResNet-18, fine-tuned       (main detector)
  efficientnet_b0 - ImageNet-pretrained EfficientNet-B0, fine-tuned

Dataset layout (Kaggle "CIFAKE: Real and AI-Generated Synthetic Images"):
  DATA/train/REAL/*.jpg  DATA/train/FAKE/*.jpg  DATA/test/REAL/*.jpg  DATA/test/FAKE/*.jpg
Any dataset arranged as <split>/{REAL,FAKE} works.

GenImage protocol (--format genimage, data from scripts/download_data.py genimage):
  train on real ImageNet photos + ONE generator (default SD15), test on every other generator
  (ADM, BigGAN, GLIDE, Midjourney, VQDM, Wukong): the unseen-generator test.
  (The public Tiny-GenImage subset contains no SD1.4 images, so SD1.5 replaces the usual SD1.4.)

Examples:
  python -m mirage.image_detector --data data/genimage --format genimage --model resnet18
  python -m mirage.image_detector --data data/cifake --model fft
  python -m mirage.image_detector --data data/cifake --model resnet18 --epochs 5
  python -m mirage.image_detector --data data/cifake --model resnet18 --robust-aug   # ablation
"""
import argparse
import io
import os
import random
from functools import partial

import numpy as np
from PIL import Image, ImageFilter

from .common import CKPT_DIR, evaluate_and_save, get_device, set_seed

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
FAKE_NAMES, REAL_NAMES = {"fake", "synthetic", "ai", "generated"}, {"real", "authentic", "human"}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------- data
def index_split(root, split):
    items, d = [], os.path.join(root, split)
    for cls in sorted(os.listdir(d)):
        p = os.path.join(d, cls)
        if not os.path.isdir(p):
            continue
        name = cls.lower()
        if name not in FAKE_NAMES | REAL_NAMES:
            raise ValueError(f"unknown class folder '{cls}' (expected REAL/FAKE)")
        label = 1 if name in FAKE_NAMES else 0
        items += [(os.path.join(p, f), label) for f in sorted(os.listdir(p)) if f.lower().endswith(IMG_EXT)]
    return items


def sample_balanced(items, n_per_class, seed):
    if not n_per_class:
        return items
    rng = random.Random(seed)
    out = []
    for c in (0, 1):
        cls = [it for it in items if it[1] == c]
        out += rng.sample(cls, min(n_per_class, len(cls)))
    rng.shuffle(out)
    return out


# Test-time degradations (module-level so DataLoader workers can pickle them)
def jpeg(img, quality):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def blur(img, sigma):
    return img.filter(ImageFilter.GaussianBlur(sigma))


def rescale(img, factor):
    w, h = img.size
    small = img.resize((max(1, int(w * factor)), max(1, int(h * factor))), Image.BICUBIC)
    return small.resize((w, h), Image.BICUBIC)


PERTURBATIONS = {
    "jpeg_q75": partial(jpeg, quality=75),
    "jpeg_q50": partial(jpeg, quality=50),
    "blur_s1": partial(blur, sigma=1.0),
    "rescale_0.5": partial(rescale, factor=0.5),
}


class RandomDegrade:
    """Training-time augmentation for the robustness ablation (--robust-aug)."""

    def __call__(self, img):
        r = random.random()
        if r < 0.3:
            return jpeg(img, random.randint(50, 95))
        if r < 0.45:
            return blur(img, random.uniform(0.3, 1.2))
        if r < 0.6:
            return rescale(img, random.uniform(0.5, 0.9))
        return img


class ImageDataset:
    def __init__(self, items, transform, perturb=None, pre=None):
        self.items, self.transform, self.perturb, self.pre = items, transform, perturb, pre

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y = self.items[i]
        img = Image.open(path).convert("RGB")
        if self.pre is not None:
            img = self.pre(img)
        if self.perturb is not None:
            img = PERTURBATIONS[self.perturb](img)
        return self.transform(img), y


GENIMAGE_GENERATORS = ["ADM", "BigGAN", "GLIDE", "Midjourney", "SD15", "VQDM", "Wukong"]


def index_genimage(root, split):
    """{generator_name: [paths]} for DATA/<split>/<Generator>/ (generator 'Real' = authentic)."""
    d, out = os.path.join(root, split), {}
    for g in sorted(os.listdir(d)):
        p = os.path.join(d, g)
        if os.path.isdir(p):
            out[g] = [os.path.join(p, f) for f in sorted(os.listdir(p)) if f.lower().endswith(IMG_EXT)]
    return out


def balanced(items, cap, seed):
    """Equal number of items per class (the smaller class size, optionally capped)."""
    n = min(sum(1 for _, y in items if y == 0), sum(1 for _, y in items if y == 1))
    return sample_balanced(items, min(n, cap) if cap else n, seed)


def genimage_splits(args):
    tr, te = index_genimage(args.data, "train"), index_genimage(args.data, "val")
    gens = args.train_generators
    train_all = [(p, 0) for p in tr["Real"]] + [(p, 1) for g in gens for p in tr[g]]
    random.Random(args.seed).shuffle(train_all)
    n_val = len(train_all) // 10
    val_items = balanced(train_all[:n_val], args.max_eval, args.seed)
    train_items = balanced(train_all[n_val:], args.max_per_class, args.seed)
    real_test = [(p, 0) for p in te["Real"]]
    test_items = balanced(real_test + [(p, 1) for g in gens for p in te[g]], args.max_eval, args.seed)
    extra = {}
    for g in GENIMAGE_GENERATORS:
        if g in te and g not in gens:
            extra[g] = balanced(real_test + [(p, 1) for p in te[g]], args.max_eval, args.seed)
    return train_items, val_items, test_items, extra


# ----------------------------------------------------------------------------- FFT baseline
def spectrum_features(img, size):
    """Log-magnitude radial power-spectrum profile per RGB channel (cf. Durall et al., 2020)."""
    arr = np.asarray(img.resize((size, size), Image.BICUBIC), dtype=np.float64)
    yy, xx = np.indices((size, size))
    r = np.hypot(yy - size // 2, xx - size // 2).astype(int).ravel()
    counts = np.maximum(np.bincount(r), 1)
    feats = []
    for c in range(3):
        mag = np.log(np.abs(np.fft.fftshift(np.fft.fft2(arr[..., c] - arr[..., c].mean()))) + 1e-8)
        feats.append((np.bincount(r, mag.ravel()) / counts)[: size // 2])
    return np.concatenate(feats)


def run_fft(train_items, args):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from tqdm import tqdm

    def featurize(inp):
        items, perturb = inp
        out = []
        for path, _ in tqdm(items, desc="fft", leave=False):
            img = Image.open(path).convert("RGB")
            if perturb:
                img = PERTURBATIONS[perturb](img)
            out.append(spectrum_features(img, args.fft_size))
        return np.array(out)

    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    pipe.fit(featurize((train_items, None)), [y for _, y in train_items])
    return lambda inp: pipe.decision_function(featurize(inp))


# ----------------------------------------------------------------------------- CNNs
def build_model(arch, pretrained=True):
    import torch.nn as nn
    import torchvision.models as tvm

    if arch == "cnn":
        def block(i, o):
            return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                    nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]

        class SmallCNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.features = nn.Sequential(*block(3, 32), nn.MaxPool2d(2), *block(32, 64), nn.MaxPool2d(2),
                                              *block(64, 128))
                self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                                          nn.Linear(128, 1))

            def forward(self, x):
                return self.head(self.features(x)).squeeze(1)

        m = SmallCNN()
        return m, m.features
    if arch == "resnet18":
        m = tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, 1)
        return m, m.layer4
    if arch == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
        return m, m.features[-1]
    raise ValueError(arch)


def transforms_for(img_size, train):
    import torchvision.transforms as T

    t = [T.Resize((img_size, img_size))]
    if train:
        t.append(T.RandomHorizontalFlip())
    return T.Compose(t + [T.ToTensor(), T.Normalize(MEAN, STD)])


def run_cnn(train_items, val_items, args, device, tag):
    import torch
    from sklearn.metrics import roc_auc_score
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    model, _ = build_model(args.model, pretrained=not args.no_pretrained)
    model.to(device)
    pre = RandomDegrade() if args.robust_aug else None
    dl = DataLoader(ImageDataset(train_items, transforms_for(args.img_size, True), pre=pre),
                    batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True)
    lr = args.lr or (1e-3 if args.model == "cnn" else 1e-4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=args.epochs * len(dl))
    loss_fn = torch.nn.BCEWithLogitsLoss()

    def score(inp):
        items, perturb = inp
        loader = DataLoader(ImageDataset(items, transforms_for(args.img_size, False), perturb),
                            batch_size=256, num_workers=args.workers)
        model.eval()
        out = []
        with torch.no_grad():
            for x, _ in loader:
                out.append(model(x.to(device)).reshape(-1).float().cpu().numpy())
        return np.concatenate(out)

    best, best_state = -1.0, None
    for ep in range(args.epochs):
        model.train()
        bar = tqdm(dl, desc=f"epoch {ep + 1}/{args.epochs}")
        for x, y in bar:
            loss = loss_fn(model(x.to(device)).reshape(-1), y.float().to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            bar.set_postfix(loss=f"{loss.item():.4f}")
        auc = roc_auc_score([y for _, y in val_items], score((val_items, None)))
        print(f"epoch {ep + 1}: val AUC={auc:.4f}")
        if auc > best:
            best, best_state = auc, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    os.makedirs(CKPT_DIR, exist_ok=True)
    torch.save({"arch": args.model, "img_size": args.img_size, "state_dict": best_state},
               os.path.join(CKPT_DIR, f"image_{tag}.pt"))
    return score


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dataset root containing train/ and test/")
    ap.add_argument("--format", choices=["folder", "genimage"], default="folder")
    ap.add_argument("--train-generators", nargs="+", default=["SD15"], help="genimage: generators used for training")
    ap.add_argument("--model", choices=["fft", "cnn", "resnet18", "efficientnet_b0"], required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--img-size", type=int, default=None, help="default: 32 for cnn, 128 for pretrained")
    ap.add_argument("--fft-size", type=int, default=32)
    ap.add_argument("--max-per-class", type=int, default=None, help="cap training images per class")
    ap.add_argument("--max-eval", type=int, default=5000, help="cap test images per class")
    ap.add_argument("--robust-aug", action="store_true", help="train with JPEG/blur/rescale augmentation")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-pretrained", action="store_true", help="random init (offline use / tests)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default=None, help="name for the checkpoint/results (default: derived from options)")
    args = ap.parse_args()
    args.img_size = args.img_size or (32 if args.model == "cnn" else 128)
    set_seed(args.seed)

    extra = {}
    if args.format == "genimage":
        train_items, val_items, test_items, extra = genimage_splits(args)
        tag = f"{args.model}_genimage_{'+'.join(args.train_generators)}"
    else:
        train_all = index_split(args.data, "train")
        random.Random(args.seed).shuffle(train_all)
        n_val = len(train_all) // 10
        val_items = sample_balanced(train_all[:n_val], args.max_eval, args.seed)
        train_items = sample_balanced(train_all[n_val:], args.max_per_class, args.seed)
        test_items = sample_balanced(index_split(args.data, "test"), args.max_eval, args.seed)
        tag = args.model
    print(f"train={len(train_items)} val={len(val_items)} test={len(test_items)} ood_splits={list(extra)}")
    tag += "_aug" if args.robust_aug else ""
    tag = args.tag or tag
    device = get_device()
    if args.model == "fft":
        score_fn = run_fft(train_items, args)
    else:
        score_fn = run_cnn(train_items, val_items, args, device, tag)

    labels = lambda items: np.array([y for _, y in items])  # noqa: E731
    val, test = ((val_items, None), labels(val_items)), ((test_items, None), labels(test_items))
    perturbations = {name: ((test_items, name), test[1]) for name in PERTURBATIONS}
    extra_splits = {g: ((items, None), labels(items)) for g, items in extra.items()} or None
    evaluate_and_save("image", tag, score_fn, val, test, perturbations, extra_splits,
                      extra_info={"img_size": args.img_size, "robust_aug": args.robust_aug,
                                  "format": args.format, "train_generators": args.train_generators})



if __name__ == "__main__":
    main()
