"""MIRAGE AUDIO branch: bona fide vs. synthetic/converted speech, evaluated on ASVspoof 2019 LA.

Detectors:
  lfcc    - LFCC (+deltas) utterance statistics + LR           (classic spoofing countermeasure baseline)
  w2v     - frozen wav2vec 2.0 layer embeddings + LR            (self-supervised representation baseline)
  melcnn  - CNN on log-mel spectrograms, trained end-to-end    (main detector)

ASVspoof 2019 LA is the standard benchmark: the eval set contains attacks (A07-A19) that are NOT
seen in training (A01-A06), so it directly measures generalisation to unseen generators.
Download: https://datashare.ed.ac.uk/handle/10283/3336  (LA.zip), point --data at the 'LA' folder.

Alternative layout (--format folder): DATA/{train,val,test}/{real,fake}/*.wav|flac

Examples:
  python -m mirage.audio_detector --data data/LA --model lfcc
  python -m mirage.audio_detector --data data/LA --model melcnn --epochs 10
  python -m mirage.audio_detector --data data/LA --model melcnn --trim-silence   # shortcut ablation
"""
import argparse
import os
import random
import zlib
from collections import defaultdict

import numpy as np

from .common import CKPT_DIR, evaluate_and_save, get_device, set_seed

SR = 16000
AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg")


# ----------------------------------------------------------------------------- data
def read_asvspoof(la_root, split):
    proto = {"train": "ASVspoof2019.LA.cm.train.trn.txt", "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
             "eval": "ASVspoof2019.LA.cm.eval.trl.txt"}[split]
    items = []
    with open(os.path.join(la_root, "ASVspoof2019_LA_cm_protocols", proto)) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            _spk, utt, _, system, key = parts[:5]
            path = os.path.join(la_root, f"ASVspoof2019_LA_{split}", "flac", utt + ".flac")
            items.append((path, 1 if key == "spoof" else 0, system if key == "spoof" else "bonafide"))
    return items


def read_folder(root, split):
    items = []
    for cls, label in (("real", 0), ("fake", 1)):
        d = os.path.join(root, split, cls)
        items += [(os.path.join(d, f), label, cls if label else "bonafide")
                  for f in sorted(os.listdir(d)) if f.lower().endswith(AUDIO_EXT)]
    return items


def subsample_per_system(items, n, seed):
    if not n:
        return items
    rng, groups = random.Random(seed), defaultdict(list)
    for it in items:
        groups[it[2]].append(it)
    out = [it for g in groups.values() for it in rng.sample(g, min(n, len(g)))]
    rng.shuffle(out)
    return out


def trim_silence(wav, top_db=40.0, frame=400, hop=160):
    """Energy-based leading/trailing silence removal (silence duration is a known ASVspoof shortcut)."""
    if len(wav) < frame:
        return wav
    frames = np.lib.stride_tricks.sliding_window_view(wav, frame)[::hop]
    db = 10 * np.log10((frames ** 2).mean(1) + 1e-10)
    keep = np.where(db > db.max() - top_db)[0]
    return wav[keep[0] * hop: keep[-1] * hop + frame] if len(keep) else wav


def resample(wav, src, dst):
    import torch
    import torchaudio.functional as AF

    return AF.resample(torch.from_numpy(np.ascontiguousarray(wav)), src, dst).numpy()


def load_audio(path, seconds, trim, train):
    import soundfile as sf

    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(1)
    if sr != SR:
        wav = resample(wav, sr, SR)
    if trim:
        wav = trim_silence(wav)
    n = int(SR * seconds)
    if len(wav) >= n:
        start = random.randint(0, len(wav) - n) if train else 0
        return wav[start:start + n]
    return np.tile(wav, int(np.ceil(n / max(len(wav), 1))))[:n]  # repeat-padding


def add_noise(wav, snr_db, seed):
    rng = np.random.default_rng(seed)
    p = np.mean(wav ** 2) + 1e-10
    return (wav + rng.standard_normal(len(wav)) * np.sqrt(p / 10 ** (snr_db / 10))).astype(np.float32)


def telephone(wav, seed):
    return resample(resample(wav, SR, 8000), 8000, SR)[: len(wav)].astype(np.float32)


def room_echo(wav, seed, rt60=None):
    """Synthetic room reverberation: exponentially decaying noise impulse response (RT60 0.2-0.8 s)."""
    from scipy.signal import fftconvolve

    rng = np.random.default_rng(seed)
    rt60 = rt60 or rng.uniform(0.2, 0.8)
    n = int(SR * rt60)
    ir = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    ir[0] = 1.0 / max(rng.uniform(0.3, 1.0), 1e-3)  # direct path vs. reflections
    y = fftconvolve(wav, ir)[: len(wav)]
    return (y / (np.abs(y).max() + 1e-9) * (np.abs(wav).max() + 1e-9)).astype(np.float32)


def band_limit(wav, lo, hi):
    from scipy.signal import butter, lfilter

    b, a = butter(4, [lo / (SR / 2), min(hi, SR / 2 - 100) / (SR / 2)], btype="band")
    return lfilter(b, a, wav).astype(np.float32)


def laptop_mic(wav, seed):
    """A cheap laptop/phone microphone in an ordinary room: band-limited, reverberant and slightly noisy."""
    return add_noise(room_echo(band_limit(wav, 150, 6000), seed, 0.3), 25, seed)


def channel_augment(wav, seed):
    """Random recording-channel effects for training (applied to genuine AND synthetic speech alike), so that
    "sounds like a room / a cheap microphone" cannot be learned as a cue for AI speech."""
    rng = np.random.default_rng(seed)
    if rng.random() < 0.6:
        wav = room_echo(wav, seed)
    if rng.random() < 0.5:
        wav = band_limit(wav, rng.uniform(50, 300), rng.uniform(3500, 7800))
    if rng.random() < 0.7:
        wav = add_noise(wav, rng.uniform(10, 35), seed)
    return (wav * rng.uniform(0.3, 1.0)).astype(np.float32)


PERTURBATIONS = {
    "noise_20dB": lambda w, s: add_noise(w, 20, s),
    "noise_10dB": lambda w, s: add_noise(w, 10, s),
    "resample_8k": telephone,
    "room_echo": lambda w, s: room_echo(w, s, 0.5),
    "laptop_mic": laptop_mic,
}


class AudioDataset:
    def __init__(self, items, seconds, trim, train=False, perturb=None):
        self.items, self.seconds, self.trim, self.train, self.perturb = items, seconds, trim, train, perturb

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y, _ = self.items[i]
        wav = load_audio(path, self.seconds, self.trim, self.train)
        if self.perturb and self.perturb.startswith("chan"):  # training-time channel augmentation copy k
            wav = channel_augment(wav, zlib.crc32(path.encode()) + 7919 * int(self.perturb[4:]))
        elif self.perturb:
            wav = PERTURBATIONS[self.perturb](wav, zlib.crc32(path.encode()))
        return np.asarray(wav, dtype=np.float32), y


def cached(score_items):
    """Wrap score_items(items, perturb) so repeated utterances (e.g. bona fide in per-attack splits) are scored once."""
    cache = {}

    def score(inp):
        items, perturb = inp
        todo = [it for it in dict.fromkeys(items) if (it[0], perturb) not in cache]
        if todo:
            for it, z in zip(todo, score_items(todo, perturb)):
                cache[(it[0], perturb)] = float(z)
        return np.array([cache[(it[0], perturb)] for it in items])

    return score


# ----------------------------------------------------------------------------- feature baselines
def batch_iter(items, args, perturb, bs=64):
    import torch
    from torch.utils.data import DataLoader

    ds = AudioDataset(items, args.seconds, args.trim_silence, perturb=perturb)
    for x, _ in DataLoader(ds, batch_size=bs, num_workers=args.workers):
        yield torch.as_tensor(x)


def lfcc_featurizer(args, device):
    import torch
    import torchaudio.functional as AF
    import torchaudio.transforms as AT

    lfcc = AT.LFCC(sample_rate=SR, n_lfcc=20,
                   speckwargs={"n_fft": 512, "win_length": 400, "hop_length": 160}).to(device)

    def featurize(items, perturb):
        from tqdm import tqdm

        out = []
        with torch.no_grad():
            for x in tqdm(batch_iter(items, args, perturb), desc="lfcc", leave=False):
                c = lfcc(x.to(device))
                d1 = AF.compute_deltas(c)
                f = torch.cat([c, d1, AF.compute_deltas(d1)], 1)
                out.append(torch.cat([f.mean(-1), f.std(-1)], 1).cpu().numpy())
        return np.concatenate(out)

    return featurize


W2V_NAME = "facebook/wav2vec2-base"


def load_w2v(device, name=W2V_NAME, local_only=False):
    """local_only=True: use only the copy already on disk (no network), e.g. in the app."""
    from transformers import Wav2Vec2Model
    from transformers.utils import logging as hf_logging

    hf_logging.set_verbosity_error()  # hide the harmless "unexpected keys" report (pre-training heads we don't use)
    return Wav2Vec2Model.from_pretrained(name, local_files_only=local_only).to(device).eval()


def w2v_embed(model, x, layer, device):
    """Mean-pooled hidden states of one wav2vec 2.0 layer for a batch of waveforms x [B, T]."""
    import torch

    with torch.no_grad():
        x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-7)
        hs = model(x.to(device), output_hidden_states=True).hidden_states[layer]
        return hs.mean(1).float().cpu().numpy()


def w2v_featurizer(args, device, name=W2V_NAME):
    model = load_w2v(device, name)

    def featurize(items, perturb):
        from tqdm import tqdm

        out = [w2v_embed(model, x, args.w2v_layer, device)
               for x in tqdm(batch_iter(items, args, perturb, bs=16), desc="wav2vec2", leave=False)]
        return np.concatenate(out)

    return featurize


def run_feature_lr(featurize, train_items, save_as=None, meta=None, channel_aug=0):
    """Logistic regression on fixed features. save_as: checkpoint name, so the app can load the model.
    channel_aug=K adds K channel-augmented copies of every training clip (see channel_augment)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    feats = [featurize(train_items, None)] + [featurize(train_items, f"chan{k}") for k in range(channel_aug)]
    pipe.fit(np.concatenate(feats), [y for _, y, _ in train_items] * (1 + channel_aug))
    if save_as:
        import joblib

        os.makedirs(CKPT_DIR, exist_ok=True)
        joblib.dump(dict(meta or {}, pipe=pipe), os.path.join(CKPT_DIR, f"audio_{save_as}.joblib"))
    return cached(lambda items, perturb: pipe.decision_function(featurize(items, perturb)))


def windows(wav, seconds, max_windows=8):
    """Split a long recording into up to max_windows evenly spaced windows of `seconds` (repeat-pad short ones),
    so the app looks at the whole clip instead of only its first seconds."""
    n = int(SR * seconds)
    if len(wav) <= n:
        return [np.tile(wav, int(np.ceil(n / max(len(wav), 1))))[:n]]
    starts = np.linspace(0, len(wav) - n, min(max_windows, int(np.ceil(len(wav) / n)))).astype(int)
    return [wav[s:s + n] for s in starts]


def read_full(path, trim):
    import soundfile as sf

    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(1)
    if sr != SR:
        wav = resample(wav, sr, SR)
    return trim_silence(wav) if trim else wav


# ----------------------------------------------------------------------------- MelCNN
def build_melcnn(n_mels=80):
    import torch
    import torch.nn as nn
    import torchaudio.transforms as AT

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.MaxPool2d(2))

    class MelCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.mel = AT.MelSpectrogram(SR, n_fft=512, win_length=400, hop_length=160, n_mels=n_mels)
            self.db = AT.AmplitudeToDB(top_db=80)
            self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, 128))
            self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 1))

        def spectrogram(self, wav):
            s = self.db(self.mel(wav) + 1e-6).unsqueeze(1)  # [B,1,mels,frames]
            return (s - s.mean(dim=(2, 3), keepdim=True)) / (s.std(dim=(2, 3), keepdim=True) + 1e-5)

        def forward(self, wav):
            return self.head(self.features(self.spectrogram(wav))).squeeze(1)

    return MelCNN()


def run_melcnn(train_items, val_items, args, device, tag):
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    from .common import equal_error_rate

    model = build_melcnn().to(device)
    dl = DataLoader(AudioDataset(train_items, args.seconds, args.trim_silence, train=True),
                    batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True)
    n_spoof = sum(y for _, y, _ in train_items)
    pos_weight = torch.tensor((len(train_items) - n_spoof) / max(n_spoof, 1), device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(dl))

    def score_items(items, perturb):
        loader = DataLoader(AudioDataset(items, args.seconds, args.trim_silence, perturb=perturb),
                            batch_size=128, num_workers=args.workers)
        model.eval()
        out = []
        with torch.no_grad():
            for x, _ in loader:
                out.append(model(torch.as_tensor(x).to(device)).float().cpu().numpy())
        return np.concatenate(out)

    best, best_state = 1.0, None
    for ep in range(args.epochs):
        model.train()
        bar = tqdm(dl, desc=f"epoch {ep + 1}/{args.epochs}")
        for x, y in bar:
            loss = loss_fn(model(torch.as_tensor(x).to(device)), y.float().to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            bar.set_postfix(loss=f"{loss.item():.4f}")
        eer = equal_error_rate([y for _, y, _ in val_items], score_items(val_items, None))
        print(f"epoch {ep + 1}: val EER={eer:.4f}")
        if eer < best:
            best, best_state = eer, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    os.makedirs(CKPT_DIR, exist_ok=True)
    torch.save({"seconds": args.seconds, "trim_silence": args.trim_silence, "state_dict": best_state},
               os.path.join(CKPT_DIR, f"audio_{tag}.pt"))
    return cached(score_items)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--format", choices=["asvspoof", "folder"], default="asvspoof")
    ap.add_argument("--model", choices=["lfcc", "w2v", "melcnn"], required=True)
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--channel-aug", type=int, default=0,
                    help="w2v/lfcc: add K room/microphone-augmented copies of each training clip")
    ap.add_argument("--trim-silence", action="store_true")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--w2v-layer", type=int, default=5, help="hidden layer of wav2vec 2.0 to pool")
    ap.add_argument("--max-train-per-system", type=int, default=None)
    ap.add_argument("--max-eval-per-system", type=int, default=1500,
                    help="cap eval utterances per attack (and for bona fide); 0 = full eval set")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    set_seed(args.seed)

    if args.format == "asvspoof":
        train_items, val_items, test_items = (read_asvspoof(args.data, s) for s in ("train", "dev", "eval"))
    else:
        train_items, val_items, test_items = (read_folder(args.data, s) for s in ("train", "val", "test"))
    train_items = subsample_per_system(train_items, args.max_train_per_system, args.seed)
    val_items = subsample_per_system(val_items, args.max_eval_per_system, args.seed)
    test_items = subsample_per_system(test_items, args.max_eval_per_system, args.seed)
    print(f"train={len(train_items)} val={len(val_items)} test={len(test_items)}")

    tag = args.model + ("_trim" if args.trim_silence else "") + ("_chan" if args.channel_aug else "")
    device = get_device()
    if args.model == "lfcc":
        score_fn = run_feature_lr(lfcc_featurizer(args, device), train_items)
    elif args.model == "w2v":
        score_fn = run_feature_lr(w2v_featurizer(args, device), train_items, save_as=tag,
                                  channel_aug=args.channel_aug,
                                  meta={"seconds": args.seconds, "trim_silence": args.trim_silence,
                                        "w2v_layer": args.w2v_layer, "w2v_name": W2V_NAME})
    else:
        score_fn = run_melcnn(train_items, val_items, args, device, tag)

    labels = lambda items: np.array([y for _, y, _ in items])  # noqa: E731
    val, test = ((val_items, None), labels(val_items)), ((test_items, None), labels(test_items))
    perturbations = {name: ((test_items, name), test[1]) for name in PERTURBATIONS}
    bona = [it for it in test_items if it[1] == 0]
    per_attack = {}
    for system in sorted({it[2] for it in test_items if it[1] == 1}):
        items = bona + [it for it in test_items if it[2] == system]
        per_attack[system] = ((items, None), labels(items))
    evaluate_and_save("audio", tag, score_fn, val, test, perturbations, per_attack,
                      extra_info={"seconds": args.seconds, "trim_silence": args.trim_silence})



if __name__ == "__main__":
    main()
