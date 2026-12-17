"""Download public datasets from the Hugging Face Hub and arrange them in the layout MIRAGE expects.

    python scripts/download_data.py cifake               # -> data/cifake/{train,test}/{REAL,FAKE}/*.png  (~50 MB)
    python scripts/download_data.py asvspoof             # -> data/LA/... (ASVspoof 2019 LA, ~7.5 GB download)
    python scripts/download_data.py asvspoof --max-per-system 1500   # smaller on-disk subset
    python scripts/download_data.py genimage             # -> data/genimage/{train,val}/<Generator>/*  (~8.4 GB)

Text (HC3) needs no preparation: mirage.text_detector downloads it automatically.
Video (FaceForensics++) must be requested from its authors (https://github.com/ondyari/FaceForensics);
its licence does not allow third-party mirrors, so it is not downloaded here.

Sources (public mirrors of the original datasets):
  CIFAKE           dragonintelligence/CIFAKE-image-dataset  (Bird & Lotfi, 2024)
  ASVspoof 2019 LA Bisher/ASVspoof_2019_LA                   (Wang et al., 2020; ODC-By licence)
  Tiny-GenImage    TheKernel01/Tiny-GenImage                  (subset of GenImage, Zhu et al., NeurIPS 2023;
                                                               CC BY-NC-SA 4.0: research/non-commercial use)
"""
import argparse
import io
import os
import random
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def _iter_parquet(repo, filename, columns, batch_size=512):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo, filename, repo_type="dataset")
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
        yield from batch.to_pylist()


def cifake(args):
    from PIL import Image
    from tqdm import tqdm

    names = {0: "FAKE", 1: "REAL"}  # class_label order of the mirror
    for split, n in (("train", 100_000), ("test", 20_000)):
        counts = Counter()
        for row in tqdm(_iter_parquet("dragonintelligence/CIFAKE-image-dataset",
                                      f"data/{split}-00000-of-00001.parquet", ["image", "label"]),
                        total=n, desc=f"cifake/{split}"):
            cls = names[row["label"]]
            if args.max_per_class and counts[cls] >= args.max_per_class:
                continue
            d = os.path.join(DATA, "cifake", split, cls)
            os.makedirs(d, exist_ok=True)
            Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB").save(os.path.join(d, f"{counts[cls]:06d}.png"))
            counts[cls] += 1
        print(split, dict(counts))


def asvspoof(args):
    from tqdm import tqdm

    la = os.path.join(DATA, "LA")
    proto_dir = os.path.join(la, "ASVspoof2019_LA_cm_protocols")
    os.makedirs(proto_dir, exist_ok=True)
    splits = [("train", "train", "ASVspoof2019.LA.cm.train.trn.txt", 25380),
              ("validation", "dev", "ASVspoof2019.LA.cm.dev.trl.txt", 24844),
              ("test", "eval", "ASVspoof2019.LA.cm.eval.trl.txt", 71237)]
    rng = random.Random(args.seed)
    for hf_split, name, proto, n in splits:
        out = os.path.join(la, f"ASVspoof2019_LA_{name}", "flac")
        os.makedirs(out, exist_ok=True)
        rows = []
        for row in tqdm(_iter_parquet("Bisher/ASVspoof_2019_LA", f"data/{hf_split}-00000-of-00001.parquet",
                                      ["speaker_id", "audio_file_name", "audio", "system_id", "key"]),
                        total=n, desc=f"asvspoof/{name}"):
            system = row["system_id"] if row["key"] == 1 else "-"
            utt = os.path.splitext(os.path.basename(row["audio_file_name"]))[0]
            rows.append((row["speaker_id"], utt, system, row["key"], row["audio"]["bytes"]))
        if args.max_per_system:  # keep a balanced subset per attack system (and of bona fide)
            groups = {}
            for r in rows:
                groups.setdefault(r[2], []).append(r)
            rows = [r for g in groups.values() for r in rng.sample(g, min(args.max_per_system, len(g)))]
        with open(os.path.join(proto_dir, proto), "w") as f:
            for spk, utt, system, key, audio in rows:
                path = os.path.join(out, utt + ".flac")
                if not os.path.exists(path):
                    with open(path, "wb") as fa:
                        fa.write(audio)
                f.write(f"{spk} {utt} - {system} {'spoof' if key == 1 else 'bonafide'}\n")
        print(name, Counter(r[2] for r in rows))


def genimage(args):
    """Real ImageNet photos + generators. Label list follows the dataset card (the public subset has no SD14 images)."""
    from huggingface_hub import HfApi
    from tqdm import tqdm

    gens = ["Real", "ADM", "BigGAN", "GLIDE", "Midjourney", "SD14", "SD15", "VQDM", "Wukong"]
    repo = "TheKernel01/Tiny-GenImage"
    files = sorted(s.rfilename for s in HfApi().dataset_info(repo).siblings if s.rfilename.endswith(".parquet"))
    counts = Counter()
    for fn in files:
        split = "train" if "/train-" in fn else "val"
        for row in tqdm(_iter_parquet(repo, fn, ["image", "generator"], batch_size=64), desc=fn.split("/")[-1]):
            g = gens[row["generator"]]
            if args.max_per_class and counts[(split, g)] >= args.max_per_class:
                continue
            d = os.path.join(DATA, "genimage", split, g)
            os.makedirs(d, exist_ok=True)
            b = row["image"]["bytes"]
            ext = ".png" if b[:4] == b"\x89PNG" else ".jpg"
            with open(os.path.join(d, f"{counts[(split, g)]:06d}{ext}"), "wb") as f:
                f.write(b)  # original bytes: no re-encoding
            counts[(split, g)] += 1
    print(dict(counts))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["cifake", "asvspoof", "genimage"])
    ap.add_argument("--max-per-class", type=int, default=None, help="cifake: cap images per class and split")
    ap.add_argument("--max-per-system", type=int, default=None, help="asvspoof: cap utterances per attack/bona fide")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    {"cifake": cifake, "asvspoof": asvspoof, "genimage": genimage}[args.dataset](args)


if __name__ == "__main__":
    main()
