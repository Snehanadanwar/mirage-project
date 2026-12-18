"""MIRAGE TEXT branch: human-written vs. LLM-generated text, evaluated on HC3.

Three detectors of increasing capacity:
  tfidf   - word/bigram TF-IDF + logistic regression   (lexical baseline)
  gltr    - GPT-2 token-likelihood/rank statistics + LR (statistical baseline)
  roberta - fine-tuned transformer classifier          (main detector)

Examples (run from the project root):
  python -m mirage.text_detector --model tfidf
  python -m mirage.text_detector --model gltr --max-per-class 8000
  python -m mirage.text_detector --model roberta --epochs 2
  python -m mirage.text_detector --model roberta --train-domain reddit_eli5   # cross-domain study
"""
import argparse
import json
import os
import random
import re

import numpy as np

from .common import CKPT_DIR, evaluate_and_save, get_device, set_seed

HC3_DOMAINS = ["reddit_eli5", "open_qa", "wiki_csai", "finance", "medicine"]


# ----------------------------------------------------------------------------- data
def clean_text(t):
    """Remove spacing artefacts (e.g. ' .' in human answers) that would act as a trivial shortcut."""
    t = re.sub(r"\s+([.,!?;:%)\]])", r"\1", t)
    t = re.sub(r"([(\[])\s+", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


def load_hc3(csv_path=None, min_words=10):
    """Returns a list of dicts: text, label (1=AI), domain, group (question id, used for leak-free splits)."""
    rows = []
    if csv_path:  # custom data: columns text,label[,domain][,group]
        import pandas as pd

        df = pd.read_csv(csv_path)
        for i, r in df.iterrows():
            rows.append(dict(text=clean_text(str(r["text"])), label=int(r["label"]),
                             domain=str(r.get("domain", "custom")), group=str(r.get("group", i))))
        return rows

    from huggingface_hub import hf_hub_download

    for dom in HC3_DOMAINS:
        path = hf_hub_download("Hello-SimpleAI/HC3", f"{dom}.jsonl", repo_type="dataset")
        with open(path, encoding="utf-8") as f:
            for qid, line in enumerate(f):
                r = json.loads(line)
                for key, label in (("human_answers", 0), ("chatgpt_answers", 1)):
                    for a in r.get(key) or []:
                        if a and len(a.split()) >= min_words:
                            rows.append(dict(text=clean_text(a), label=label, domain=dom,
                                             group=f"{dom}:{qid}"))
    return rows


# MAGE (Li et al., 2024): 27 LLMs from 8 families, 10 writing domains; label 1 = HUMAN in the original files.
MAGE_FAMILIES = [("gpt-3.5", "OpenAI GPT"), ("davinci", "OpenAI GPT"), ("gpt4", "OpenAI GPT"),
                 ("flan_t5", "Google Flan-T5"), ("t0_", "BigScience T0"), ("bloom", "BigScience BLOOM"),
                 ("opt_", "Meta OPT"), ("glm", "Tsinghua GLM"), ("gpt_j", "EleutherAI GPT-J/NeoX"),
                 ("gpt_neox", "EleutherAI GPT-J/NeoX")]


def mage_family(src):
    s = src.lower()
    if s.endswith("_human"):
        return "human"
    for key, fam in MAGE_FAMILIES:
        if key in s:
            return fam
    if s.split("_")[-1].endswith("b"):  # 7B, 13B, 30B, 65B
        return "Meta LLaMA"
    return "other"


def load_mage(root, split, max_per_class=None, seed=42):
    """Rows (text, label 1=AI, domain, family) from data/mage/<split>.csv."""
    import pandas as pd

    df = pd.read_csv(os.path.join(root, f"{split}.csv"))
    rows = [dict(text=clean_text(str(t)), label=1 - int(lab), domain=str(src).split("_")[0], family=mage_family(src),
                 group=f"mage:{i}") for i, (t, lab, src) in enumerate(zip(df.text, df.label, df.src))
            if isinstance(t, str) and len(t.split()) >= 10]
    return balance(rows, seed, max_per_class) if max_per_class else rows


def group_split(rows, seed, val_frac=0.1, test_frac=0.2):
    """Split by question so answers to the same question never appear in both train and test."""
    groups = sorted({r["group"] for r in rows})
    random.Random(seed).shuffle(groups)
    n_test, n_val = int(len(groups) * test_frac), int(len(groups) * val_frac)
    test_g, val_g = set(groups[:n_test]), set(groups[n_test:n_test + n_val])
    split = {"train": [], "val": [], "test": []}
    for r in rows:
        split["test" if r["group"] in test_g else "val" if r["group"] in val_g else "train"].append(r)
    return split


def balance(rows, seed, max_per_class=None):
    rng = random.Random(seed)
    by = {0: [r for r in rows if r["label"] == 0], 1: [r for r in rows if r["label"] == 1]}
    k = min(len(by[0]), len(by[1]))
    if max_per_class:
        k = min(k, max_per_class)
    out = rng.sample(by[0], k) + rng.sample(by[1], k)
    rng.shuffle(out)
    return out


def xy(rows):
    return [r["text"] for r in rows], np.array([r["label"] for r in rows])


def perturb_text(text, rate, seed):
    """Light adversarial noise: random word deletions and adjacent-character swaps (typos)."""
    rng = random.Random(seed)
    out = []
    for w in text.split():
        r = rng.random()
        if r < rate / 2:
            continue
        if r < rate and len(w) > 3:
            i = rng.randrange(len(w) - 1)
            w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
        out.append(w)
    return " ".join(out) if out else text


# ----------------------------------------------------------------------------- detectors
def build_tfidf(train_x, train_y, args, save_name="text_tfidf", max_features=100_000):
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=max_features, sublinear_tf=True,
                          dtype=np.float32)
    clf = LogisticRegression(max_iter=3000, C=4.0)
    clf.fit(vec.fit_transform(train_x), train_y)
    os.makedirs(CKPT_DIR, exist_ok=True)
    joblib.dump((vec, clf), os.path.join(CKPT_DIR, f"{save_name}.joblib"))
    names, coef = np.array(vec.get_feature_names_out()), clf.coef_[0]
    order = np.argsort(coef)
    info = {"top_ai_ngrams": names[order[-25:]][::-1].tolist(),
            "top_human_ngrams": names[order[:25]].tolist()}
    return (lambda xs: clf.decision_function(vec.transform(xs))), info


GLTR_FEATURES = ["mean_logprob", "std_logprob", "mean_entropy", "std_entropy",
                 "frac_rank1", "frac_top10", "frac_top100", "frac_top1000"]


class GLTRFeaturizer:
    """Per-text statistics of a reference LM (GPT-2), in the spirit of GLTR (Gehrmann et al., 2019)."""

    def __init__(self, device, name="gpt2", max_len=256, batch_size=8):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(name).to(device).eval()
        self.device, self.max_len, self.bs = device, max_len, batch_size

    def __call__(self, texts):
        import torch
        from tqdm import tqdm

        feats = []
        with torch.no_grad():
            for i in tqdm(range(0, len(texts), self.bs), desc="gpt2-features", leave=False):
                enc = self.tok(texts[i:i + self.bs], return_tensors="pt", truncation=True,
                               max_length=self.max_len, padding=True).to(self.device)
                logp = torch.log_softmax(self.model(**enc).logits[:, :-1].float(), dim=-1)
                tgt, mask = enc["input_ids"][:, 1:], enc["attention_mask"][:, 1:].bool()
                tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                rank = (logp > tok_lp.unsqueeze(-1)).sum(-1)
                ent = -(logp.exp() * logp).sum(-1)
                for j in range(tgt.size(0)):
                    m = mask[j]
                    if m.sum() < 2:
                        feats.append([0.0] * len(GLTR_FEATURES))
                        continue
                    lp, rk, en = tok_lp[j][m], rank[j][m], ent[j][m]
                    feats.append([lp.mean().item(), lp.std().item(), en.mean().item(), en.std().item(),
                                  (rk < 1).float().mean().item(), (rk < 10).float().mean().item(),
                                  (rk < 100).float().mean().item(), (rk < 1000).float().mean().item()])
        return np.array(feats, dtype=np.float32)


def build_gltr(train_x, train_y, args, device):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    feat = GLTRFeaturizer(device, max_len=args.max_len)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    pipe.fit(feat(train_x), train_y)
    info = {"feature_weights": dict(zip(GLTR_FEATURES, np.round(pipe[-1].coef_[0], 4).tolist()))}
    return (lambda xs: pipe.decision_function(feat(xs))), info


class TransformerDetector:
    def __init__(self, name_or_path, device, max_len=256):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name_or_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(name_or_path, num_labels=2).to(device)
        self.device, self.max_len = device, max_len

    def _enc(self, xs):
        return self.tok(xs, return_tensors="pt", truncation=True, max_length=self.max_len,
                        padding=True).to(self.device)

    def fit(self, xs, ys, epochs=2, lr=2e-5, batch_size=16, seed=42):
        import torch
        from tqdm import tqdm
        from transformers import get_linear_schedule_with_warmup

        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        steps = epochs * ((len(xs) + batch_size - 1) // batch_size)
        sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
        idx = list(range(len(xs)))
        for ep in range(epochs):
            self.model.train()
            random.Random(seed + ep).shuffle(idx)
            bar = tqdm(range(0, len(idx), batch_size), desc=f"epoch {ep + 1}/{epochs}")
            for b in bar:
                bi = idx[b:b + batch_size]
                enc = self._enc([xs[i] for i in bi])
                labels = torch.tensor([int(ys[i]) for i in bi], device=self.device)
                loss = self.model(**enc, labels=labels).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                bar.set_postfix(loss=f"{loss.item():.4f}")

    def logits(self, xs, batch_size=64):
        import torch

        self.model.eval()
        out = []
        with torch.no_grad():
            for b in range(0, len(xs), batch_size):
                lg = self.model(**self._enc(xs[b:b + batch_size])).logits.float()
                out.append((lg[:, 1] - lg[:, 0]).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    def embed(self, xs, batch_size=32):
        """Last-layer [CLS] representation of each text (used by the trust check)."""
        import torch

        self.model.eval()
        out = []
        with torch.no_grad():
            for b in range(0, len(xs), batch_size):
                hs = self.model(**self._enc(xs[b:b + batch_size]), output_hidden_states=True).hidden_states[-1]
                out.append(hs[:, 0].float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1))

    def save(self, path):
        self.model.save_pretrained(path)
        self.tok.save_pretrained(path)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["tfidf", "gltr", "roberta"], required=True)
    ap.add_argument("--backbone", default="roberta-base", help="HF model for --model roberta "
                    "(e.g. distilroberta-base for a faster run)")
    ap.add_argument("--csv", help="optional custom CSV with columns text,label[,domain][,group]")
    ap.add_argument("--dataset", choices=["hc3", "mage"], default="hc3",
                    help="mage: train on MAGE (27 LLMs) + HC3; extra tests on HC3 and unseen GPT-4 texts")
    ap.add_argument("--mage-dir", default="data/mage")
    ap.add_argument("--train-domain", choices=HC3_DOMAINS, help="train on one domain, test on the others")
    ap.add_argument("--max-per-class", type=int, default=None, help="cap training samples per class")
    ap.add_argument("--max-eval", type=int, default=3000, help="cap val/test samples per class")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--perturb-rates", type=float, nargs="*", default=[0.05, 0.10, 0.20])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    if args.dataset == "mage":
        return main_mage(args)
    rows = load_hc3(args.csv)
    print(f"loaded {len(rows)} texts "
          f"({sum(r['label'] for r in rows)} AI / {sum(1 - r['label'] for r in rows)} human)")

    extra, tag = None, args.model
    if args.train_domain:
        tag = f"{args.model}_from_{args.train_domain}"
        split = group_split([r for r in rows if r["domain"] == args.train_domain], args.seed)
        extra = {d: xy(balance([r for r in rows if r["domain"] == d], args.seed, args.max_eval))
                 for d in HC3_DOMAINS if d != args.train_domain}
    else:
        split = group_split(rows, args.seed)

    train = xy(balance(split["train"], args.seed, args.max_per_class))
    val = xy(balance(split["val"], args.seed, args.max_eval))
    test = xy(balance(split["test"], args.seed, args.max_eval))
    print(f"train={len(train[0])} val={len(val[0])} test={len(test[0])}")

    device = get_device() if args.model != "tfidf" else "cpu"
    if args.model == "tfidf":
        score_fn, info = build_tfidf(train[0], train[1], args)
    elif args.model == "gltr":
        score_fn, info = build_gltr(train[0], train[1], args, device)
    else:
        detector = TransformerDetector(args.backbone, device, args.max_len)
        detector.fit(train[0], train[1], args.epochs, args.lr, args.batch_size, args.seed)
        detector.save(os.path.join(CKPT_DIR, f"text_{tag}"))
        score_fn, info = detector.logits, {"backbone": args.backbone}

    perturbations = {
        f"typo_{int(r * 100)}pct": ([perturb_text(t, r, args.seed + i) for i, t in enumerate(test[0])], test[1])
        for r in args.perturb_rates
    }
    evaluate_and_save("text", tag, score_fn, val, test, perturbations, extra, info)


def main_mage(args):
    """TF-IDF on MAGE + HC3 (the deployed text detector) and a model-family attribution head."""
    hc3 = group_split(load_hc3(), args.seed)
    cap = args.max_per_class or 60000
    train_rows = load_mage(args.mage_dir, "train", cap, args.seed) + balance(hc3["train"], args.seed)
    val = xy(load_mage(args.mage_dir, "valid", args.max_eval, args.seed))
    test = xy(load_mage(args.mage_dir, "test", args.max_eval, args.seed))
    train = xy(train_rows)
    print(f"train={len(train[0])} val={len(val[0])} test={len(test[0])}")
    if args.model == "tfidf":
        tag = "tfidf_mage"
        score_fn, info = build_tfidf(train[0], train[1], args, save_name=f"text_{tag}", max_features=200_000)
    elif args.model == "roberta":
        tag = args.backbone.split("/")[-1].replace("-base", "") + "_mage"  # e.g. distilroberta_mage
        detector = TransformerDetector(args.backbone, get_device(), args.max_len)
        detector.fit(train[0], train[1], args.epochs, args.lr, args.batch_size, args.seed)
        detector.save(os.path.join(CKPT_DIR, f"text_{tag}"))
        score_fn, info = detector.logits, {"backbone": args.backbone}
    else:
        raise SystemExit("--dataset mage supports --model tfidf or roberta")
    gpt4 = load_mage(args.mage_dir, "test_ood_set_gpt")
    gpt4p = load_mage(args.mage_dir, "test_ood_set_gpt_para")
    extra = {"HC3 (ChatGPT answers)": xy(balance(hc3["test"], args.seed, args.max_eval)),
             "unseen GPT-4 + unseen domains": xy(gpt4), "unseen GPT-4, paraphrased": xy(gpt4p)}
    for n in (20, 40, 80):
        extra[f"first {n} words"] = ([" ".join(t.split()[:n]) for t in test[0]], test[1])
    perturbations = {
        f"typo_{int(r * 100)}pct": ([perturb_text(t, r, args.seed + i) for i, t in enumerate(test[0])], test[1])
        for r in args.perturb_rates
    }
    if args.model == "tfidf":
        build_attribution([r for r in train_rows if r["label"] == 1 and r.get("family")],
                          [r for r in load_mage(args.mage_dir, "test") if r["label"] == 1], info)
    evaluate_and_save("text", tag, score_fn, val, test, perturbations, extra, info)


def build_attribution(train_rows, test_rows, info, save_name="text_attrib"):
    """Which LLM family wrote it? TF-IDF + multinomial LR over the 8 MAGE families (AI texts only)."""
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    tr = [r for r in train_rows if r["family"] not in ("human", "other")]
    te = [r for r in test_rows if r["family"] not in ("human", "other")]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100_000, sublinear_tf=True, dtype=np.float32)
    clf = LogisticRegression(max_iter=2000, C=4.0)
    clf.fit(vec.fit_transform([r["text"] for r in tr]), [r["family"] for r in tr])
    pred = clf.predict(vec.transform([r["text"] for r in te]))
    y = [r["family"] for r in te]
    labels = list(clf.classes_)
    info["attribution"] = {"classes": labels, "accuracy": float(accuracy_score(y, pred)),
                           "macro_f1": float(f1_score(y, pred, average="macro")),
                           "chance": 1.0 / len(labels), "n_test": len(te),
                           "confusion": confusion_matrix(y, pred, labels=labels).tolist()}
    print(f"[attribution] {len(labels)} families: accuracy={info['attribution']['accuracy']:.3f} "
          f"macro-F1={info['attribution']['macro_f1']:.3f} (chance {1 / len(labels):.3f})")
    joblib.dump((vec, clf), os.path.join(CKPT_DIR, f"{save_name}.joblib"))


if __name__ == "__main__":
    main()
