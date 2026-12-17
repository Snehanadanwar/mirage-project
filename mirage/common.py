"""Shared utilities for all MIRAGE branches: metrics, calibration, seeding, result I/O.

Label convention used everywhere in this project:
    1 = synthetic / AI-generated / spoofed
    0 = authentic / human / bona fide
Every detector outputs a single real-valued *logit* z; P(synthetic) = sigmoid(z / T),
where T is a temperature fitted on the validation split (post-hoc calibration).
"""
import json
import os
import random

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.environ.get("MIRAGE_RESULTS", os.path.join(ROOT, "results"))
CKPT_DIR = os.environ.get("MIRAGE_CKPT", os.path.join(ROOT, "checkpoints"))

# Fallback rule when no conformal thresholds are available: P(synthetic) inside this band -> "uncertain".
ABSTAIN_LOW, ABSTAIN_HIGH = 0.35, 0.65
# Target error level of the class-conditional conformal guarantee (alpha = 0.05 -> 95% coverage per class).
CONFORMAL_ALPHA = float(os.environ.get("MIRAGE_ALPHA", 0.05))


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def equal_error_rate(y, scores):
    """EER: operating point where false-acceptance rate equals false-rejection rate."""
    fpr, tpr, _ = roc_curve(y, scores)
    fnr = 1.0 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2.0)


def expected_calibration_error(y, p, n_bins=15):
    """ECE for a binary classifier, computed on the confidence of the predicted class."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=np.float64)
    pred = (p >= 0.5).astype(int)
    conf = np.where(pred == 1, p, 1.0 - p)  # in [0.5, 1]
    idx = np.minimum(((conf - 0.5) / 0.5 * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(ece)


def fit_conformal(y, p, alpha=CONFORMAL_ALPHA):
    """Class-conditional (Mondrian) split conformal prediction for a binary detector.

    Non-conformity score of label c for an input with P(synthetic)=p:  s_c = 1 - P(c).
    For each class c, q_c is the ceil((n_c+1)(1-alpha))/n_c empirical quantile of s_c over the
    calibration (validation) examples whose true label is c. At test time the prediction set is
    C(x) = {c : s_c(x) <= q_c}. If calibration and test data are exchangeable, then for EACH class
    P(true label in C(x) | y=c) >= 1 - alpha. In particular, authentic content is flagged as
    'synthetic' with certainty (C = {1}) at most alpha of the time: a bounded false-accusation rate.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=np.float64)
    q = {}
    for c in (0, 1):
        s = (1.0 - p[y == c]) if c == 1 else p[y == 0]
        n = len(s)
        if n == 0:
            q[c] = 1.0
            continue
        level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
        q[c] = float(np.quantile(s, level, method="higher"))
    return {"alpha": alpha, "q_authentic": q[0], "q_synthetic": q[1]}


def conformal_sets(p, conf):
    """Returns two boolean arrays: label 0 in set, label 1 in set."""
    p = np.asarray(p, dtype=np.float64)
    return p <= conf["q_authentic"], (1.0 - p) <= conf["q_synthetic"]


def conformal_verdict(p, conf):
    has0, has1 = conformal_sets(np.array([p]), conf)
    if has1[0] and not has0[0]:
        return "likely synthetic"
    if has0[0] and not has1[0]:
        return "likely authentic"
    return "uncertain"


def compute_metrics(y, logits, temperature=1.0, conformal=None):
    y = np.asarray(y).astype(int)
    z = np.asarray(logits, dtype=np.float64)
    p = expit(z / temperature)
    pred = (p >= 0.5).astype(int)
    confident = (p < ABSTAIN_LOW) | (p > ABSTAIN_HIGH)
    out = {
        "n": int(len(y)),
        "acc": accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "ece": expected_calibration_error(y, p),
        "coverage": confident.mean(),
        "selective_acc": (pred[confident] == y[confident]).mean() if confident.any() else float("nan"),
    }
    if conformal is not None:
        has0, has1 = conformal_sets(p, conformal)
        covered = np.where(y == 1, has1, has0)
        single = has0 ^ has1
        out["cp_coverage"] = covered.mean()                                   # P(true label in set)
        out["cp_coverage_authentic"] = covered[y == 0].mean() if (y == 0).any() else float("nan")
        out["cp_coverage_synthetic"] = covered[y == 1].mean() if (y == 1).any() else float("nan")
        out["cp_singleton_rate"] = single.mean()                              # decisiveness
        out["cp_false_accusation"] = (has1 & ~has0)[y == 0].mean() if (y == 0).any() else float("nan")
        out["cp_missed_synthetic"] = (has0 & ~has1)[y == 1].mean() if (y == 1).any() else float("nan")
    if len(np.unique(y)) == 2:
        out["auc"] = roc_auc_score(y, z)
        out["eer"] = equal_error_rate(y, z)
    else:
        out["auc"] = out["eer"] = float("nan")
    return {k: float(v) for k, v in out.items()}


def fit_temperature(y, logits):
    """Temperature scaling (Guo et al., 2017): minimise validation NLL over a single scalar T."""
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(logits, dtype=np.float64)

    def nll(log_t):
        p = np.clip(expit(z / np.exp(log_t)), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    res = minimize_scalar(nll, bounds=(-5, 5), method="bounded")
    return float(np.exp(res.x))


def save_json(obj, *path_parts):
    path = os.path.join(*path_parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    return path


def evaluate_and_save(modality, model_name, score_fn, val, test,
                      perturbations=None, extra_splits=None, extra_info=None):
    """Calibrate on `val`, evaluate on `test`, robustness conditions and extra splits; write JSON.

    score_fn(inputs) -> np.ndarray of logits. `val`/`test` are (inputs, labels) tuples.
    perturbations: {name: (inputs, labels)} perturbed versions of the test set.
    extra_splits:  {name: (inputs, labels)} e.g. cross-domain or per-attack test sets.
    """
    val_logits = score_fn(val[0])
    temperature = fit_temperature(val[1], val_logits)
    conformal = fit_conformal(val[1], expit(np.asarray(val_logits, dtype=np.float64) / temperature))
    test_logits = score_fn(test[0])
    payload = {
        "modality": modality,
        "model": model_name,
        "temperature": temperature,
        "conformal": conformal,
        "test": compute_metrics(test[1], test_logits, temperature, conformal),
        "test_uncalibrated": compute_metrics(test[1], test_logits, 1.0),
    }
    if perturbations:
        payload["robustness"] = {
            name: compute_metrics(lbl, score_fn(inp), temperature, conformal)
            for name, (inp, lbl) in perturbations.items()
        }
    if extra_splits:
        payload["extra_splits"] = {
            name: compute_metrics(lbl, score_fn(inp), temperature, conformal)
            for name, (inp, lbl) in extra_splits.items()
        }
    if extra_info:
        payload["info"] = extra_info
    path = save_json(payload, RESULTS_DIR, modality, f"{model_name}.json")
    # Per-sample test predictions (for ROC curves / reliability diagrams in the dashboard)
    save_json({"y": [int(v) for v in test[1]],
               "p": [round(float(v), 5) for v in expit(np.asarray(test_logits, dtype=np.float64) / temperature)]},
              RESULTS_DIR, modality, "preds", f"{model_name}.json")
    t = payload["test"]
    print(f"\n[{modality}/{model_name}] acc={t['acc']:.4f} f1={t['f1']:.4f} auc={t['auc']:.4f} "
          f"eer={t['eer']:.4f} ece={t['ece']:.4f} (T={temperature:.3f}) | conformal coverage="
          f"{t['cp_coverage']:.3f} false-accusation={t['cp_false_accusation']:.3f}  -> {path}")
    return payload

