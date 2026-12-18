"""Builds everything the forensic analyses need, and measures how well each part works (for the paper).

    python scripts/build_forensics.py --parts image text audio video

image : trust bank (ResNet-18 features), generator attribution (7 GenImage generators), signal reference ranges,
        trust-check experiment (unseen generators via the SD1.5-only model) and region localisation experiment
text  : trust bank, signal ranges, trust-check experiment (unseen GPT-4), sentence localisation experiment
audio : trust bank (wav2vec features), attack attribution (ASVspoof A01-A06) incl. open-set behaviour on unseen
        attacks, signal ranges, trust-check experiment (room echo / laptop mic), time localisation experiment
video : lip-sync / voice-consistency thresholds and detection experiment on GRID (real vs. constructed fakes)
Outputs: checkpoints/trust_*.npz, checkpoints/*_attrib*.joblib, results/forensics/reference.json,
         results/forensics/<part>.json
"""
import argparse
import glob
import json
import os
import random
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from mirage import signals as S  # noqa: E402
from mirage import trust as T  # noqa: E402
from mirage.common import CKPT_DIR, RESULTS_DIR, get_device  # noqa: E402

OUT = os.path.join(RESULTS_DIR, "forensics")
rng = random.Random(0)


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump(obj, f, indent=2, default=float)


def update_reference(modality, values_h, values_a, extra=None):
    """Quantiles of every signal for genuine (h) and AI (a) inputs + how well it separates them (AUC)."""
    from sklearn.metrics import roc_auc_score

    ref = S.load_reference()
    ref[modality] = ref.get(modality, {})
    for k in values_h[0]:
        h = np.array([v[k] for v in values_h if k in v], dtype=float)
        a = np.array([v[k] for v in values_a if k in v], dtype=float)
        if len(h) < 10 or len(a) < 10:
            continue
        auc = roc_auc_score([0] * len(h) + [1] * len(a), np.r_[h, a])
        q = lambda x: {f"q{p}": float(np.percentile(x, p)) for p in (10, 25, 50, 75, 90)}  # noqa: E731
        ref[modality][k] = {"human": q(h), "ai": q(a), "auc": float(max(auc, 1 - auc))}
    ref[modality].update(extra or {})
    os.makedirs(OUT, exist_ok=True)
    with open(S.REF_PATH, "w") as f:
        json.dump(ref, f, indent=2)


def selective(y, p, trusted, conf):
    """Error rate of confident verdicts with and without the trust check (selective prediction)."""
    from mirage.system import verdict

    v = np.array([verdict(x, conf) for x in p])
    pred = np.where(v == "likely synthetic", 1, np.where(v == "likely authentic", 0, -1))
    conf_mask = pred >= 0
    keep = conf_mask & trusted
    err = lambda m: float(np.mean(pred[m] != y[m])) if m.any() else float("nan")  # noqa: E731
    return {"n": int(len(y)), "decided_without_trust": float(conf_mask.mean()),
            "error_without_trust": err(conf_mask), "decided_with_trust": float(keep.mean()),
            "error_with_trust": err(keep), "flagged_by_trust": float(1 - trusted.mean()),
            "false_accusations_without": int(np.sum((pred == 1) & (y == 0))),
            "false_accusations_with": int(np.sum((pred == 1) & (y == 0) & trusted))}


# ============================================================================= image
def part_image(args):
    from PIL import Image
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    from mirage.image_detector import GENIMAGE_GENERATORS, index_genimage
    from mirage.system import _calibration, load_image, verdict

    tag = args.image_tag
    br = load_image(tag, get_device())
    T_, conf = _calibration("image", tag)
    tr, te = index_genimage(os.path.join(ROOT, "data", "genimage"), "train"), \
        index_genimage(os.path.join(ROOT, "data", "genimage"), "val")
    emb = lambda paths: np.stack([br.embed(Image.open(p).convert("RGB")) for p in paths])  # noqa: E731
    n = args.n
    train_real = rng.sample(tr["Real"], n)
    train_fake = {g: rng.sample(tr[g], n // 2) for g in GENIMAGE_GENERATORS}
    val_real = rng.sample(te["Real"], n // 2)
    val_fake = [p for g in GENIMAGE_GENERATORS for p in rng.sample(te[g], n // 14)]
    print("image: embedding reference data ...")
    E_tr = np.concatenate([emb(train_real)] + [emb(v) for v in train_fake.values()])
    E_val = np.concatenate([emb(val_real), emb(val_fake)])
    T.save_bank(T.build_bank(E_tr, E_val), "image", tag)

    # attribution (which generator?)
    Xa = np.concatenate([emb(train_fake[g]) for g in GENIMAGE_GENERATORS])
    ya = sum([[g] * len(train_fake[g]) for g in GENIMAGE_GENERATORS], [])
    clf = LogisticRegression(max_iter=3000, C=1.0).fit(Xa, ya)
    test = {g: rng.sample(te[g], min(200, len(te[g]))) for g in GENIMAGE_GENERATORS}
    Xt = np.concatenate([emb(test[g]) for g in GENIMAGE_GENERATORS])
    yt = sum([[g] * len(test[g]) for g in GENIMAGE_GENERATORS], [])
    pred = clf.predict(Xt)
    names = {"SD15": "Stable Diffusion 1.5", "ADM": "ADM (OpenAI diffusion)", "BigGAN": "BigGAN (GAN)",
             "GLIDE": "GLIDE (OpenAI)", "Midjourney": "Midjourney", "VQDM": "VQDM", "Wukong": "Wukong (Huawei)"}
    import joblib

    joblib.dump({"clf": clf, "classes": list(clf.classes_), "names": names},
                os.path.join(CKPT_DIR, f"image_attrib_{tag}.joblib"))
    attrib = {"classes": list(clf.classes_), "accuracy": accuracy_score(yt, pred),
              "macro_f1": f1_score(yt, pred, average="macro"), "chance": 1 / 7,
              "confusion": confusion_matrix(yt, pred, labels=list(clf.classes_)).tolist()}
    print(f"image attribution: accuracy {attrib['accuracy']:.3f}  macro-F1 {attrib['macro_f1']:.3f}")

    # signal reference ranges
    sig = lambda paths: [S.image_signals(Image.open(p).convert("RGB"), open(p, "rb").read())[0] for p in paths]  # noqa
    update_reference("image", sig(val_real[:400]), sig(val_fake[:400]))

    # trust-check experiment: the SD1.5-only model meets unseen generators
    exp = {}
    sd = "resnet18_genimage_SD15"
    if os.path.exists(os.path.join(CKPT_DIR, f"image_{sd}.pt")):
        b2 = load_image(sd, get_device())
        t2, c2 = _calibration("image", sd)
        E2 = np.stack([b2.embed(Image.open(p).convert("RGB")) for p in rng.sample(tr["Real"], n // 2) + rng.sample(tr["SD15"], n // 2)])
        V2 = np.stack([b2.embed(Image.open(p).convert("RGB")) for p in rng.sample(te["Real"], n // 4) + rng.sample(te["SD15"], n // 4)])
        bank = T.build_bank(E2, V2)
        fam = lambda e: T._knn_distance(bank["bank"], e, False) <= bank["threshold"]  # noqa: E731
        for g in GENIMAGE_GENERATORS:
            paths = rng.sample(te["Real"], 150) + rng.sample(te[g], 150)
            y = np.array([0] * 150 + [1] * 150)
            ims = [Image.open(p).convert("RGB") for p in paths]
            z = np.concatenate([b2.score_many(ims[i:i + 32]) for i in range(0, len(ims), 32)])
            p = 1 / (1 + np.exp(-z / t2))
            familiar = np.array([fam(b2.embed(im)) for im in ims])
            stable = np.array([all(verdict(1 / (1 + np.exp(-b2(v) / t2)), c2) == verdict(pp, c2)
                                   for v in T.image_variants(im).values()) for im, pp in zip(ims, p)])
            exp[g] = {"familiarity": selective(y, p, familiar, c2), "stability": selective(y, p, stable, c2),
                      "both": selective(y, p, familiar & stable, c2)}
            for k, e in exp[g].items():
                print(f"  trust exp {g:10s} {k:11s} err {e['error_without_trust']:.3f} -> {e['error_with_trust']:.3f} "
                      f"(flagged {e['flagged_by_trust']:.2f})")

    # localisation experiment: paste one native-resolution cell of an AI image into a real photo (a local edit).
    # Region score = logit of the cell crop; "gap" = best cell minus the median cell (how much one region stands out).
    def cells(w, h):
        return [(c * w // 3, r * h // 3, (c + 1) * w // 3, (r + 1) * h // 3) for r in range(3) for c in range(3)]

    def gap(im):
        z = br.score_many([im.crop(bb) for bb in cells(*im.size)])
        return z, float(z.max() - np.median(z))

    hits, gaps_edit, gaps_real, full_edit = 0, [], [], []
    for i in range(150):
        fk = Image.open(rng.choice(test[rng.choice(GENIMAGE_GENERATORS)])).convert("RGB")
        real = Image.open(rng.choice(te["Real"])).convert("RGB").resize(fk.size)
        k = rng.randrange(9)
        bb = cells(*fk.size)[k]
        real.paste(fk.crop(bb), bb[:2])
        z, g = gap(real)
        hits += int(np.argmax(z) == k)
        gaps_edit.append(g)
        full_edit.append(1 / (1 + np.exp(-br(real) / T_)))
    for p in rng.sample(te["Real"], 300):
        gaps_real.append(gap(Image.open(p).convert("RGB"))[1])
    from sklearn.metrics import roc_auc_score

    thr = float(np.percentile(gaps_real, 95))
    loc = {"top1_region_accuracy": hits / 150, "chance": 1 / 9, "n": 150,
           "whole_image_flags_edit": float(np.mean(np.array(full_edit) >= 0.5)),
           "gap_auc_edit_vs_real": float(roc_auc_score([1] * 150 + [0] * len(gaps_real), gaps_edit + gaps_real)),
           "gap_threshold": thr, "edits_flagged_at_threshold": float(np.mean(np.array(gaps_edit) > thr))}
    update_reference("image", [{}], [{}], {"region_gap_threshold": thr})
    print(f"image localisation: right region {loc['top1_region_accuracy']:.2f} (chance 0.11); "
          f"local-edit flag AUC {loc['gap_auc_edit_vs_real']:.3f}, flags {loc['edits_flagged_at_threshold']:.2f} "
          f"of edits at 5% false alarms; whole-image detector flags {loc['whole_image_flags_edit']:.2f}")
    save("image", {"tag": tag, "attribution": attrib, "trust_experiment_sd15_model": exp, "localisation": loc})


# ============================================================================= text
def part_text(args):
    from mirage.system import _calibration, load_text, verdict
    from mirage.text_detector import balance, load_mage

    tag = args.text_tag
    br = load_text(tag, get_device())
    T_, conf = _calibration("text", tag)
    tr = load_mage(os.path.join(ROOT, "data", "mage"), "train", args.n // 2, 1)
    va = load_mage(os.path.join(ROOT, "data", "mage"), "valid", args.n // 4, 1)
    sparse = br.kind == "tfidf"
    embs = lambda rows: [br.embed(r["text"]) for r in rows]  # noqa: E731
    print("text: embedding reference data ...")
    if sparse:
        import scipy.sparse as sp

        bank = T.build_bank(sp.vstack(embs(tr)).tocsr(), embs(va), sparse=True)
    else:
        bank = T.build_bank(np.stack(embs(tr)), embs(va))
    T.save_bank(bank, "text", tag)
    fam = T.Familiarity("text", tag)

    test = load_mage(os.path.join(ROOT, "data", "mage"), "test", 400, 2)
    update_reference("text", [S.text_signals(r["text"]) for r in test if r["label"] == 0],
                     [S.text_signals(r["text"]) for r in test if r["label"] == 1])

    exp = {}
    for name, rows in (("MAGE test (seen models)", test),
                       ("unseen GPT-4 + unseen domains", load_mage(os.path.join(ROOT, "data", "mage"), "test_ood_set_gpt")),
                       ("unseen GPT-4, paraphrased", load_mage(os.path.join(ROOT, "data", "mage"), "test_ood_set_gpt_para"))):
        rows = balance(rows, 3, 300)
        y = np.array([r["label"] for r in rows])
        z = np.concatenate([br.score_many([r["text"] for r in rows[i:i + 64]]) for i in range(0, len(rows), 64)])
        p = 1 / (1 + np.exp(-z / T_))
        familiar = np.array([fam(br.embed(r["text"]))[0] for r in rows])
        stable = []
        for r, pp in zip(rows, p):
            vs = list(T.text_variants(r["text"]).values())
            pv = 1 / (1 + np.exp(-np.asarray(br.score_many(vs)) / T_)) if vs else []
            stable.append(all(verdict(x, conf) == verdict(pp, conf) for x in pv))
        stable = np.array(stable)
        exp[name] = {"familiarity": selective(y, p, familiar, conf), "stability": selective(y, p, stable, conf),
                     "both": selective(y, p, familiar & stable, conf)}
        for k, e in exp[name].items():
            print(f"  trust exp {name:32s} {k:11s} err {e['error_without_trust']:.3f} -> {e['error_with_trust']:.3f} "
                  f"(flagged {e['flagged_by_trust']:.2f})")

    # localisation: human paragraph + AI paragraph; are the AI sentences ranked higher?
    from sklearn.metrics import roc_auc_score

    hum = [r["text"] for r in test if r["label"] == 0 and len(S.sentences(r["text"])) >= 4]
    ai = [r["text"] for r in test if r["label"] == 1 and len(S.sentences(r["text"])) >= 4]
    aucs, ys, ps = [], [], []
    for i in range(min(150, len(hum), len(ai))):
        sh, sa = S.sentences(hum[i])[:5], S.sentences(ai[i])[:5]
        order = rng.random() < 0.5
        sents = sh + sa if order else sa + sh
        lab = [0] * len(sh) + [1] * len(sa) if order else [1] * len(sa) + [0] * len(sh)
        wins = [(k, k + 3) for k in range(len(sents) - 2)]
        z = br.score_many([" ".join(sents[a:b]) for a, b in wins])
        per = [np.mean([z[k] for k, (a, b) in enumerate(wins) if a <= j < b]) for j in range(len(sents))]
        aucs.append(roc_auc_score(lab, per))
        ys += lab
        ps += list(per)
    loc = {"mean_per_document_auc": float(np.mean(aucs)), "pooled_sentence_auc": float(roc_auc_score(ys, ps)),
           "n_documents": len(aucs)}
    print(f"text localisation: sentence AUC {loc['mean_per_document_auc']:.3f}")
    info = json.load(open(os.path.join(RESULTS_DIR, "text", "tfidf_mage.json"))).get("info", {})
    save("text", {"tag": tag, "attribution": info.get("attribution"), "trust_experiment": exp, "localisation": loc})


# ============================================================================= audio
def part_audio(args):
    import soundfile as sf
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

    from mirage.audio_detector import PERTURBATIONS, SR, read_asvspoof, read_full
    from mirage.system import _calibration, load_audio, verdict

    tag = args.audio_tag
    br = load_audio(tag, get_device())
    T_, conf = _calibration("audio", tag)
    LA = os.path.join(ROOT, "data", "LA")
    train, dev, ev = (read_asvspoof(LA, s) for s in ("train", "dev", "eval"))
    rng.shuffle(train), rng.shuffle(dev), rng.shuffle(ev)
    emb = lambda paths: np.stack([br.embed(p) for p in paths])  # noqa: E731
    print("audio: embedding reference data ...")
    E_tr = emb([p for p, _, _ in train[: args.n]])
    E_val = emb([p for p, _, _ in dev[: args.n // 2]])
    T.save_bank(T.build_bank(E_tr, E_val), "audio", tag)
    fam = T.Familiarity("audio", tag)

    # attribution: which spoofing system (A01-A06)?  + open-set: unseen eval attacks
    by = {}
    for p, y, s in train:
        if y == 1 and len(by.setdefault(s, [])) < 250:
            by[s].append(p)
    X = np.concatenate([emb(v) for v in by.values()])
    yl = sum([[k] * len(v) for k, v in by.items()], [])
    clf = LogisticRegression(max_iter=3000, C=0.5).fit(X, yl)
    dv = {}
    for p, y, s in dev:
        if y == 1 and len(dv.setdefault(s, [])) < 100:
            dv[s].append(p)
    Xd = np.concatenate([emb(v) for v in dv.values()])
    yd = sum([[k] * len(v) for k, v in dv.items()], [])
    pred = clf.predict(Xd)
    known_ev = {"A16": "A04", "A19": "A06"}  # eval attacks that reuse a training system
    ev_by = {}
    for p, y, s in ev:
        if y == 1 and len(ev_by.setdefault(s, [])) < 60:
            ev_by[s].append(p)
    open_set = {}
    for s, paths in sorted(ev_by.items()):
        pr = clf.predict_proba(emb(paths))
        top = np.array(clf.classes_)[pr.argmax(1)]
        unknown = pr.max(1) < 0.4
        open_set[s] = {"said_unknown": float(unknown.mean()),
                       "correct_if_known": float(np.mean(top == known_ev[s])) if s in known_ev else None}
    import joblib

    from mirage.forensics import AUDIO_ATTACKS

    joblib.dump({"clf": clf, "classes": list(clf.classes_), "names": AUDIO_ATTACKS},
                os.path.join(CKPT_DIR, f"audio_attrib_{tag}.joblib"))
    attrib = {"classes": list(clf.classes_), "accuracy_dev": accuracy_score(yd, pred),
              "macro_f1_dev": f1_score(yd, pred, average="macro"), "chance": 1 / 6, "open_set_eval": open_set}
    print(f"audio attribution (dev, A01-A06): accuracy {attrib['accuracy_dev']:.3f}")

    bona = [p for p, y, _ in ev if y == 0][:300]
    spoof = [p for p, y, _ in ev if y == 1][:300]
    update_reference("audio", [S.audio_signals(p) for p in bona], [S.audio_signals(p) for p in spoof])

    # trust-check experiment under recording shift
    exp = {}
    tmp = tempfile.mkdtemp()
    items = [(p, 0) for p in bona[:150]] + [(p, 1) for p in spoof[:150]]
    for cond in ("clean", "room_echo", "laptop_mic", "noise_10dB"):
        y, ps, tr_, st_ = [], [], [], []
        for i, (p, lab) in enumerate(items):
            if cond != "clean":
                w = PERTURBATIONS[cond](read_full(p, False), i)
                p = os.path.join(tmp, f"{i}.wav")
                sf.write(p, w, SR)
            pp = 1 / (1 + np.exp(-br(p) / T_))
            ps.append(pp)
            tr_.append(fam(br.embed(p))[0])
            vs = T.audio_variants(p)
            if "_reference" in vs:
                os.remove(vs.pop("_reference"))
            st_.append(all(verdict(1 / (1 + np.exp(-br(v) / T_)), conf) == verdict(pp, conf) for v in vs.values()))
            for v in vs.values():
                os.remove(v)
            y.append(lab)
        y, ps, fa, st = np.array(y), np.array(ps), np.array(tr_), np.array(st_)
        exp[cond] = {"familiarity": selective(y, ps, fa, conf), "stability": selective(y, ps, st, conf),
                     "both": selective(y, ps, fa & st, conf)}
        for k, e in exp[cond].items():
            print(f"  trust exp {cond:12s} {k:11s} err {e['error_without_trust']:.3f} -> {e['error_with_trust']:.3f} "
                  f"(flagged {e['flagged_by_trust']:.2f})")

    # localisation: bona fide + spoof concatenated (partial spoof); do the spoof windows score higher?
    aucs = []
    for i in range(80):
        a = read_full(bona[i], True)
        b = read_full(spoof[i], True)
        a, b = np.resize(a, 6 * SR), np.resize(b, 6 * SR)
        first_fake = i % 2 == 0
        w = np.concatenate([b, a] if first_fake else [a, b]).astype(np.float32)
        p = os.path.join(tmp, f"loc{i}.wav")
        sf.write(p, w, SR)
        segs = br.segments(p)
        lab = [int((s[0] + s[1]) / 2 < 6.0) if first_fake else int((s[0] + s[1]) / 2 >= 6.0) for s in segs]
        if 0 < sum(lab) < len(lab):
            aucs.append(roc_auc_score(lab, [s[2] for s in segs]))
    loc = {"mean_window_auc": float(np.mean(aucs)), "n": len(aucs)}
    print(f"audio localisation: window AUC {loc['mean_window_auc']:.3f}")

    vc = voice_calibration(br, dev, tempfile.mkdtemp())
    save("audio", {"tag": tag, "attribution": attrib, "trust_experiment": exp, "localisation": loc,
                   "voice_consistency": vc})


def voice_calibration(br, dev, tmp, n=80):
    """Same-voice threshold. 'same' = two DIFFERENT utterances of one speaker joined (a realistic clip of one
    person), 'spliced' = utterances of two different speakers joined. Threshold = 5th percentile of 'same'."""
    import soundfile as sf
    from sklearn.metrics import roc_auc_score

    from mirage.audio_detector import SR, read_full
    from mirage.consistency import voice_consistency

    if not SPEAKER:
        for f in glob.glob(os.path.join(ROOT, "data", "LA", "ASVspoof2019_LA_cm_protocols", "*.txt")):
            for line in open(f):
                parts = line.split()
                if len(parts) >= 2:
                    SPEAKER[parts[1]] = parts[0]
    spk = {}
    for p, y, _ in dev:
        if y == 0:
            spk.setdefault(_speaker(p), []).append(p)
    pairs = [v for v in spk.values() if len(v) >= 2]
    rng = np.random.default_rng(0)
    same, spliced = [], []
    for i in range(min(n, len(pairs) * 4)):
        s1 = pairs[i % len(pairs)]
        s2 = pairs[(i + 1 + rng.integers(len(pairs) - 1)) % len(pairs)]
        a, b = rng.choice(len(s1), 2, replace=False)
        wa, wb, wc = read_full(s1[a], True), read_full(s1[b], True), read_full(s2[0], True)
        for name, w in (("same", np.r_[np.resize(wa, 5 * SR), np.resize(wb, 5 * SR)]),
                        ("spliced", np.r_[np.resize(wa, 5 * SR), np.resize(wc, 5 * SR)])):
            p = os.path.join(tmp, f"vc{i}{name}.wav")
            sf.write(p, w.astype(np.float32), SR)
            v = voice_consistency(br.segments(p))
            os.remove(p)
            if v is not None:
                (same if name == "same" else spliced).append(v)
    same, spliced = np.array(same, dtype=float), np.array(spliced, dtype=float)
    thr = float(np.percentile(same, 5))
    vc = {"threshold": thr, "n_same": len(same), "n_spliced": len(spliced),
          "auc": float(roc_auc_score([1] * len(same) + [0] * len(spliced), np.r_[same, spliced])),
          "spliced_detected_at_threshold": float(np.mean(spliced < thr)),
          "same_flagged_at_threshold": float(np.mean(same < thr))}
    print(f"voice consistency: AUC {vc['auc']:.3f}, threshold {thr:.3f}, spliced caught {vc['spliced_detected_at_threshold']:.2f}")
    update_reference("video", [{}], [{}], {"voice_sim_threshold": thr})
    return vc


def _speaker(path):
    """ASVspoof speaker id from the protocol file mapping (falls back to the file name)."""
    return SPEAKER.get(os.path.basename(path).rsplit(".", 1)[0], os.path.basename(path)[:7])


SPEAKER = {}


def part_voice(args):
    from mirage.audio_detector import read_asvspoof
    from mirage.system import load_audio

    dev = read_asvspoof(os.path.join(ROOT, "data", "LA"), "dev")
    br = load_audio(args.audio_tag, get_device())
    vc = voice_calibration(br, dev, tempfile.mkdtemp())
    save("voice", dict(vc, tag=args.audio_tag))


# ============================================================================= video (GRID)
def part_video(args):
    import soundfile as sf
    from sklearn.metrics import roc_auc_score

    from mirage import consistency as C
    from mirage.media import audio_envelope, extract_audio, read_frames

    fps, sr = 25.0, 16000
    out, thr_scores, wer_thr = {}, None, None
    for spk_i, spk in enumerate(args.grid_speakers):
        files = sorted(glob.glob(os.path.join(ROOT, "data", "grid", spk, "*.mpg")))[: args.grid_clips]
        clips = []
        for f in files:
            fr, t, _ = read_frames(f, fps=fps)
            m, _, found = C.face_tracks(fr)
            w = extract_audio(f)
            wav, _ = sf.read(w, dtype="float32")
            os.remove(w)
            clips.append((C._fill(m), wav, len(t)))
        groups = [clips[i:i + 4] for i in range(0, len(clips) - 3, 4)]  # ~12 s videos

        def vid(g):
            return (np.concatenate([c[0][:c[2]] for c in g]),
                    np.concatenate([np.resize(c[1], int(c[2] / fps * sr)) for c in g]))

        res = {k: [] for k in ("real", "audio 200 ms late", "audio 400 ms late", "audio from another recording")}

        def truth(i0):
            out = []
            for f in files[i0:i0 + 4]:
                al = f.replace(f"/{spk}/", f"/alignments/{spk}/").replace(".mpg", ".align")
                out += [ln.split()[2] for ln in open(al) if ln.split()[2] != "sil"]
            return out

        wers = {"correct transcript": [], "one word changed per sentence": [], "transcript of another video": []}
        swap = {"one": "two", "two": "three", "three": "four", "four": "five", "five": "six", "six": "seven",
                "seven": "eight", "eight": "nine", "nine": "zero", "zero": "one"}
        for gi, g in enumerate(groups):
            m, wav = vid(g)
            if args.asr:
                heard = C.transcribe(wav)
                tw = truth(4 * gi)
                edited = [swap.get(w, w) for w in tw]  # GRID sentences contain one digit each
                wers["correct transcript"].append(C.compare_transcripts(heard, " ".join(tw))["wer"])
                wers["one word changed per sentence"].append(C.compare_transcripts(heard, " ".join(edited))["wer"])
                wers["transcript of another video"].append(
                    C.compare_transcripts(heard, " ".join(truth(4 * ((gi + 3) % len(groups)))))["wer"])
            t = np.arange(len(m)) / fps
            other = np.resize(vid(groups[(gi + 3) % len(groups)])[1], len(wav))
            for name, a in (("real", wav),
                            ("audio 200 ms late", np.r_[np.zeros(int(.2 * sr), np.float32), wav][:len(wav)]),
                            ("audio 400 ms late", np.r_[np.zeros(int(.4 * sr), np.float32), wav][:len(wav)]),
                            ("audio from another recording", other)):
                res[name].append(C.lip_sync(m, audio_envelope(a, sr, t, win=0.06), fps))
        r = np.array(res["real"])
        if spk_i == 0:  # calibrate on the first speaker: threshold = 10th percentile of genuine videos
            thr_scores = float(np.percentile(r[:, 0], 10))
        row = {"n_videos": len(groups)}
        for k, v in res.items():
            v = np.array(v)
            row[k] = {"mean_score": float(v[:, 0].mean()), "median_offset_s": float(np.median(v[:, 1])),
                      "flagged": float(np.mean(v[:, 0] < thr_scores))}
            if k != "real":
                row[k]["auc_vs_real"] = float(roc_auc_score([1] * len(r) + [0] * len(v), np.r_[r[:, 0], v[:, 0]]))
        if args.asr:
            if spk_i == 0:
                wer_thr = float(np.percentile(wers["correct transcript"], 95))
            row["transcript_check"] = {k: {"median_wer": float(np.median(v)), "flagged": float(np.mean(np.array(v) > wer_thr))}
                                       for k, v in wers.items()}
            for k in list(wers)[1:]:
                row["transcript_check"][k]["auc_vs_correct"] = float(roc_auc_score(
                    [0] * len(wers["correct transcript"]) + [1] * len(wers[k]), wers["correct transcript"] + wers[k]))
        out[spk] = row
        print(spk, json.dumps(row, default=float))
    extra = {"lip_sync_threshold": thr_scores}
    if args.asr:
        extra["wer_threshold"] = wer_thr
    # how often the photo detector wrongly flags genuine low-resolution GRID frames (why MIN_VIDEO_SIDE exists)
    from PIL import Image

    from mirage.system import _calibration, load_image

    br = load_image(args.image_tag, get_device())
    t_img = _calibration("image", args.image_tag)[0]
    flags = []
    for f in sorted(glob.glob(os.path.join(ROOT, "data", "grid", args.grid_speakers[-1], "*.mpg")))[:60]:
        fr, _, _ = read_frames(f, fps=2.0)
        z = br.score_many([Image.fromarray(x) for x in fr[:4]])
        flags.append(float(np.median(1 / (1 + np.exp(-np.asarray(z) / t_img)))) >= 0.5)
    update_reference("video", [{}], [{}], extra)
    save("video", dict(extra, calibrated_on=args.grid_speakers[0], per_speaker=out,
                       photo_detector_on_genuine_grid_frames={"flagged_as_ai": float(np.mean(flags)), "n_videos": len(flags),
                                                              "frame_size": "360x288"}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["image", "text", "audio", "voice", "video"])
    ap.add_argument("--image-tag", default="resnet18_genimage_all")
    ap.add_argument("--text-tag", default="tfidf_mage")
    ap.add_argument("--audio-tag", default="w2v_ens")
    ap.add_argument("--grid-speakers", nargs="+", default=["s1", "s4"])
    ap.add_argument("--grid-clips", type=int, default=120)
    ap.add_argument("--asr", type=int, default=1, help="also evaluate the transcript check (Whisper-tiny)")
    ap.add_argument("--n", type=int, default=1400, help="reference-bank size per modality")
    args = ap.parse_args()
    for p in args.parts:
        globals()[f"part_{p}"](args)


if __name__ == "__main__":
    main()
