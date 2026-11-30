"""Protocol 3: external validation of the Protocol 1 checkpoints on OCTDL (no retraining). See PROTOCOL_3.md.

Usage: python external.py --root data/octdl
  (expects data/octdl/OCTDL_labels.csv and the images extracted under data/octdl/img/OCTDL/<DISEASE>/)
Writes results/external_*_probs.npy, results/external_results.json, results/EXTERNAL.md
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, confusion_matrix

from train import build, predict

R = Path("results")
CLASSES = ["CNV", "DME", "drusen", "normal"]
B, SEED = 2000, 42


def label(row):
    """Fixed mapping from PROTOCOL_3.md; None = excluded.

    >>> from types import SimpleNamespace as R
    >>> [label(R(disease=d, subcategory=s, condition=c)) for d, s, c in
    ...  [("AMD", "late", "MNV"), ("AMD", "early", "drusen"), ("AMD", "intermediate", "MNV_suspected"),
    ...   ("DME", "", "ME"), ("NO", "", "NO"), ("ERM", "", "ERM")]]
    [0, 2, None, 1, 3, None]
    """
    if row.disease == "AMD" and row.subcategory == "late" and row.condition == "MNV":
        return 0
    if row.disease == "AMD" and row.subcategory == "early" and row.condition == "drusen":
        return 2
    if row.disease == "DME":
        return 1
    if row.disease == "NO":
        return 3
    return None


def load(paths, mode):
    assert mode in ("crop", "pad"), "mode must be 'crop' or 'pad'"
    out = []
    for p in paths:
        im = Image.open(p).convert("L")
        w, h = im.size
        if mode == "crop":                      # primary: centre square on the short side
            s = min(w, h); l, t = (w - s) // 2, (h - s) // 2
            im = im.crop((l, t, l + s, t + s))
        else:                                   # sensitivity: pad whole image to a square
            s = max(w, h); sq = Image.new("L", (s, s), 0)
            sq.paste(im, ((s - w) // 2, (s - h) // 2)); im = sq
        out.append(np.asarray(im.resize((224, 224), Image.BILINEAR)))
    return np.stack(out)


def point(y, p):
    assert p.shape == (len(y), 4) and np.allclose(p.sum(1), 1, atol=1e-3), "p must be (n, 4) probabilities"
    pred = p.argmax(1); yd = (y != 3); pd_ = (pred != 3)
    _, _, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2, 3], average="macro", zero_division=0)
    present = sorted(set(y))
    return dict(
        disease_auroc=roc_auc_score(yd.astype(int), 1 - p[:, 3]),
        disease_sensitivity=float(pd_[yd].mean()), disease_specificity=float((~pd_[~yd]).mean()),
        macro_auroc=float(np.mean([roc_auc_score((y == k).astype(int), p[:, k]) for k in present])),
        accuracy=float((pred == y).mean()), macro_f1=float(f1),
        **{f"{c}_sensitivity": float((pred[y == k] == k).mean()) for k, c in enumerate(CLASSES) if k in present})


def cluster_ci(y, p, groups):
    """Patient-level cluster bootstrap: resample patients, keep all their images."""
    rng = np.random.default_rng(SEED)
    ug = np.unique(groups); rows = {g: np.where(groups == g)[0] for g in ug}
    vals = {k: [] for k in ["disease_auroc", "disease_sensitivity", "disease_specificity", "macro_auroc"]}
    for _ in range(B):
        idx = np.concatenate([rows[g] for g in rng.choice(ug, len(ug), replace=True)])
        if len(np.unique(y[idx])) < 4:
            continue
        m = point(y[idx], p[idx])
        for k in vals:
            vals[k].append(m[k])
    return {k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in vals.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/octdl")
    a = ap.parse_args()
    root = Path(a.root)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    df = pd.read_csv(root / "OCTDL_labels.csv")
    df["y"] = df.apply(label, axis=1)
    files = {p.stem: p for p in (root / "img").rglob("*.jpg")}
    df["path"] = df.file_name.map(files)
    assert df.path.notna().all(), "missing image files"
    inc, exc = df[df.y.notna()].reset_index(drop=True), df[df.y.isna()].reset_index(drop=True)
    y = inc.y.astype(int).to_numpy(); groups = inc.patient_id.to_numpy()
    print("included", np.bincount(y, minlength=4), "patients", len(np.unique(groups)), "excluded", len(exc), flush=True)

    R.mkdir(exist_ok=True)
    internal = json.load(open(R / "metrics.json")) if (R / "metrics.json").exists() else {}
    res = dict(n_included=int(len(y)), class_counts=np.bincount(y, minlength=4).tolist(),
               n_patients=int(len(np.unique(groups))), n_excluded=int(len(exc)), models={})
    for name in ["dinov2_vits14", "resnet18"]:
        model = build(name).to(dev)
        model.load_state_dict(torch.load(R / f"{name}_best.pt", map_location=dev))
        res["models"][name] = {}
        for mode in ["crop", "pad"]:
            p = predict(model, load(inc.path, mode), dev)
            np.save(R / f"external_{name}_{mode}_probs.npy", p)
            m = point(y, p); m["ci95"] = cluster_ci(y, p, groups)
            m["confusion"] = confusion_matrix(y, p.argmax(1), labels=[0, 1, 2, 3]).tolist()
            if mode == "crop":  # descriptive: what the model calls diseases it never saw
                pe = predict(model, load(exc.path, mode), dev).argmax(1)
                m["excluded_called"] = {d: {CLASSES[k]: int(((exc.disease == d).to_numpy() & (pe == k)).sum()) for k in range(4)}
                                        for d in sorted(exc.disease.unique())}
                m["excluded_called"]["AMD (MNV suspected)"] = m["excluded_called"].pop("AMD", {})
            res["models"][name][mode] = m
            print(name, mode, {k: round(v, 3) for k, v in m.items() if isinstance(v, float)}, flush=True)
        if name in internal:
            res["models"][name]["internal"] = dict(disease_auroc=internal[name]["disease_vs_normal"]["auroc"],
                                                   macro_auroc=internal[name]["macro_auroc"], accuracy=internal[name]["accuracy"])
    d = res["models"]["dinov2_vits14"]["crop"]
    verdict = ("generalises for disease vs normal" if d["ci95"]["disease_auroc"][0] >= 0.90
               else "does not generalise without adaptation")
    res["decision"] = dict(rule="DINOv2, centre crop: lower 95% CI of disease-vs-normal AUROC >= 0.90",
                           lower_ci=d["ci95"]["disease_auroc"][0], verdict=verdict)
    json.dump(res, open(R / "external_results.json", "w"), indent=2, default=float)

    f = lambda v, c: f"{v:.3f} ({c[0]:.3f}–{c[1]:.3f})"
    lines = ["# External validation on OCTDL (Protocol 3)", "",
             f"{len(y):,} images from {res['n_patients']} patients (CNV {res['class_counts'][0]}, DME {res['class_counts'][1]}, "
             f"drusen {res['class_counts'][2]}, normal {res['class_counts'][3]}); no retraining. 95% CIs: patient-level cluster bootstrap.", "",
             "| Model | Preprocessing | Disease vs normal AUROC (95% CI) | Sensitivity | Specificity | 4-class macro AUROC (95% CI) | Accuracy | Macro F1 |",
             "|---|---|---|---|---|---|---|---|"]
    for name, mm in res["models"].items():
        if "internal" in mm:
            i = mm["internal"]
            lines.append(f"| {name} | internal test (Protocol 1) | {i['disease_auroc']:.3f} | | | {i['macro_auroc']:.3f} | {i['accuracy']:.3f} | |")
        for mode in ["crop", "pad"]:
            m = mm[mode]
            lines.append(f"| {name} | external, {'centre crop (primary)' if mode == 'crop' else 'padded (sensitivity)'} | "
                         f"{f(m['disease_auroc'], m['ci95']['disease_auroc'])} | {m['disease_sensitivity']:.3f} | {m['disease_specificity']:.3f} | "
                         f"{f(m['macro_auroc'], m['ci95']['macro_auroc'])} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} |")
    lines += ["", f"**Pre-specified decision:** {res['decision']['rule']} → lower CI {res['decision']['lower_ci']:.3f}: **{verdict}**.", ""]
    for name, mm in res["models"].items():
        m = mm["crop"]
        lines += [f"## {name}, centre crop: confusion matrix (rows = truth, columns = prediction)", "",
                  "| | " + " | ".join(CLASSES) + " |", "|---|---|---|---|---|"]
        lines += [f"| {CLASSES[k]} | " + " | ".join(str(v) for v in row) + " |" for k, row in enumerate(m["confusion"])]
        lines += ["", "Per-class sensitivity: " + ", ".join(f"{c} {m[c + '_sensitivity']:.3f}" for c in CLASSES), "",
                  "What it calls diseases it was never trained on (descriptive):", "",
                  "| OCTDL label | " + " | ".join(CLASSES) + " |", "|---|---|---|---|---|"]
        lines += [f"| {dname} | " + " | ".join(str(v[c]) for c in CLASSES) + " |" for dname, v in m["excluded_called"].items()]
        lines.append("")
    (R / "EXTERNAL.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
