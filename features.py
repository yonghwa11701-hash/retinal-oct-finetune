"""Protocol 2A: frozen DINOv2 and CLIP features + logistic regression, and CLIP zero-shot.

Usage: python features.py --data data/octmnist_224.npz
Writes results/features_*.npz (embeddings), results/features_results.csv, results/FEATURES.md
"""
import argparse, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from metrics import full_metrics, CLASSES

R = Path("results")
PROMPTS = ["choroidal neovascularization", "diabetic macular edema", "drusen", "a normal retina"]


def stratified_sample(y, n, seed):
    """Sorted indices of a class-stratified random sample of about n items (without replacement).

    >>> y = np.array([0] * 50 + [1] * 30 + [2] * 15 + [3] * 5)
    >>> np.bincount(y[stratified_sample(y, 20, 0)]).tolist()
    [10, 6, 3, 1]
    """
    assert 0 < n <= len(y), "n must be between 1 and len(y)"
    rng = np.random.default_rng(seed)
    idx = []
    for k in range(4):
        pool = np.where(y == k)[0]
        idx.append(rng.choice(pool, int(round(n * len(pool) / len(y))), replace=False))
    return np.sort(np.concatenate(idx))


def encoders(device):
    import timm, open_clip
    dino = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224).to(device).eval()
    clip, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="openai")
    clip = clip.to(device).eval()
    tok = open_clip.get_tokenizer("ViT-B-16")
    return dict(
        dinov2_vits14=dict(fn=lambda x: dino(x), mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        clip_vitb16=dict(fn=lambda x: clip.encode_image(x), mean=(0.48145466, 0.4578275, 0.40821073),
                         std=(0.26862954, 0.26130258, 0.27577711), clip=clip, tok=tok),
    )


@torch.no_grad()
def embed(enc, X, device, bs=256):
    mean = torch.tensor(enc["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(enc["std"], device=device).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(X), bs):
        x = torch.from_numpy(X[i:i + bs]).to(device).float().div_(255).unsqueeze(1).repeat(1, 3, 1, 1)
        out.append(enc["fn"]((x - mean) / std).float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/octmnist_224.npz")
    a = ap.parse_args()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    d = np.load(a.data)
    ytr_all, yva_all = d["train_labels"].ravel(), d["val_labels"].ravel()
    itr, iva = stratified_sample(ytr_all, 20000, 42), stratified_sample(yva_all, 2000, 42)
    Xtr, ytr = d["train_images"][itr], ytr_all[itr].astype(int)
    Xva, yva = d["val_images"][iva], yva_all[iva].astype(int)
    Xte, yte = d["test_images"], d["test_labels"].ravel().astype(int)
    print("sampled", len(ytr), len(yva), len(yte), np.bincount(ytr), flush=True)

    R.mkdir(exist_ok=True)
    rows, encs = [], encoders(device)
    for name, enc in encs.items():
        t0 = time.time()
        Ftr, Fva, Fte = embed(enc, Xtr, device), embed(enc, Xva, device), embed(enc, Xte, device)
        np.savez_compressed(R / f"features_{name}.npz", train=Ftr, val=Fva, test=Fte,
                            train_idx=itr, val_idx=iva)
        print(f"{name}: embedded in {time.time()-t0:.0f}s, dim {Ftr.shape[1]}", flush=True)
        sc = StandardScaler().fit(Ftr)
        best = None
        for C in [0.01, 0.1, 1, 10]:
            clf = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(Ftr), ytr)
            auc = roc_auc_score(yva, clf.predict_proba(sc.transform(Fva)), multi_class="ovr")
            print(f"  C={C}: val macro AUROC {auc:.4f}", flush=True)
            if best is None or auc > best[0]:
                best = (auc, C, clf)
        p = best[2].predict_proba(sc.transform(Fte))
        np.save(R / f"linprobe_{name}_test_probs.npy", p)
        rows.append(dict(method=f"{name} frozen + logistic regression (C={best[1]})", **full_metrics(yte, p)))

        if "clip" in enc:
            tokens = enc["tok"]([f"an OCT scan of the retina showing {t}" for t in PROMPTS]).to(device)
            with torch.no_grad():
                T = F.normalize(enc["clip"].encode_text(tokens).float(), dim=-1).cpu().numpy()
            I = Fte / np.linalg.norm(Fte, axis=1, keepdims=True)
            logits = 100 * I @ T.T
            pz = np.exp(logits - logits.max(1, keepdims=True)); pz /= pz.sum(1, keepdims=True)
            np.save(R / "clip_zeroshot_test_probs.npy", pz)
            rows.append(dict(method="CLIP ViT-B/16 zero-shot (text prompts, no training)", **full_metrics(yte, pz)))

    for m in ["dinov2_vits14", "resnet18"]:
        p = np.load(R / f"{m}_test_probs.npy")
        rows.append(dict(method=f"{m} fully fine-tuned (Protocol 1)", **full_metrics(yte, p)))

    df = pd.DataFrame(rows)
    df.to_csv(R / "features_results.csv", index=False)
    cols = ["method", "macro_auroc", "macro_auroc_ci95", "accuracy", "macro_precision", "macro_recall", "macro_f1",
            "disease_auroc", "disease_sensitivity", "disease_specificity"]
    show = df[cols].copy()
    show["macro_auroc_ci95"] = show["macro_auroc_ci95"].map(lambda c: f"{c[0]:.3f}–{c[1]:.3f}")
    for c in cols[1:]:
        if c != "macro_auroc_ci95":
            show[c] = show[c].map(lambda v: f"{v:.3f}")
    md = ["# Frozen features, CLIP zero-shot and fine-tuning compared (test set, n = 1,000)", "",
          "Pre-specified in PROTOCOL_2.md (part A). Linear probes trained on 20,000 training images.", "",
          show.to_markdown(index=False), ""]
    (R / "FEATURES.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
