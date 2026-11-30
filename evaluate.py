"""Evaluate saved test-set probabilities as pre-specified in PROTOCOL.md.

Usage: python evaluate.py dinov2_vits14 resnet18
Writes results/RESULTS.md and results/metrics.json.
"""
import json, sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

CLASSES = ["CNV", "DME", "drusen", "normal"]
R = Path("results")
B, SEED = 2000, 42


def macro_auc(y, p):
    return roc_auc_score(y, p, multi_class="ovr", average="macro")


def binary(y, p):
    """Disease (any of CNV/DME/drusen) vs normal: AUROC, sensitivity, specificity at the arg-max decision."""
    assert p.ndim == 2 and p.shape == (len(y), 4), "p must be (n, 4)"
    yd = (y != 3).astype(int)            # any disease = 1
    score = 1 - p[:, 3]
    pred = (p.argmax(1) != 3).astype(int)
    sens = float((pred[yd == 1] == 1).mean())
    spec = float((pred[yd == 0] == 0).mean())
    return roc_auc_score(yd, score), sens, spec


def boot_ci(stat, y, ps, rng):
    """stat(y_idx, *p_idx) -> float; returns 2.5/97.5 percentiles over B resamples."""
    n, vals = len(y), []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if len(np.unique(y[i])) < 4:
            continue
        vals.append(stat(y[i], *[p[i] for p in ps]))
    return np.percentile(vals, [2.5, 97.5]).tolist()


def metrics(name, y, p):
    rng = np.random.default_rng(SEED)
    pred = p.argmax(1)
    m = dict(model=name, n_test=int(len(y)))
    m["macro_auroc"] = macro_auc(y, p)
    m["macro_auroc_ci95"] = boot_ci(macro_auc, y, [p], rng)
    m["accuracy"] = float((pred == y).mean())
    m["balanced_accuracy"] = balanced_accuracy_score(y, pred)
    m["per_class"] = {}
    for k, c in enumerate(CLASSES):
        yk = (y == k).astype(int)
        m["per_class"][c] = dict(
            sensitivity=float((pred[yk == 1] == k).mean()),
            specificity=float((pred[yk == 0] != k).mean()),
            auroc=roc_auc_score(yk, p[:, k]))
    auc, sens, spec = binary(y, p)
    m["disease_vs_normal"] = dict(auroc=auc, sensitivity=sens, specificity=spec,
                                  auroc_ci95=boot_ci(lambda yy, pp: binary(yy, pp)[0], y, [p], rng))
    return m


def main(names):
    y = np.load(R / "test_labels.npy")
    probs = {n: np.load(R / f"{n}_test_probs.npy") for n in names}
    out = {n: metrics(n, y, probs[n]) for n in names}
    for n in names:
        out[n]["train"] = json.load(open(R / f"{n}_train_log.json"))

    lines = ["# Results (test set, n = 1,000; 250 per class)", "",
             "Pre-specified in PROTOCOL.md. 95% CIs: 2,000 bootstrap resamples of the test set.", ""]
    lines += ["| Model | Macro AUROC (95% CI) | Accuracy | Balanced accuracy | Disease vs normal AUROC (95% CI) | Sens. | Spec. |",
              "|---|---|---|---|---|---|---|"]
    for n in names:
        m = out[n]; d = m["disease_vs_normal"]
        lines.append(f"| {n} | {m['macro_auroc']:.3f} ({m['macro_auroc_ci95'][0]:.3f}–{m['macro_auroc_ci95'][1]:.3f}) | "
                     f"{m['accuracy']:.3f} | {m['balanced_accuracy']:.3f} | "
                     f"{d['auroc']:.3f} ({d['auroc_ci95'][0]:.3f}–{d['auroc_ci95'][1]:.3f}) | {d['sensitivity']:.3f} | {d['specificity']:.3f} |")
    for n in names:
        lines += ["", f"## {n}: per class (one-vs-rest, arg-max decision)", "",
                  "| Class | Sensitivity | Specificity | AUROC |", "|---|---|---|---|"]
        for c, v in out[n]["per_class"].items():
            lines.append(f"| {c} | {v['sensitivity']:.3f} | {v['specificity']:.3f} | {v['auroc']:.3f} |")
        t = out[n]["train"]
        lines.append(f"\nSelected epoch {t['selected_epoch']} of {t['epochs']} (validation macro AUROC "
                     + ", ".join(f"{e['val_macro_auroc']:.4f}" for e in t["val_log"])
                     + f"); training time {t['val_log'][-1]['minutes']:.0f} min on {t['device']}.")

    if len(names) == 2:
        a, b = names
        rng = np.random.default_rng(SEED)
        diff = macro_auc(y, probs[a]) - macro_auc(y, probs[b])
        ci = boot_ci(lambda yy, pa, pb: macro_auc(yy, pa) - macro_auc(yy, pb), y, [probs[a], probs[b]], rng)
        verdict = (f"{a} better" if ci[0] > 0 else f"{b} better" if ci[1] < 0 else "tie (CI includes 0)")
        out["paired_difference"] = dict(models=[a, b], macro_auroc_diff=diff, ci95=ci, verdict=verdict)
        lines += ["", "## Pre-specified comparison", "",
                  f"Macro AUROC difference ({a} − {b}): {diff:+.4f} (95% CI {ci[0]:+.4f} to {ci[1]:+.4f}). "
                  f"Decision rule result: **{verdict}**."]

    (R / "RESULTS.md").write_text("\n".join(lines) + "\n")
    json.dump(out, open(R / "metrics.json", "w"), indent=2, default=float)
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1:])
