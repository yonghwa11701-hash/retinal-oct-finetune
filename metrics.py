"""Shared test-set metrics (sensitivity, specificity, AUROC, precision, recall, F1, bootstrap CI)."""
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support

CLASSES = ["CNV", "DME", "drusen", "normal"]


def full_metrics(y, p, B=2000, seed=42):
    pred = p.argmax(1)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 4:
            boots.append(roc_auc_score(y[i], p[i], multi_class="ovr"))
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    yd, pd_ = (y != 3), (pred != 3)
    out = dict(
        macro_auroc=roc_auc_score(y, p, multi_class="ovr"),
        macro_auroc_ci95=tuple(np.percentile(boots, [2.5, 97.5])),
        accuracy=float((pred == y).mean()),
        macro_precision=prec, macro_recall=rec, macro_f1=f1,
        disease_auroc=roc_auc_score(yd.astype(int), 1 - p[:, 3]),
        disease_sensitivity=float(pd_[yd].mean()),
        disease_specificity=float((~pd_[~yd]).mean()),
    )
    pc, rc, fc, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2, 3], zero_division=0)
    for k, c in enumerate(CLASSES):
        out[f"{c}_precision"], out[f"{c}_recall"], out[f"{c}_f1"] = pc[k], rc[k], fc[k]
    return out
