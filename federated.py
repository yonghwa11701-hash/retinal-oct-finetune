"""Protocol 2B: FedAvg across 4 simulated sites vs pooled vs single-site training (ResNet-18, OCTMNIST).

Usage: python federated.py --data data/octmnist_224.npz
Writes results/federated_results.json, results/federated_*_test_probs.npy, results/FEDERATED.md
"""
import argparse, copy, json, math, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from train import build, to_input, predict
from metrics import full_metrics
from features import stratified_sample

R = Path("results")
ROUNDS, BS, LR = 10, 64, 3e-4


def dirichlet_sites(y, n_sites, alpha, seed):
    """Split image indices into n_sites with Dirichlet(alpha) label skew; every index used exactly once.

    >>> sites = dirichlet_sites(np.repeat(np.arange(4), 10), 3, 0.5, 0)
    >>> len(sites), sorted(np.concatenate(sites).tolist()) == list(range(40))
    (3, True)
    """
    assert n_sites >= 1 and alpha > 0, "need n_sites >= 1 and alpha > 0"
    assert set(np.unique(y)) <= {0, 1, 2, 3}, "labels must be 0..3"
    rng = np.random.default_rng(seed)
    sites = [[] for _ in range(n_sites)]
    for k in range(4):
        idx = rng.permutation(np.where(y == k)[0])
        props = rng.dirichlet([alpha] * n_sites)
        cuts = (np.cumsum(props) * len(idx)).astype(int)[:-1]
        for s, part in enumerate(np.split(idx, cuts)):
            sites[s] += part.tolist()
    return [np.array(sorted(s)) for s in sites]


def train_steps(model, X, y, w, n_images, dev, rng, lr_at):
    """Train on n_images drawn as successive shuffled epochs over (X, y).

    lr_at(j) gives the learning rate for local step j, so every arm can follow the same global schedule.
    A fresh AdamW is created on each call (standard FedAvg: client optimiser state is not shared).
    Returns the number of steps taken.
    """
    assert len(X) == len(y) > 0 and n_images > 0, "X and y must match and be non-empty"
    opt = torch.optim.AdamW(model.parameters(), lr=lr_at(0), weight_decay=0.05)
    model.train(); seen, j = 0, 0
    while seen < n_images:
        perm = rng.permutation(len(y))
        for i in range(0, len(y), BS):
            if seen >= n_images:
                break
            idx = np.sort(perm[i:i + BS])
            for g in opt.param_groups:
                g["lr"] = lr_at(j)
            loss = F.cross_entropy(model(to_input(X[idx], dev, True)), torch.from_numpy(y[idx]).to(dev), weight=w)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            seen += len(idx); j += 1
    return j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/octmnist_224.npz")
    a = ap.parse_args()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    d = np.load(a.data)
    ytr_all, yva_all = d["train_labels"].ravel(), d["val_labels"].ravel()
    itr, iva = stratified_sample(ytr_all, 20000, 42), stratified_sample(yva_all, 2000, 42)
    X, y = d["train_images"][itr], ytr_all[itr].astype(np.int64)
    Xva, yva = d["val_images"][iva], yva_all[iva].astype(np.int64)
    Xte, yte = d["test_images"], d["test_labels"].ravel().astype(np.int64)
    sites = dirichlet_sites(y, 4, 0.5, 42)
    site_table = pd.DataFrame([dict(site=s + 1, n=len(ix), **{c: int((y[ix] == k).sum()) for k, c in enumerate(["CNV", "DME", "drusen", "normal"])})
                               for s, ix in enumerate(sites)])
    print(site_table.to_string(index=False), flush=True)
    cnt = np.bincount(y, minlength=4)
    w = torch.tensor(cnt.sum() / (4 * cnt), dtype=torch.float32, device=dev)
    budget = ROUNDS * len(y)
    total_steps = math.ceil(budget / BS); warm = int(0.05 * total_steps)
    lr_fn = lambda s: LR * ((s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * min(1, max(0, s - warm) / (total_steps - warm)))))
    val_auc = lambda m: roc_auc_score(yva, predict(m, Xva, dev), multi_class="ovr")
    round_steps = math.ceil(len(y) / BS)  # one pooled epoch = one FedAvg round = one single-site block
    curves, probs, t0 = {}, {}, time.time()
    R.mkdir(exist_ok=True)

    # 1. pooled
    torch.manual_seed(42); rng = np.random.default_rng(42); m = build("resnet18").to(dev); curves["pooled"] = []
    for r in range(ROUNDS):
        s0 = r * round_steps
        train_steps(m, X, y, w, len(y), dev, rng, lambda j: lr_fn(s0 + j))
        curves["pooled"].append(val_auc(m)); print(f"pooled epoch {r+1}: val AUROC {curves['pooled'][-1]:.4f} ({(time.time()-t0)/60:.1f} min)", flush=True)
    probs["pooled"] = predict(m, Xte, dev)

    # 2. FedAvg
    torch.manual_seed(42); rng = np.random.default_rng(42); g = build("resnet18").to(dev); curves["fedavg"] = []
    sizes = np.array([len(s) for s in sites])
    for r in range(ROUNDS):
        # Each site's local epoch is stretched over this round's slice of the global schedule, so after
        # 10 rounds every arm has followed the same warm-up and cosine decay to zero (fixed 30 Nov 2026;
        # the first run advanced the schedule by a size-weighted average and ended at 0.73 x peak LR).
        s0, states = r * round_steps, []
        for s, ix in enumerate(sites):
            local = copy.deepcopy(g)
            k = round_steps / math.ceil(len(ix) / BS)
            train_steps(local, X[ix], y[ix], w, len(ix), dev, rng, lambda j, s0=s0, k=k: lr_fn(s0 + j * k))
            states.append({key: v.detach().clone() for key, v in local.state_dict().items()})
            del local
        avg = {}
        for k in states[0]:
            if states[0][k].is_floating_point():
                avg[k] = sum(st[k] * (n / sizes.sum()) for st, n in zip(states, sizes))
            else:
                avg[k] = states[int(np.argmax(sizes))][k]
        g.load_state_dict(avg)
        curves["fedavg"].append(val_auc(g)); print(f"fedavg round {r+1}: val AUROC {curves['fedavg'][-1]:.4f} ({(time.time()-t0)/60:.1f} min)", flush=True)
    probs["fedavg"] = predict(g, Xte, dev)

    # 3. largest single site, same total image passes
    big = int(np.argmax(sizes)); ix = sites[big]
    torch.manual_seed(42); rng = np.random.default_rng(42); m = build("resnet18").to(dev); curves["single_site"] = []
    for r in range(ROUNDS):
        s0 = r * round_steps
        train_steps(m, X[ix], y[ix], w, len(y), dev, rng, lambda j, s0=s0: lr_fn(s0 + j))
        curves["single_site"].append(val_auc(m)); print(f"single site {big+1} block {r+1}: val AUROC {curves['single_site'][-1]:.4f} ({(time.time()-t0)/60:.1f} min)", flush=True)
    probs["single_site"] = predict(m, Xte, dev)

    rows = []
    for k, p in probs.items():
        np.save(R / f"federated_{k}_test_probs.npy", p)
        rows.append(dict(arm=k, **full_metrics(yte, p)))
    df = pd.DataFrame(rows)
    gap = df.loc[df.arm == "pooled", "macro_auroc"].item() - df.loc[df.arm == "fedavg", "macro_auroc"].item()
    verdict = "FedAvg close to pooled (within 0.01)" if gap <= 0.01 else "FedAvg not within 0.01 of pooled"
    json.dump(dict(sites=site_table.to_dict("records"), largest_site=big + 1, val_curves=curves,
                   results=df.to_dict("records"), pooled_minus_fedavg_auroc=gap, verdict=verdict,
                   minutes=(time.time() - t0) / 60), open(R / "federated_results.json", "w"), indent=2, default=float)
    show = df[["arm", "macro_auroc", "macro_auroc_ci95", "accuracy", "macro_f1", "disease_sensitivity", "disease_specificity"]].copy()
    show["macro_auroc_ci95"] = show["macro_auroc_ci95"].map(lambda c: f"{c[0]:.3f}–{c[1]:.3f}")
    md = ["# Federated learning simulation (test set, n = 1,000)", "", "Pre-specified in PROTOCOL_2.md (part B).", "",
          "## Sites (label-skewed split of 20,000 training images)", "", site_table.to_markdown(index=False), "",
          "## Results", "", show.to_markdown(index=False, floatfmt=".3f"), "",
          f"Pooled − FedAvg macro AUROC: {gap:+.4f}. Pre-specified reading: **{verdict}**.", ""]
    (R / "FEDERATED.md").write_text("\n".join(md)); print("\n".join(md))


if __name__ == "__main__":
    main()
