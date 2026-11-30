"""Fine-tune a pretrained network on OCTMNIST (224 px). See PROTOCOL.md.

Usage: python train.py --model dinov2_vits14|resnet18 --data data/octmnist_224.npz
"""
import argparse, json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

CLASSES = ["CNV", "DME", "drusen", "normal"]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CFG = {
    "dinov2_vits14": dict(lr=5e-5),
    "resnet18": dict(lr=3e-4),
}


def build(name):
    if name == "dinov2_vits14":
        import timm
        return timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True,
                                 num_classes=4, img_size=224)
    if name == "resnet18":
        import torchvision
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = nn.Linear(m.fc.in_features, 4)
        return m
    raise ValueError(name)


def to_input(x_uint8, device, train, gen):
    """x_uint8: (B,H,W) uint8 numpy -> normalised (B,3,224,224) float tensor on device, with GPU-side augmentation."""
    x = torch.from_numpy(x_uint8).to(device).float().div_(255).unsqueeze(1)  # B,1,H,W
    if train:
        B = x.shape[0]
        # random resized crop, scale 0.85-1.0 (square), via affine grid
        s = torch.empty(B, device=device).uniform_(0.85, 1.0).sqrt()
        tx = (1 - s) * torch.empty(B, device=device).uniform_(-1, 1)
        ty = (1 - s) * torch.empty(B, device=device).uniform_(-1, 1)
        flip = torch.where(torch.rand(B, device=device) < 0.5, -1.0, 1.0)
        theta = torch.zeros(B, 2, 3, device=device)
        theta[:, 0, 0] = s * flip
        theta[:, 1, 1] = s
        theta[:, 0, 2] = tx
        theta[:, 1, 2] = ty
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, align_corners=False, padding_mode="border")
        # brightness / contrast jitter +-10%
        b = torch.empty(B, 1, 1, 1, device=device).uniform_(0.9, 1.1)
        c = torch.empty(B, 1, 1, 1, device=device).uniform_(0.9, 1.1)
        m = x.mean(dim=(2, 3), keepdim=True)
        x = ((x - m) * c + m) * b
        x = x.clamp(0, 1)
    x = x.repeat(1, 3, 1, 1)
    return (x - MEAN.to(device)) / STD.to(device)


@torch.no_grad()
def predict(model, X, device, bs=256):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(F.softmax(model(to_input(X[i:i + bs], device, False, None)), 1).float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(CFG))
    ap.add_argument("--data", default="data/octmnist_224.npz")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out = Path(a.out); out.mkdir(exist_ok=True)

    d = np.load(a.data)
    Xtr, ytr = d["train_images"], d["train_labels"].ravel().astype(np.int64)
    Xva, yva = d["val_images"], d["val_labels"].ravel().astype(np.int64)
    Xte, yte = d["test_images"], d["test_labels"].ravel().astype(np.int64)
    print(f"train {len(ytr)} val {len(yva)} test {len(yte)} device {device}", flush=True)

    counts = np.bincount(ytr, minlength=4)
    w = torch.tensor(counts.sum() / (4 * counts), dtype=torch.float32, device=device)
    model = build(a.model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG[a.model]["lr"], weight_decay=0.05)
    steps_per_epoch = len(ytr) // a.bs
    total = steps_per_epoch * a.epochs
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    log, best = [], (-1.0, None)
    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        model.train()
        perm = rng.permutation(len(ytr))
        for i in range(steps_per_epoch):
            idx = np.sort(perm[i * a.bs:(i + 1) * a.bs])
            x = to_input(Xtr[idx], device, True, None)
            y = torch.from_numpy(ytr[idx]).to(device)
            loss = F.cross_entropy(model(x), y, weight=w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step(); step += 1
            if step % 100 == 0:
                rate = step * a.bs / (time.time() - t0)
                print(f"ep {ep+1} step {step}/{total} loss {loss.item():.4f} {rate:.0f} img/s "
                      f"eta {(total-step)*a.bs/rate/60:.1f} min", flush=True)
        pv = predict(model, Xva, device)
        auc = roc_auc_score(yva, pv, multi_class="ovr", average="macro")
        acc = float((pv.argmax(1) == yva).mean())
        log.append(dict(epoch=ep + 1, val_macro_auroc=auc, val_acc=acc, minutes=(time.time() - t0) / 60))
        print(f"epoch {ep+1}: val macro AUROC {auc:.4f} acc {acc:.4f}", flush=True)
        if auc > best[0]:
            best = (auc, ep + 1)
            torch.save(model.state_dict(), out / f"{a.model}_best.pt")

    # test set used once, with the selected checkpoint
    model.load_state_dict(torch.load(out / f"{a.model}_best.pt", map_location=device))
    pt = predict(model, Xte, device)
    np.save(out / f"{a.model}_test_probs.npy", pt)
    np.save(out / "test_labels.npy", yte)
    json.dump(dict(model=a.model, selected_epoch=best[1], val_log=log, lr=CFG[a.model]["lr"],
                   epochs=a.epochs, batch_size=a.bs, seed=a.seed,
                   torch=torch.__version__, device=str(device)),
              open(out / f"{a.model}_train_log.json", "w"), indent=2)
    print("done; selected epoch", best[1], flush=True)


if __name__ == "__main__":
    main()
