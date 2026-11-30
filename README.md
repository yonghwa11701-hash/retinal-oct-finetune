# Fine-tuning pretrained networks on public retinal OCT images

Two pretrained image models fine-tuned on a laptop GPU to classify retinal OCT B-scans as **choroidal neovascularisation (CNV)**, **diabetic macular oedema (DME)**, **drusen** or **normal**, and to separate any disease from normal. The analysis plan, metrics and decision rule were fixed in [PROTOCOL.md](PROTOCOL.md) before training.

## Data
[OCTMNIST](https://medmnist.com/) (MedMNIST v2, 224 × 224 version, CC BY 4.0), derived from Kermany et al., *Cell* 2018, https://doi.org/10.1016/j.cell.2018.02.010. Official splits: 97,477 train, 10,832 validation, 1,000 test (250 per class). The test set was used once, after model selection.

## Models
| Model | Pretraining | Fine-tuning |
|---|---|---|
| DINOv2 ViT-S/14 | self-supervised vision transformer (`timm`) | full, lr 5e-5, 2 epochs |
| ResNet-18 | ImageNet supervised (`torchvision`) | full, lr 3e-4, 2 epochs |

Both: AdamW, cosine schedule with warm-up, class-weighted cross-entropy, light augmentation (crop, flip, brightness/contrast), batch 64, seed 42, Apple M5 Pro GPU (PyTorch MPS). Checkpoint chosen on validation macro AUROC.

## Results (test set, n = 1,000)
95% CIs from 2,000 bootstrap resamples.

| Model | Macro AUROC (95% CI) | Accuracy | Disease vs normal AUROC | Sensitivity | Specificity |
|---|---|---|---|---|---|
| DINOv2 ViT-S/14 | **0.996** (0.994–0.998) | **0.941** | 1.000 (0.999–1.000) | 0.996 | 0.988 |
| ResNet-18 | 0.994 (0.991–0.997) | 0.919 | 1.000 (1.000–1.000) | 0.995 | 0.992 |

Pre-specified comparison: macro AUROC difference (ViT − ResNet) +0.002, 95% CI +0.0001 to +0.004, so the vision transformer is better under the decision rule, by a small margin.

Per-class sensitivity (ViT / ResNet): CNV 0.996 / 0.996, DME 0.944 / 0.876, drusen 0.836 / 0.812, normal 0.988 / 0.992. The main error for both models is **drusen and DME scans called CNV** (ViT: 38 of 250 drusen and 14 of 250 DME). Full tables: [results/RESULTS.md](results/RESULTS.md).

## What this does and does not show
- This public benchmark is close to ceiling for disease vs normal; the harder and more useful signal is the drusen/CNV confusion.
- The MedMNIST train/validation split is not patient-level, so validation scores are optimistic. Test scores come from the source's separate held-out set.
- One dataset from one source population, centre-cropped to 224 px, no external validation. A learning exercise, not a clinical tool.

## Reproduce
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p data && curl -L -o data/octmnist_224.npz "https://zenodo.org/records/10519652/files/octmnist_224.npz?download=1"
.venv/bin/python train.py --model dinov2_vits14   # ~35 min on an M5 Pro
.venv/bin/python train.py --model resnet18
.venv/bin/python evaluate.py dinov2_vits14 resnet18
```
Test-set probabilities and training logs are in `results/`; model weights are not included.

Built with an AI coding assistant.
