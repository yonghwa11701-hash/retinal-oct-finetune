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

## Frozen foundation-model features and CLIP (Protocol 2A)
Pre-specified in [PROTOCOL_2.md](PROTOCOL_2.md). Embeddings from frozen encoders (no fine-tuning) for 20,000 training images, then scikit-learn logistic regression. Full table: [results/FEATURES.md](results/FEATURES.md).

| Method | Macro AUROC (95% CI) | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|---|
| DINOv2 ViT-S/14, fully fine-tuned | **0.996** (0.994–0.998) | 0.941 | 0.949 | 0.941 | 0.941 |
| ResNet-18, fully fine-tuned | 0.994 (0.991–0.997) | 0.919 | 0.936 | 0.919 | 0.920 |
| DINOv2 ViT-S/14, frozen features + logistic regression | 0.984 (0.980–0.987) | 0.808 | 0.859 | 0.808 | 0.806 |
| CLIP ViT-B/16, frozen features + logistic regression | 0.958 (0.951–0.966) | 0.733 | 0.832 | 0.733 | 0.715 |
| CLIP ViT-B/16, zero-shot (text prompts only) | 0.442 (0.419–0.464) | 0.267 | 0.245 | 0.267 | 0.168 |

Self-supervised DINOv2 features carry more OCT-relevant information than CLIP features, and fine-tuning adds a further gain. CLIP zero-shot is below chance: a general image–text model does not recognise retinal OCT pathology from text prompts.

## Federated learning simulation (Protocol 2B)
20,000 training images split across **4 simulated sites with strong label skew** (e.g. one site 94% normal, another 82% CNV). ResNet-18, same total training for each arm. Full output: [results/FEDERATED.md](results/FEDERATED.md).

| Arm | Macro AUROC (95% CI) | Accuracy | Macro F1 | Disease sensitivity | Disease specificity |
|---|---|---|---|---|---|
| Pooled (all data in one place) | 0.990 (0.985–0.994) | 0.884 | 0.883 | 0.996 | 0.968 |
| **FedAvg** (10 rounds, weights averaged, no images shared) | 0.993 (0.990–0.996) | 0.939 | 0.939 | 0.997 | 0.852 |
| Largest single site alone (94% normal) | 0.991 (0.987–0.994) | 0.901 | 0.900 | 0.939 | 1.000 |

Pre-specified reading: FedAvg is within 0.01 macro AUROC of pooled training. Ranking is similar across arms, but the operating points differ: FedAvg calls more normal scans abnormal (specificity 0.852), and the single site trained alone misses disease (sensitivity 0.939). In a real federation this would need site-level calibration checks. Simulated sites share one source dataset, so this tests the algorithm, not real between-hospital shift.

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
.venv/bin/python features.py     # frozen DINOv2 / CLIP features, CLIP zero-shot (needs open_clip_torch, pandas, tabulate)
.venv/bin/python federated.py    # FedAvg vs pooled vs single site (~50 min on an M5 Pro)
```
Test-set probabilities and training logs are in `results/`; model weights are not included.

Built with an AI coding assistant.
