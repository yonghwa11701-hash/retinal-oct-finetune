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
| **FedAvg** (10 rounds, weights averaged, no images shared) | 0.984 (0.978–0.988) | 0.870 | 0.869 | 0.939 | 0.992 |
| Largest single site alone (94% normal) | 0.984 (0.978–0.989) | 0.892 | 0.891 | 0.944 | 1.000 |

Pre-specified reading: FedAvg is within 0.01 macro AUROC of pooled training (difference 0.006), so it meets the criterion, but it is below pooled training, no better than the largest site trained alone, and it misses more disease (sensitivity 0.939 vs 0.996 pooled). With this much label skew, averaging site models costs sensitivity; a real federation would need site-level calibration checks or skew-robust methods (e.g. FedProx).

**Correction (30 Nov 2026):** the first run advanced FedAvg's learning-rate schedule by a size-weighted average of site steps, so it ended at 0.73 × peak learning rate while the other arms decayed to zero. That run (FedAvg 0.993, sensitivity 0.997, specificity 0.852) is kept in `results/federated_v1_lr_bug/`; the table shows the corrected run, in which every arm follows the same schedule (regression test in `tests/test_core.py`). The pooled arm reproduced exactly. Simulated sites share one source dataset, so this tests the algorithm, not real between-hospital shift.

## External validation on a different device and country (Protocol 3)
Plan committed to GitHub before any external predictions ([PROTOCOL_3.md](PROTOCOL_3.md), commit `de39abb`). The Protocol 1 models, **unchanged**, were tested on [OCTDL](https://doi.org/10.1038/s41597-024-03182-7) (Optovue Avanti, Russia; CC BY 4.0): 1,462 B-scans from 560 patients mapped to the four classes (late AMD with MNV → CNV, early AMD drusen → drusen, DME, normal). 95% CIs from a patient-level cluster bootstrap. Full output: [results/EXTERNAL.md](results/EXTERNAL.md).

| Model | Test set | Disease vs normal AUROC (95% CI) | Sensitivity | Specificity | 4-class macro AUROC | Accuracy |
|---|---|---|---|---|---|---|
| DINOv2 ViT-S/14 | internal (OCTMNIST) | 1.000 | 0.996 | 0.988 | 0.996 | 0.941 |
| DINOv2 ViT-S/14 | **external (OCTDL)** | **0.996** (0.993–0.999) | 0.986 | 0.955 | 0.979 | 0.907 |
| ResNet-18 | external (OCTDL) | 0.996 (0.993–0.998) | 0.981 | 0.964 | 0.980 | 0.904 |

Pre-specified decision (lower CI ≥ 0.90): **generalises for disease vs normal.** What does not transfer as well:
- **Drusen** sensitivity falls to 0.65 (DINOv2): 75 of 266 early-AMD drusen scans are called CNV, the same error as on the internal test, but larger.
- **Preprocessing must match training.** Padding the wide OCTDL scans instead of centre-cropping them (pre-specified sensitivity analysis) drops specificity to 0.67.
- **A closed 4-class model cannot say "none of these".** Diseases it never saw are forced into a known class: 107 of 155 epiretinal membrane and 80 of 101 retinal vein occlusion scans were called DME. A clinical tool would need an out-of-distribution or "other" option.

## What this does and does not show
- This public benchmark is close to ceiling for disease vs normal; the harder and more useful signal is the drusen/CNV confusion.
- The MedMNIST train/validation split is not patient-level, so validation scores are optimistic. Test scores come from the source's separate held-out set. MedMNIST does not include patient IDs, so internal-test CIs resample images, not patients, and may be slightly narrow (the external validation uses a patient-level bootstrap).
- Trained on one source population, centre-cropped to 224 px; externally validated on one other site (OCTDL) only. A learning exercise, not a clinical tool.

## Reproduce
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p data && curl -L -o data/octmnist_224.npz "https://zenodo.org/records/10519652/files/octmnist_224.npz?download=1"
.venv/bin/python train.py --model dinov2_vits14   # ~35 min on an M5 Pro
.venv/bin/python train.py --model resnet18
.venv/bin/python evaluate.py dinov2_vits14 resnet18
.venv/bin/python features.py     # frozen DINOv2 / CLIP features, CLIP zero-shot (needs open_clip_torch, pandas, tabulate)
.venv/bin/python federated.py    # FedAvg vs pooled vs single site (~50 min on an M5 Pro)
# external validation: OCTDL from https://zenodo.org/records/10839556 (OCTDL.zip -> data/octdl/img/, OCTDL_labels.csv -> data/octdl/)
.venv/bin/python external.py --root data/octdl
```
Test-set probabilities and training logs are in `results/`; model weights are not included.

Quick checks on synthetic data (no download or GPU): `python tests/test_core.py` (or `pytest tests`).

Built with an AI coding assistant.
