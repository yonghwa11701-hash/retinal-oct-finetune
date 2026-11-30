# Protocol: fine-tuning pretrained networks on public retinal OCT images

Written and fixed before any model was trained (30 Nov 2026).

## Question
How well do two ImageNet/self-supervised pretrained networks, fine-tuned briefly on a laptop GPU, classify retinal OCT B-scans into CNV, DME, drusen and normal, and how well do they separate any disease from normal?

## Data
- OCTMNIST (MedMNIST v2, 224 x 224 version), derived from Kermany et al. 2018 (Cell, doi:10.1016/j.cell.2018.02.010). Licence CC BY 4.0.
- Official splits only: train 97,477; validation 10,832; test 1,000 (250 per class).
- The test set is the source dataset's held-out set. It is used once, after model selection, and never for tuning.

## Models
1. **DINOv2 ViT-S/14** (self-supervised vision transformer, `timm: vit_small_patch14_dinov2.lvd142m`), full fine-tune at 224 px.
2. **ResNet-18** (ImageNet supervised, torchvision), full fine-tune at 224 px. Baseline.

## Training (same for both)
- Grayscale repeated to 3 channels; ImageNet normalisation.
- Augmentation (train only): random resized crop (scale 0.85–1.0), horizontal flip, small brightness/contrast jitter.
- AdamW, weight decay 0.05, cosine schedule with 5% warm-up; learning rate 5e-5 (ViT) and 3e-4 (ResNet-18).
- Class-weighted cross-entropy (inverse class frequency in the training set), batch size 64, 2 epochs, seed 42.
- Apple M5 Pro GPU (PyTorch MPS).

## Model selection
The checkpoint with the highest **validation macro one-vs-rest AUROC**, evaluated at the end of each epoch.

## Outcomes (test set, reported for both models)
- Primary: macro one-vs-rest AUROC with 95% bootstrap CI (2,000 resamples).
- Per class (one-vs-rest, prediction = arg-max): sensitivity, specificity, AUROC.
- Accuracy and balanced accuracy.
- Binary "any disease vs normal": AUROC (score = 1 − P(normal)), and sensitivity and specificity at the arg-max decision.

## Decision rule
The model with the higher test macro AUROC is reported as the better model only if its 95% CI for the paired AUROC difference excludes 0; otherwise the result is reported as a tie.

## Known limitations (stated in advance)
- The 90/10 train/validation split in MedMNIST is not patient-level, so validation scores may be optimistic. The test set comes from the source's separate held-out set.
- Images are centre-cropped and resized to 224 px, losing detail at the edges of wide scans.
- Single public dataset from one source population; no external validation. This is a learning exercise, not a clinical tool.
