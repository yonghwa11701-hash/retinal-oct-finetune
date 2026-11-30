# Protocol 2: feature extraction, CLIP and federated learning on OCTMNIST

Written and fixed before these analyses were run (30 Nov 2026). Same data, splits and test set as [PROTOCOL.md](PROTOCOL.md).

## A. Frozen foundation-model features (representation learning)
- Encoders, weights frozen: **DINOv2 ViT-S/14** (`timm`, self-supervised) and **CLIP ViT-B/16** (OpenAI weights, `open_clip`).
- Features: the pooled image embedding, extracted once for a stratified random sample of 20,000 training images (seed 42), 2,000 validation images (seed 42) and the full 1,000-image test set.
- Classifier: scikit-learn multinomial logistic regression on standardised features. Regularisation strength C chosen from {0.01, 0.1, 1, 10} by validation macro AUROC.
- CLIP zero-shot (no training): text prompts "an OCT scan of the retina showing {choroidal neovascularization | diabetic macular edema | drusen | a normal retina}"; class = highest image–text similarity.
- Outcomes: as in PROTOCOL.md, plus macro precision, recall and F1. Results tables built with pandas.
- Precision, recall and F1 are also added to the evaluation of the two fine-tuned models from Protocol 1 (no retraining).

## B. Federated learning simulation
- Question: does federated averaging (FedAvg) across sites that cannot share images get close to training on pooled data?
- Training pool: a stratified random sample of 20,000 training images (seed 42), split across **4 simulated sites** with label skew (Dirichlet α = 0.5 over classes, seed 42), so each site sees a different disease mix.
- Model: ImageNet-pretrained ResNet-18, same augmentation and class-weighted loss as Protocol 1, AdamW lr 3e-4, batch 64.
- Arms, each given the same total number of image passes (10 × 20,000):
  1. **Pooled**: all 20,000 images together, 10 epochs.
  2. **FedAvg**: 10 rounds; each round every site trains 1 local epoch from the global weights; the server averages weights in proportion to site size.
  3. **Single site**: the largest site trains alone for the same number of passes (what one hospital could do on its own).
- Outcome: test macro AUROC (95% bootstrap CI), accuracy, macro F1. Validation macro AUROC (2,000-image sample) recorded per round/epoch; final weights used (no early stopping).
- Pre-specified reading: FedAvg is "close to pooled" if its test macro AUROC is within 0.01 of pooled.

## Limitations stated in advance
Simulated sites from one dataset do not reproduce real between-hospital differences (scanners, populations, protocols). No secure aggregation or privacy accounting is implemented; this tests the learning algorithm only.
