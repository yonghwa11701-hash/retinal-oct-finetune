# Protocol 3: external validation on OCTDL (written and committed before any external predictions)

## Question
Do the two OCT models fine-tuned in Protocol 1 (DINOv2 ViT-S/14 and ResNet-18, trained only on OCTMNIST / Kermany 2018, Heidelberg Spectralis, USA and China) keep their performance on OCT images from a different device, country and clinic, with **no retraining or recalibration**?

## External data
OCTDL (Kulyabin et al., *Scientific Data* 2024, https://doi.org/10.1038/s41597-024-03182-7; Zenodo record 10839556, CC BY 4.0). 2,064 B-scans, Optovue Avanti RTVue XR, Ural region, Russia. Image-level labels by retinal specialists; several images per patient.

Label mapping, fixed before prediction (from the `disease`, `subcategory` and `condition` columns of `OCTDL_labels.csv`):

| Model class | OCTDL images | n |
|---|---|---|
| CNV | AMD, late, condition MNV | 717 |
| drusen | AMD, early, condition drusen | 266 |
| DME | disease DME (all conditions) | 147 |
| normal | disease NO | 332 |
| **excluded** | AMD intermediate "MNV_suspected" (label uncertain); ERM, RVO, RAO, VID (classes the models were never trained on) | 602 |

Only the label counts above were inspected before writing this protocol; no images were passed through the models.

## Preprocessing
- **Primary:** convert to greyscale, centre-crop to a square on the short side, resize to 224 × 224 (bilinear). This matches the MedMNIST preprocessing of the training data.
- **Pre-specified sensitivity analysis:** pad the whole image to a square with black borders (no crop), then resize to 224 × 224. OCTDL images are wide (e.g. 1101 × 410), so a centre crop may cut off pathology away from the fovea.

## Models
The Protocol 1 checkpoints (`results/dinov2_vits14_best.pt`, `results/resnet18_best.pt`), unchanged. Same normalisation and arg-max decision rule as Protocol 1.

## Outcomes
- **Primary:** disease vs normal AUROC (score = 1 − P(normal)), with sensitivity and specificity at the arg-max decision.
- **Secondary:** 4-class macro AUROC, accuracy, macro F1, per-class sensitivity, confusion matrix; drop from the internal test result (Protocol 1).
- **Descriptive only:** how the models label the excluded out-of-scope diseases (ERM, RVO, RAO, VID), to show what a 4-class model does with conditions it has never seen.

## Statistics
95% CIs by **patient-level cluster bootstrap** (2,000 resamples of patients, seed 42), because one patient contributes several images.

## Decision rule (fixed in advance)
- Primary model: DINOv2 ViT-S/14 (the model selected in Protocol 1).
- "Generalises for disease vs normal" if the lower 95% CI of external disease-vs-normal AUROC is **≥ 0.90**.
- Otherwise "does not generalise without adaptation". Either result is reported.

## Limits stated in advance
Different label definitions (MNV vs CNV, early-AMD drusen vs drusen), one external site, no patient-level split issue (models never saw OCTDL). This is a test of transfer, not a clinical validation.
