# Results (test set, n = 1,000; 250 per class)

Pre-specified in PROTOCOL.md. 95% CIs: 2,000 bootstrap resamples of the test set.

| Model | Macro AUROC (95% CI) | Accuracy | Balanced accuracy | Disease vs normal AUROC (95% CI) | Sens. | Spec. |
|---|---|---|---|---|---|---|
| dinov2_vits14 | 0.996 (0.994–0.998) | 0.941 | 0.941 | 1.000 (0.999–1.000) | 0.996 | 0.988 |
| resnet18 | 0.994 (0.991–0.997) | 0.919 | 0.919 | 1.000 (1.000–1.000) | 0.995 | 0.992 |

## dinov2_vits14: per class (one-vs-rest, arg-max decision)

| Class | Sensitivity | Specificity | AUROC |
|---|---|---|---|
| CNV | 0.996 | 0.931 | 0.998 |
| DME | 0.944 | 0.999 | 0.999 |
| drusen | 0.836 | 0.996 | 0.989 |
| normal | 0.988 | 0.996 | 1.000 |

Selected epoch 2 of 2 (validation macro AUROC 0.9944, 0.9968); training time 35 min on mps.

## resnet18: per class (one-vs-rest, arg-max decision)

| Class | Sensitivity | Specificity | AUROC |
|---|---|---|---|
| CNV | 0.996 | 0.900 | 0.996 |
| DME | 0.876 | 1.000 | 0.997 |
| drusen | 0.812 | 0.997 | 0.985 |
| normal | 0.992 | 0.995 | 1.000 |

Selected epoch 2 of 2 (validation macro AUROC 0.9959, 0.9973); training time 9 min on mps.

## Pre-specified comparison

Macro AUROC difference (dinov2_vits14 − resnet18): +0.0021 (95% CI +0.0001 to +0.0044). Decision rule result: **dinov2_vits14 better**.
