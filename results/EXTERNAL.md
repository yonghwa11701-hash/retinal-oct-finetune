# External validation on OCTDL (Protocol 3)

1,462 images from 560 patients (CNV 717, DME 147, drusen 266, normal 332); no retraining. 95% CIs: patient-level cluster bootstrap.

| Model | Preprocessing | Disease vs normal AUROC (95% CI) | Sensitivity | Specificity | 4-class macro AUROC (95% CI) | Accuracy | Macro F1 |
|---|---|---|---|---|---|---|---|
| dinov2_vits14 | internal test (Protocol 1) | 1.000 | | | 0.996 | 0.941 | |
| dinov2_vits14 | external, centre crop (primary) | 0.996 (0.993–0.999) | 0.986 | 0.955 | 0.979 (0.971–0.985) | 0.907 | 0.883 |
| dinov2_vits14 | external, padded (sensitivity) | 0.953 (0.941–0.964) | 0.942 | 0.669 | 0.936 (0.924–0.948) | 0.741 | 0.656 |
| resnet18 | internal test (Protocol 1) | 1.000 | | | 0.994 | 0.919 | |
| resnet18 | external, centre crop (primary) | 0.996 (0.993–0.998) | 0.981 | 0.964 | 0.980 (0.974–0.986) | 0.904 | 0.879 |
| resnet18 | external, padded (sensitivity) | 0.950 (0.937–0.961) | 0.960 | 0.506 | 0.910 (0.895–0.925) | 0.696 | 0.602 |

**Pre-specified decision:** DINOv2, centre crop: lower 95% CI of disease-vs-normal AUROC >= 0.90 → lower CI 0.993: **generalises for disease vs normal**.

## dinov2_vits14, centre crop: confusion matrix (rows = truth, columns = prediction)

| | CNV | DME | drusen | normal |
|---|---|---|---|---|
| CNV | 708 | 3 | 5 | 1 |
| DME | 18 | 128 | 0 | 1 |
| drusen | 75 | 4 | 173 | 14 |
| normal | 1 | 11 | 3 | 317 |

Per-class sensitivity: CNV 0.987, DME 0.871, drusen 0.650, normal 0.955

What it calls diseases it was never trained on (descriptive):

| OCTDL label | CNV | DME | drusen | normal |
|---|---|---|---|---|
| ERM | 7 | 107 | 8 | 33 |
| RAO | 7 | 7 | 0 | 8 |
| RVO | 12 | 80 | 1 | 8 |
| VID | 8 | 67 | 1 | 0 |
| AMD (MNV suspected) | 225 | 0 | 23 | 0 |

## resnet18, centre crop: confusion matrix (rows = truth, columns = prediction)

| | CNV | DME | drusen | normal |
|---|---|---|---|---|
| CNV | 708 | 4 | 3 | 2 |
| DME | 23 | 117 | 3 | 4 |
| drusen | 74 | 0 | 177 | 15 |
| normal | 1 | 5 | 6 | 320 |

Per-class sensitivity: CNV 0.987, DME 0.796, drusen 0.665, normal 0.964

What it calls diseases it was never trained on (descriptive):

| OCTDL label | CNV | DME | drusen | normal |
|---|---|---|---|---|
| ERM | 8 | 75 | 18 | 54 |
| RAO | 10 | 2 | 1 | 9 |
| RVO | 25 | 60 | 1 | 15 |
| VID | 9 | 64 | 2 | 1 |
| AMD (MNV suspected) | 217 | 0 | 31 | 0 |
