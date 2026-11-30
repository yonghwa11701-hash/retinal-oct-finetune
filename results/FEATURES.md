# Frozen features, CLIP zero-shot and fine-tuning compared (test set, n = 1,000)

Pre-specified in PROTOCOL_2.md (part A). Linear probes trained on 20,000 training images.

| method                                              |   macro_auroc | macro_auroc_ci95   |   accuracy |   macro_precision |   macro_recall |   macro_f1 |   disease_auroc |   disease_sensitivity |   disease_specificity |
|:----------------------------------------------------|--------------:|:-------------------|-----------:|------------------:|---------------:|-----------:|----------------:|----------------------:|----------------------:|
| dinov2_vits14 frozen + logistic regression (C=0.1)  |         0.984 | 0.980–0.987        |      0.808 |             0.859 |          0.808 |      0.806 |           0.996 |                 0.981 |                 0.96  |
| clip_vitb16 frozen + logistic regression (C=0.1)    |         0.958 | 0.951–0.966        |      0.733 |             0.832 |          0.733 |      0.715 |           0.989 |                 0.972 |                 0.896 |
| CLIP ViT-B/16 zero-shot (text prompts, no training) |         0.442 | 0.419–0.464        |      0.267 |             0.245 |          0.267 |      0.168 |           0.314 |                 0.997 |                 0.004 |
| dinov2_vits14 fully fine-tuned (Protocol 1)         |         0.996 | 0.994–0.998        |      0.941 |             0.949 |          0.941 |      0.941 |           1     |                 0.996 |                 0.988 |
| resnet18 fully fine-tuned (Protocol 1)              |         0.994 | 0.991–0.997        |      0.919 |             0.936 |          0.919 |      0.92  |           1     |                 0.995 |                 0.992 |
