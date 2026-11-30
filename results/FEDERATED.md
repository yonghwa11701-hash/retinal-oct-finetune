# Federated learning simulation (test set, n = 1,000)

Pre-specified in PROTOCOL_2.md (part B).

## Sites (label-skewed split of 20,000 training images)

|   site |    n |   CNV |   DME |   drusen |   normal |
|-------:|-----:|------:|------:|---------:|---------:|
|      1 | 2626 |   513 |  1733 |      325 |       55 |
|      2 |  696 |   541 |     1 |      111 |       43 |
|      3 | 6804 |  5584 |   322 |      831 |       67 |
|      4 | 9873 |   232 |    39 |      324 |     9278 |

## Results

| arm         |   macro_auroc | macro_auroc_ci95   |   accuracy |   macro_f1 |   disease_sensitivity |   disease_specificity |
|:------------|--------------:|:-------------------|-----------:|-----------:|----------------------:|----------------------:|
| pooled      |         0.990 | 0.985–0.994        |      0.884 |      0.883 |                 0.996 |                 0.968 |
| fedavg      |         0.984 | 0.978–0.988        |      0.870 |      0.869 |                 0.939 |                 0.992 |
| single_site |         0.984 | 0.978–0.989        |      0.892 |      0.891 |                 0.944 |                 1.000 |

Pooled − FedAvg macro AUROC: +0.0057. Pre-specified reading: **FedAvg close to pooled (within 0.01)**.
