# Protocol 4 (OCT): equivalence, calibration, failure gallery, speed and provenance (written and committed before running)

All analyses use saved test-set probabilities and the existing checkpoints; no model is retrained.

## 1. FedAvg vs pooled: paired equivalence test
Protocol 2B compared point estimates ("within 0.01 macro AUROC"). Here the same margin, **δ = 0.01**, is tested properly. (Protocol 2B was written before its run but committed together with its results, so git cannot prove that order; this test's rule is fixed by this commit, before it is computed.)
- paired bootstrap (2,000 resamples of the 1,000 test images, seed 42) of macro AUROC(pooled) − macro AUROC(FedAvg);
- 90% percentile interval; **equivalent** if inside (−0.01, +0.01), **FedAvg worse** if entirely above +0.01, otherwise **inconclusive**.
- The same is reported, descriptively, for disease sensitivity.
- Only the corrected federated run is tested; the first run is not.

## 2. Calibration, internal vs external
For DINOv2 and ResNet-18 on the internal test set and on OCTDL (centre crop):
- expected calibration error (ECE, 15 equal-width bins on the top-class probability), multiclass Brier score, mean top-class confidence vs accuracy;
- reliability diagram saved as an image.
Descriptive: no pass/fail rule. Expectation stated in advance: confidence will exceed accuracy more on the external set.

## 3. Failure gallery (drusen called CNV)
Up to 16 drusen scans called CNV from each test set (internal, OCTDL), chosen as the most confident errors, saved as image grids with true label, prediction and probability. For error review only; no metric.

## 4. Throughput
Images per second for each model on the Apple M5 Pro GPU (MPS), batch 64, 224 px, median of 5 timed passes over 1,024 test images after 1 warm-up pass, plus single-image latency (median of 50). Reported as measured on this machine, not a general claim.

## 5. Provenance manifest
`results/MANIFEST.json`: SHA-256 of the data files used (`octmnist_224.npz`, `OCTDL_labels.csv`, `OCTDL.zip`), git commit, Python and package versions, device. Generated from the files, not typed.
