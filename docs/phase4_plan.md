# Phase 4: improved variants of E1, E4 and E5 (written 2026-11-19, before any phase-4 result)

Why: after phases 1 to 3, E1, E4 and E5 never beat RAW on their own target labels.

Diagnosed failure modes (from the pipeline definitions and the image-change check, not from labels):
* E1: 10 Perona-Malik iterations remove lung texture; the 5 px gradient (512 px) is about 2 px at 224 px;
  re-stretching the sum shifts mean intensity by up to ~60 grey levels.
* E4: CLAHE with 8 x 8 tiles equalises local density and flattens the homogeneous basal opacity of effusion.
* E5: diffusion with kappa 0.10 smooths low-contrast nodules away before the top-hat sees them.

Four variants per pipeline (enhancements.py, VARIANTS): E1a to E1d, E4a to E4d, E5a to E5d (12 in total).

Selection, fixed in advance:
* Tuning set: NIH base-validation patients only (never used for testing): cardiomegaly / effusion /
  nodule or mass vs No Finding (normals subsampled to 2,000, seed 0).
* EfficientNet-B0, NIH base model, 5-fold grouped CV, same protocol as binary_tasks.py.
* For each pipeline, select the variant with the highest pooled out-of-fold AUROC of its fused input
  (raw, variant, raw); ties broken by the replacement input. All 12 tuning results are reported.

Final test (once, no further changes): the selected variant as replacement and as fusion on the Indiana task of
its pipeline with DenseNet-121, EfficientNet-B0 and ConvNeXt-Tiny (5 folds, same RAW runs as phase 2), plus JSRT
for E5. Statistics as in phase 2. The original E1, E4 and E5 results stay in the paper.
