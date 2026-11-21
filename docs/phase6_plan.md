# Phase 6: cross-dataset transfer without retraining (written 2026-11-20 08:40 UTC, before any phase-5 test result)

Question: when a model trained on one hospital's images (NIH) is applied unchanged to another hospital's images
(Indiana, JSRT), does a target pipeline help its target finding? Enhancement operators that standardise contrast
and exposure are expected to reduce the acquisition differences between sites, so the gain, if any, should appear
here even when it does not appear in-domain.

Fixed before running:

## Models
The phase-5 NIH base models (efficientnet_b0 and densenet121; RAW, P and E1v3 to E7v3), each trained on its own
condition's NIH training images and selected on NIH validation macro AUROC. No Indiana or JSRT image is used for
training, fine-tuning, threshold choice or calibration. One model per condition and architecture (no seeds added).

## Test data
All frontal Indiana images in cache/ext_indiana_index.csv and all 247 JSRT images, each processed by the same
condition as the model (RAW model on RAW images, E_kv3 model on E_kv3 images, P model on P images), with that
condition's own normalisation, centre crop 224, no test-time augmentation.

## Target tasks and scores (score = model sigmoid output; max over labels where two are listed)
| Pipeline | Dataset, task (existing labels)      | NIH output used          |
|----------|--------------------------------------|--------------------------|
| E1v3     | Indiana task_cardiomegaly            | Cardiomegaly             |
| E2v3     | Indiana task_airspace_opacity        | max(Consolidation, Pneumonia) |
| E3v3     | Indiana task_airspace_opacity        | max(Consolidation, Pneumonia) |
| E4v3     | Indiana task_effusion                | Effusion                 |
| E5v3     | Indiana task_nodule_mass; JSRT nodule | max(Nodule, Mass)       |
| E6v3     | Indiana task_emphysema               | Emphysema                |
| E7v3     | Indiana task_atelectasis             | Atelectasis              |
Negatives are all other images of that dataset (same definition as the binary tasks).

## Analysis
Delta AUROC = AUROC(E_kv3 model on E_kv3 images) minus AUROC(RAW model on RAW images), same images, paired DeLong
test. Benjamini and Hochberg correction over the 8 tasks x 2 architectures = 16 tests (q = 0.05). The same is
reported for E_kv3 minus P. Non-target labels of each pipeline are reported as well (targeting check).

## Pass rule for a pipeline
1. Delta > 0 in both architectures on every listed task, and
2. Delta > 0 against P in both architectures, and
3. Significant (q < 0.05) in at least one architecture.
Pipelines that meet 1 and 2 but not 3 are reported as "consistent but not significant". All results are reported,
whatever they are. No pipeline, strength or score definition is changed after this point.

---

# Phase 6 add-on analyses A to D (written 2026-11-20 about 08:40 UTC, before running any of them)

All four use existing images, caches and saved test predictions. No model is trained and nothing is tuned.
The pipelines are used exactly as they are (v1 = the E1 to E7 written in the paper, run at 512 px and resized
to 256 px as in the caches; v3 = the phase-5 pipelines with their fixed strengths; P = the phase-5 control).

## A. Local contrast of the finding inside radiologist boxes (primary visibility analysis)
Data: NIH BBox_List_2017.csv (984 boxes on 880 images, 8 findings). Image: original PNG resized to 256 px
(area), the box scaled by 256/1024. For each box: B = box, R = ring obtained by enlarging the box by half its
width and height on every side, minus B, clipped to the image.
Measure: CNR = |mean(B) - mean(R)| / (std(R) + 1e-3) on the [0,1] image. Outcome per box and condition:
r = ln(CNR_condition / CNR_raw).
Target boxes: E1 Cardiomegaly; E2 Infiltrate, Pneumonia; E3 Pneumonia; E4 Effusion; E5 Nodule, Mass;
E7 Atelectasis, Pneumothorax. E6 (emphysema) has no boxes and is not testable here.
Tests per pipeline (v1 and v3 separately), on its target boxes: (A1) r > 0, Wilcoxon signed rank;
(A2) r_Ek > r_P on the same boxes, paired Wilcoxon; (A3) targeting: r on target boxes > r on non-target boxes,
Mann and Whitney. Benjamini and Hochberg over all A tests (q = 0.05).
Pass: mean r > 0 and A1 and A2 significant.

## B. What each pipeline does to the image information (descriptive, no test)
300 NIH test images (random, seed 0) from the existing 256 px caches, conditions RAW, P, E1 to E7, E1v3 to E7v3:
Shannon entropy of the 8-bit histogram, SSIM to RAW, and per Laplacian pyramid level L0 to L5
(about 1.6 to 100 mm) the ratio of detail RMS, condition over RAW.

## C. Low-contrast subgroup (phase-2 NIH models, 5 architectures x 3 seeds, saved test predictions)
Contrast score of each NIH test image = standard deviation of the RAW 256 px image over its central 80 %
(computed from pixels only). Tertiles of this score. For each pipeline k and run (architecture, seed):
d = [AUROC(E_k) - AUROC(RAW)] in the lowest tertile minus the same in the highest tertile, averaged over the
target labels of k. Hypothesis: d > 0 (enhancement helps low-contrast images more). Wilcoxon over the 15 runs,
BH over the 7 pipelines. The gain in the lowest tertile alone is also reported.

## D. Raw plus enhanced ensemble (same saved predictions)
For run (architecture m, seed s): ens_E = mean(RAW_s, E_k,s) and the control ens_R = mean(RAW_s, RAW_(s+1 mod 3)).
Delta = AUROC(ens_E) - AUROC(ens_R), averaged over the target labels of k. Wilcoxon over the 15 runs, BH over the
7 pipelines. Pass: mean Delta > 0, q < 0.05, and Delta > 0 (mean over seeds) in at least 4 of the 5 architectures.
Non-target labels are reported as well.

All outcomes are reported, positive or negative.

---

# Phase 7: overnight inference-only analyses (written 2026-11-20 16:55 UTC, before running any of them)

All three use the phase-5 NIH base models exactly as trained (efficientnet_b0 and densenet121; RAW, P, E1v3 to
E7v3, fixed strengths, own normalisation, centre crop 224, no test-time augmentation). Nothing is trained, tuned or
selected. Target labels on NIH are those in results/analysis/targeting.csv (the same as the phase-5 test).
All outcomes are reported, positive or negative.

## R. Robustness to degraded acquisition (NIH test split, 1300 images)
Motivation: enhancement is meant for poor-quality radiographs; the clean test set does not contain many.
Each RAW 256 px test image x in [0,1] is degraded by one of five fixed operations, then processed by the
condition's own pipeline (identity for RAW) and scored by that condition's model:
D1 low contrast: m + 0.5 (x - m), m = image mean.  D2 under-exposure: x^1.8.  D3 over-exposure: x^0.55.
D4 noise: x + N(0, 0.04^2), generator seeded with the image row number.  D5 blur: Gaussian, sigma 1.5 px.
Values are clipped to [0,1] and stored as 8 bit before the pipeline.
Primary outcome, per pipeline, target label, architecture and degradation:
Delta = AUROC(E_kv3 model on degraded E_kv3 images) minus AUROC(RAW model on degraded RAW images), paired DeLong.
The same against P. Secondary: robustness gap = [AUROC_k(degraded) - AUROC_k(clean)] - [same for RAW].
BH over all primary tests (vs RAW) together; the tests vs P are corrected separately.
Pass for a (pipeline, target label): Delta > 0 in both architectures in at least 4 of the 5 degradations, and
q < 0.05 in at least one of those. "Consistent, not significant" if only the first part holds.

## G. Where the model looks: Grad-CAM inside radiologist boxes
Images: NIH BBox_List_2017 images that are not in the base-model training split (base_index.csv split == train),
original PNG resized to 256 px (area), processed by each condition. Grad-CAM on the last convolutional block
(model.features), for the box's own label output (Infiltrate -> Infiltration), upsampled to 224 px and placed in
the 256 px frame (crop offset 16). Box scaled by 256/1024 and clipped to the crop.
Measures per box: energy = CAM mass inside the box / total CAM mass; hit = CAM maximum inside the box.
Target boxes as in analysis A (E1 Cardiomegaly; E2 Infiltrate, Pneumonia; E3 Pneumonia; E4 Effusion;
E5 Nodule, Mass; E7 Atelectasis, Pneumothorax; E6 untestable).
Test: paired Wilcoxon of energy(E_kv3) - energy(RAW) on the pipeline's target boxes, per architecture; the same
vs P. BH over the 6 pipelines x 2 architectures x 2 comparisons = 24 tests.
Pass: mean difference vs RAW > 0 in both architectures and q < 0.05 in at least one. Hit rates are descriptive.

## E. Raw plus enhanced ensemble with the phase-5 models
ens_k = mean(p_RAW, p_E_kv3); control ens_P = mean(p_RAW, p_P) (a second, generic view of the same image).
NIH test: per target label and architecture, AUROC(ens_k) - AUROC(ens_P) and AUROC(ens_k) - AUROC(RAW alone),
paired DeLong. Cross-dataset (phase-6 tasks and scores, saved predictions): the same on each task.
BH separately within NIH and within cross-dataset (comparison vs ens_P is primary).
Pass for a (pipeline, label or task): ens_k > ens_P in both architectures and q < 0.05 in at least one.
