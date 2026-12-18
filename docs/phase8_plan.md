# Phase 8: denoising baselines, noise-aware training, noise severity, more architectures, subgroups
Written 2026-12-16, before any phase-8 model was trained or any phase-8 prediction was made.

## What was already known (stated so that the plan can be judged)
* Phase 7: at one Gaussian noise level (sd 0.04) five target labels gained in both architectures against RAW.
* An exploratory look at the saved phase-7 predictions on 2026-12-15 showed that non-target labels gained almost as
  much (E5v3 and E7v3 above all). The gain may therefore be general denoising. Phase 8 tests this directly.
* Names: the paper calls E1v3 to E7v3 M1 to M7. The code keeps the old names.

Pipelines, strengths, target labels and the NIH test split are unchanged. Nothing is tuned on labels.
The same NIH test split is reused, so phase 8 is not an independent confirmation either.

## New conditions (enhancements_controls.py)
* N: shared preprocessing plus the same non-local means as E5v3 and E7v3, without the target-specific operator.
* B: shared preprocessing plus the same bilateral filter as E2v3 and E3v3, without the target-specific operator.
* CLAHE: contrast limited adaptive histogram equalisation alone (clip limit 2.0, 8 x 8 tiles) on the raw image.
Each gets its own base model, trained like the other conditions.
* RAW+BM3D, RAW+NLM, RAW+DnCNN: the test image is denoised and then given to the unchanged RAW model.
  BM3D uses a wavelet estimate of the noise sd. NLM is the function used in the pipelines. DnCNN (17 layers, 64
  channels, residual) is trained on NIH base-training images only, blind, on both noise types, sd 0 to 0.08.

## Degradations of the NIH test images
* Gaussian noise, sd 0.01, 0.02, 0.04, 0.06, 0.08.
* Quantum noise: the display value x is read as log attenuation with a 50:1 dynamic range, counts are drawn from a
  Poisson distribution and transformed back, so dense regions are noisier. The level is the sd at mid grey, with the
  same five values. This is a simplified model on 8-bit images, not a measured low-dose acquisition.
* The low contrast, under-exposed, over-exposed and blur conditions of phase 7, and clean images.
New random seeds are used. Every method sees exactly the same noisy images.

## 8A. Does the target-specific operator add anything to denoising? (primary question)
Outcome: AUROC of a target label averaged over the five quantum noise levels (primary) and the five Gaussian levels
(secondary). Comparators of each pipeline: RAW, RAW+BM3D, RAW+NLM, RAW+DnCNN, and its own ablation control
(N for E5v3 and E7v3, B for E2v3 and E3v3, P for E1v3, E4v3 and E6v3).
Test: paired DeLong test on the level-averaged AUROC. Benjamini and Hochberg within each noise type over
all pipeline-label pairs, architectures and comparators.
PASS for a target label: above every comparator in every tested architecture, and q < 0.05 against each comparator in at
least one architecture. Round 1 reports EfficientNet-B0 and DenseNet-121. The final verdict uses all four.

## 8B. Is the effect specific to the matched label?
For each pipeline-label pair: AUROC of the matched pipeline minus the mean AUROC of the other six pipelines on that
label, level-averaged, same test. Pipelines that share the label are left out of the mean.
PASS: positive in every architecture and q < 0.05 in at least one.

## 8C. Noise-aware training
RAW, P, N and E1v3 to E7v3 base models are trained again with half of the training samples replaced by a noisy
version of the same image (type at random, sd uniform 0.005 to 0.08, noise added before the pipeline). Checkpoints are selected on the mean of
clean and noisy validation macro AUROC. EfficientNet-B0 and DenseNet-121.
Questions: (1) RAW with noise-aware training against RAW; (2) each pipeline with noise-aware training against RAW
with noise-aware training, on its targets. PASS for (2): positive in both architectures, q < 0.05 in at least one,
quantum noise. Clean AUROC is reported for the cost.

## 8D. CLAHE against RAW and the pipelines
Clean and all degradations, all 14 labels reported, DeLong tests, BH over labels and architectures.

## 8E. More architectures
RAW, P, N, B and E1v3 to E7v3 base models for ResNet-50 and ConvNeXt-Tiny, same recipe. The phase-5 clean test, the phase-6
transfer test and the phase-7 robustness rule are repeated. The rules are kept but "both architectures" becomes
"all four architectures".

## 8F. Subgroups (descriptive)
Change against RAW on the target labels by sex, age (under 45, 45 to 59, 60 and over) and projection (PA, AP; AP is a
proxy for portable images), clean and quantum noise, averaged over architectures, with patient bootstrap 95% intervals.
No pass rule.

## 8G. Untouched external data
If access to a dataset never used in this project is obtained (first choice VinDr-CXR), all final models are applied
once without retraining, with the phase-6 rule. Its details are added here before its labels are opened.

All results are reported, whatever they are. Deviations are listed at the end of this file with their date.

## Deviations
* 2026-12-16, before any phase-8 test result: 8G is not carried out. No new external dataset was obtained, so the
  absence of an independent confirmation on untouched data stays a limitation.
* 2026-12-16, same time: BM3D images are computed once and stored, for speed only.

## 8G (added 2026-12-16, before the CRADI label file was opened and before any round-1 test result)
An untouched data set was found after the entry above: the test part of CRADI (Zenodo record 5493595, CC BY 4.0,
Shanghai, PA radiographs, labels taken from reports with rules by its authors). It was chosen for access, size,
licence and label names only. This replaces the decision not to carry out 8G.

Images: all images that have a row in the label file, one per identifier. Files without a label row are left out and
counted. Same resizing as Indiana (512 px, then 256 px), then the pipelines as they are. No training, calibration,
threshold or selection on CRADI. Negatives are all images without the finding.

| Pipeline | CRADI finding | NIH output |
|---|---|---|
| E1v3 | cardiomegaly | Cardiomegaly |
| E2v3 | any consolidation (small, patchy, consolidation) | max(Consolidation, Pneumonia) |
| E2v3 | pulmonary edema | Edema |
| E3v3 | any consolidation | max(Consolidation, Pneumonia) |
| E4v3 | pleural effusion | Effusion |
| E4v3 | pleural thickening | Pleural_Thickening |
| E5v3 | pulmonary nodule or mass | max(Nodule, Mass) |
| E6v3 | emphysema | Emphysema |
| E7v3 | pneumothorax | Pneumothorax |

A finding with fewer than 20 positive images is reported without a verdict and is left out of the correction.

G1, images as they are (phase-6 rule, four architectures). PASS for a pipeline: above RAW and above P in all four
architectures on every listed finding, and q < 0.05 against RAW in at least one. BH over findings x architectures,
separately for the comparison with RAW and with P.
G2, quantum noise at level 3 (sd 0.04 at mid grey). PASS for a finding: the 8A rule, that is above RAW, RAW+BM3D,
RAW+NLM, RAW+DnCNN and the pipeline's ablation control in all four architectures, and q < 0.05 against each of them
in at least one. BH over findings x architectures x comparators.
The test is run once, after all phase-8 models are trained.

CRADI file check (2026-12-16, after the rules above were fixed, before any prediction): checksums match Zenodo. All 10,440
images have a label row, none left out. Positives: cardiomegaly 554, any consolidation 982, edema 106, effusion 377,
pleural thickening 564, nodule or mass 731, emphysema 67, pneumothorax 201. All findings have at least 20.

## 8H (added 2026-12-16, after the round-1 denoiser results were seen, before any CRADI prediction)
Reason: in 8A no pipeline passed and RAW+DnCNN was the strongest comparator, while E4v3 (effusion) and E5v3 (mass) were above
their ablation controls. New question: does the target-specific pipeline add anything once a strong denoiser has been
applied? This design was suggested by test results, so it is developed on NIH validation images only and confirmed on CRADI.
The automatic CRADI run was held so that 8G and 8H are evaluated in the same single run.

Method DE_k: noisy image, then DnCNN, then pipeline E_kv3 unchanged, then the existing model of E_kv3.
References: D_RAW (DnCNN, then the RAW model; the same as RAW+DnCNN) and D_P (DnCNN, then P, then the P model).

Development: 6,622 NIH base-validation images, five quantum noise levels, EfficientNet-B0 and DenseNet-121, level-averaged
AUROC of the target labels. These images were also used to select checkpoints, equally for all models. A pair is carried forward
if DE_k is above D_RAW and above D_P in both architectures. Labels with fewer than 40 validation positives (pneumonia) cannot be
carried forward.
One further variant is allowed, only for E2v3, E3v3, E5v3 and E7v3 when none of their pairs is carried forward: the same
pipeline without its internal denoiser, with newly trained models. No other variant will be tried.

Confirmation on CRADI, quantum noise level 3, four architectures, pairs carried forward that have a CRADI finding in the
8G table. PASS: above D_RAW and above D_P in all four architectures and q < 0.05 against D_RAW in at least one. BH over
pairs x architectures x the two references. The NIH test result of the carried pairs is reported without a verdict.

Additions of 2026-12-17, after the 8H development result and before any CRADI prediction:
* Development carried forward 8 pairs: E2v3 consolidation and infiltration, E3v3 consolidation, E4v3 effusion, E5v3 mass and
  nodule, E7v3 atelectasis and pneumothorax. The GPU driver failed while noise level 3 was running, so that level is
  computed again and compared; if the repeated numbers change the list, the repeated ones count.
* E2v3, E3v3, E5v3 and E7v3 contain a second denoiser. A third reference is therefore added: D_C, DnCNN followed by the ablation control
  (B for E2v3 and E3v3, N for E5v3 and E7v3). It does not change the list. On CRADI it is tested like the other references.
  A pair that passes against D_RAW and D_P is called target-specific only if it is also above D_C in all four
  architectures with q < 0.05 in at least one. For E4v3 the reference D_P already is its control.
* Order of work: the extra architectures are trained first, then CRADI is run, then the noise-aware models are trained.
  No noise-aware model is used in 8G or 8H. A training that stops after a GPU error is continued from its last epoch.
