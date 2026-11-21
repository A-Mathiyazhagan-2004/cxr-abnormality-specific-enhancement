# Phase 5: redesigned pipelines E1v3 to E7v3 (written 2026-11-19, before any phase-5 result)

Goal: each pipeline, used ALONE as the network input (replacement), improves its own target label(s) over raw
input, for every architecture and dataset tested. Fusion is a secondary analysis only. No segmentation or other
learned model is used inside any pipeline; nothing is tuned on labels.

## Changes (numbers refer to the agreed list)
1. Base model pretrained on each condition's own NIH images (14 labels, same recipe as the raw base model).
   RAW is retrained under the same recipe, so RAW and every E_kv3 start from a model trained on their own input.
2. Per-condition intensity normalisation (mean / std of that condition's NIH training images) instead of the
   ImageNet statistics.
4. Multiscale (Laplacian pyramid) band amplification with PREDEFINED bands replaces CLAHE in E2, E4 and E6.
6. Homomorphic flattening of field-wide exposure (log domain, sigma 128 px, half of the low-pass removed).
7. Percentile intensity standardisation (0.5 / 99.5 %) before every pipeline.
8. E7: structure-tensor coherence weighting (lines of any orientation) replaces the horizontal-only Sobel.
9. Burned-in text, markers and the outer 3 % border are restored to the standardised raw image.
10. Every pipeline runs at the network resolution (256 px cache, 224 px input) on the existing raw cache.
11. One strength value per pipeline, chosen by a label-free rule: the largest value on a fixed grid whose mean
    SSIM to the preprocessed raw image is >= 0.90 on 200 NIH base-training images (calibrate_v3.py).
    Selected: E1v3 1.0, E2v3 0.25, E3v3 2.0, E4v3 0.25, E5v3 1.0, E6v3 2.0, E7v3 2.0.
13. Statistical power: Indiana tasks use 5-fold CV repeated 3 times with different splits (15 folds per model).
Also: denoising that keeps faint lesions (non-local means) replaces Perona-Malik diffusion in E5 and E7, and all
filter sizes are set from the physical size of the finding (field of view 400 mm, 1.56 mm per pixel at 256 px;
NIH median field of view 420 mm from its metadata, JSRT 358 mm).

## How the bands are fixed (no learning)
Laplacian level L at 256 px holds structures of about 2^L to 2^(L+1) px, i.e.
L0 1.6-3 mm, L1 3-6 mm, L2 6-12 mm, L3 12-25 mm, L4 25-50 mm, L5 50-100 mm.

| Pipeline | Target finding and its size | Operator scale |
|---|---|---|
| E1v3 | cardiac border transition, about 14 mm | morphological gradient, 14 mm disc |
| E2v3 | airspace opacity, patches 12-100 mm | band gain L3-L5 |
| E3v3 | air bronchogram lumen, 3-6 mm | unsharp mask sigma 3 mm |
| E4v3 | effusion fluid layer and meniscus, 12-50 mm | band gain L3-L4 |
| E5v3 | nodule 8-30 mm (Fleischner: nodule <= 30 mm) | top-hat at 8, 17, 30 mm |
| E6v3 | peripheral vessels 1.5-6 mm (vascular attenuation) | noise-shrunk band gain L0-L1 |
| E7v3 | fissures, plate-like lines, pleural line | coherence-weighted gain L0-L1 |

## Conditions and models
RAW (retrained), P (shared preprocessing 6, 7, 9 only: control for those steps), E1v3 to E7v3.
EfficientNet-B0 and DenseNet-121.

## Evaluation (primary: replacement on the target labels)
* NIH: each condition's own base model on the leakage-free NIH test split; target-label AUROC, paired DeLong.
* Indiana: the single-abnormality task of each pipeline, 3 x 5-fold CV per model; Wilcoxon over 30 model-fold
  pairs, Benjamini and Hochberg correction.
* JSRT: nodule vs no nodule for E5v3, 3 x 5-fold CV.

## Success criterion (fixed now)
A pipeline genuinely improves its target label if, used alone, it beats RAW in BOTH architectures on every dataset
where the label is tested, with a positive mean change that is significant after correction on Indiana, AND it
beats P (so the gain comes from the abnormality-specific operator, not the shared preprocessing).
All results are reported whatever they show; the original E1 to E7 results stay in the paper.

## Literature (to be cited)
* Laplacian pyramid: Burt and Adelson, IEEE Trans Commun 1983. MUSICA: Vuylsteke and Schoeters, Proc SPIE 2167,
  1994. Dippel et al., IEEE TMI 21(4), 2002 (Laplacian pyramid vs wavelets for radiographs). Xue, Wang and Qin,
  IEEE Access 2024 (pyramid network for digital radiography enhancement). SharpXR, arXiv 2508.08518, 2025.
* Homomorphic filtering: Oppenheim et al., Proc IEEE 1968. PACE (Siracusano et al., 2020) and PACE 2.0
  (Sci Rep 2023, doi 10.1038/s41598-023-49534-y).
* Intensity standardisation and domain shift: Singthongchai and Wangkhamhan, J Imaging 2025. Rafferty et al.,
  arXiv 2509.15107, 2025.
* Non-local means: Buades et al., CVPR 2005. Fast NLM on CXR nodule phantoms: Iranian J Med Phys, 2022.
* Coherence / structure tensor: Weickert, IJCV 31, 1999.
* Soft thresholding: Donoho, IEEE Trans Inf Theory 41, 1995. SSIM: Wang et al., IEEE TIP 13, 2004.
* Nodule size: Fleischner Society glossary (Hansell et al., Radiology 246, 2008).
* All full texts still to be checked before citing in the paper.
