# Abnormality-Specific Chest X-ray Enhancement

Code, analysis plans and results for the paper *"Abnormality-Specific Enhancement of Chest Radiographs: A Controlled Multi-Architecture Evaluation of Seven Targeted Preprocessing Pipelines."*

Seven classical enhancement pipelines, each designed for one radiographic abnormality group, are compared with raw images (RAW). The study has two parts:

* the original pipelines **E1 to E7**, tested on NIH ChestX-ray14 with five CNNs and three seeds (phases 1 to 4)
* the redesigned pipelines **E1v3 to E7v3**, sized from the physical size of each finding (phases 5 to 7)

No pipeline uses segmentation or any other learned component, and nothing is tuned on test labels. Every analysis from phase 2 on was written down in `docs/` before its results were seen.

## Pipelines

### Original (E1 to E7)
| Pipeline | Abnormality group | Operators | Proxy labels |
|---|---|---|---|
| E1 | Cardiac silhouette | Anisotropic diffusion, morphological gradient (fused) | Cardiomegaly |
| E2 | Airspace / parenchymal opacity | Bilateral, adaptive gamma, CLAHE | Consolidation, Pneumonia, Infiltration, Edema |
| E3 | Air bronchogram | Bilateral, unsharp masking | Consolidation, Pneumonia |
| E4 | Pleural space | Guided filter, CLAHE | Effusion, Pleural_Thickening |
| E5 | Cavitary / lucent focal lesions | Anisotropic diffusion, top-hat (I + WTH − BTH) | Mass, Nodule |
| E6 | Hyperinflation | Adaptive gamma, CLAHE, unsharp masking | Emphysema |
| E7 | Tracheal / mediastinal position | Anisotropic diffusion, adaptive gamma, \|G_x\| Sobel (fused) | Atelectasis, Pneumothorax |

### Redesigned (E1v3 to E7v3, `enhancements_v3.py`)
Each pipeline is built from four rules: the operator scale matches the physical size of the target finding; text and border regions are masked; the operator works on a Laplacian pyramid, homomorphic, non-local means or structure-tensor representation; and one strength per pipeline is fixed by an image-similarity rule (SSIM ≥ 0.90 to the raw image), not by labels. Strengths: E1 1.0, E2 0.25, E3 2.0, E4 0.25, E5 1.0, E6 2.0, E7 2.0. `P` is the shared preprocessing without the specific operator, used as a second control.

## Phases
| Phase | Question | Plan | Main scripts | Results |
|---|---|---|---|---|
| 1 | Replacement in 14-label NIH classification, 5 CNNs × 3 seeds, plus a full fine-tuning control | in paper | `prepare_*_cache.py`, `train_base.py`, `finetune.py`, `analyze.py`, `analyze_full.py` | `results/base`, `finetune`, `finetune_full` |
| 2 | Corrected E3; TB (Shenzhen + Montgomery); Indiana single-abnormality tasks; raw-preserving fusion F1 to F7 | `run_phase2.sh` header | `binary_tasks.py`, `fusion.py`, `analyze_phase2.py` | `results/binary`, `fusion`, `archive_E3_v1` |
| 3 | E5 and E7 at native resolution (448 px); JSRT nodules | `run_phase3.sh` header | `binary_tasks.py` | `results/binary` |
| 4 | Improved E1, E4, E5 variants selected on NIH validation only | `docs/phase4_plan.md` | `tune_variants.py` | `results/binary` |
| 5 | Redesigned E1v3 to E7v3: per-condition base models (EfficientNet-B0, DenseNet-121), NIH test and single-abnormality tasks | `docs/phase5_plan.md` | `enhancements_v3.py`, `calibrate_v3.py`, `eval_p5_nih.py` | `results/phase5_nih`, `binary5` |
| 6 | Cross-dataset transfer without retraining (Indiana, JSRT); box contrast; image information | `docs/phase6_plan.md` | `phase6_cross.py`, `phase6_quick.py` | `results/phase6` |
| 7 | Robustness to degraded images (D1 to D5), Grad-CAM energy in radiologist boxes, RAW + pipeline ensemble | `docs/phase6_plan.md` (phase 7 section) | `phase7.py` | `results/phase7` |

Paper tables and figures are written by `make_v3_tables.py` (`results/analysis/v3_*.csv`) and `make_v3_figures.py` (`results/figures/v3_*.png`).

## Main findings
* **Multi-label classification of clean images:** no pipeline improved its target labels. The original pipelines lowered macro AUROC (RAW 0.808; E1 to E7 0.791 to 0.808), with 67 significant per-label decreases out of 420 tests and no significant increase. The redesigned pipelines did not improve their target labels either.
* **Single-abnormality tasks (redesign):** consistent gains for airspace opacity with E3v3 (+0.18 / +0.58 AUROC points, EfficientNet / DenseNet, 6 of 6 repeats up) and for nodule/mass with E5v3 (+0.28 / +2.00), not significant after correction.
* **Visibility:** local contrast inside radiologist boxes rose by 10.8% (E2v3) and 7.8% (E4v3).
* **Robustness:** under image noise the pipelines gave large significant gains in both architectures (for example E2v3 edema +14.6 / +36.9 AUROC points). E7v3 pneumothorax passed the strict pre-registered robustness rule.
* **Cross-dataset, Grad-CAM, ensemble:** no pipeline passed the pre-registered rule.

Conclusion: abnormality-specific enhancement is best used for one target abnormality, on images of variable quality, and always tested against a raw-input control.

## Running
```bash
conda activate llmenv
pip install -r requirements.txt
# set NIH_ROOT, SUBSET_ROOT and the external dataset paths in config.py
bash run_all.sh            # phase 1
bash run_phase2.sh         # then run_phase3.sh ... run_phase7.sh in order
```
Expected layout: `NIH dataset/images_001..012/images/*.png` plus `Data_Entry_2017.csv`, and `NIH_front_1000/{train,test}/images/*.png`. `download_datasets.py` fetches the freely downloadable NLM sets.

Hardware: one RTX 3050 Laptop GPU (4 GB). Phase 1 stage 1 takes about 3 h for five models; phase 5 trains one base model per condition and architecture.

## Repository contents
* `*.py`, `*.sh`: all code
* `docs/`: analysis plans written before the corresponding results
* `results/`: per-run metrics, histories, test probabilities, statistical tests (`*_tests.csv`, `*_verdict.csv`), tables (`analysis/`) and figures (`figures/`)
* `logs/`: run logs

Not included: model checkpoints and image caches (size), and any dataset image.

## Data
No image is redistributed. Obtain the data from the original providers:
* NIH ChestX-ray14: NIH Clinical Center
* Shenzhen and Montgomery TB sets: U.S. National Library of Medicine
* Indiana University (Open-i), PNG version: https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university (CC BY-NC-ND 4.0)
* JSRT: Japanese Society of Radiological Technology, http://db.jsrt.or.jp/eng.php

## Citation
The citation will be added when the paper is published.
