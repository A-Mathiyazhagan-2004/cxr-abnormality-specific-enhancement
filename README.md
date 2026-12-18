# Abnormality-Specific Chest X-ray Enhancement

Code, analysis plans and results for the paper *"What does abnormality-specific enhancement contribute to chest radiograph classification? A controlled evaluation across networks, hospitals and image degradation."*

Seven classical enhancement pipelines, each designed for one radiographic abnormality group, are compared with raw images (RAW). The study has two parts:

* the cue-matched pipelines **E1 to E7**, tested on NIH ChestX-ray14 with five CNNs and three seeds (phases 1 to 4)
* the scale-matched pipelines **M1 to M7**, sized from the physical size of each finding (phases 5 to 8). In the code and result files they are named **E1v3 to E7v3** (M1 = E1v3, ..., M7 = E7v3).

No pipeline uses segmentation or any other learned component, and nothing is tuned on test labels. Analysis plans were written before the corresponding results were seen; later additions and deviations are dated inside the plan files (`docs/`).

## Pipelines

### Cue-matched (E1 to E7)
| Pipeline | Abnormality group | Operators | Proxy labels |
|---|---|---|---|
| E1 | Cardiac silhouette | Anisotropic diffusion, morphological gradient (fused) | Cardiomegaly |
| E2 | Airspace / parenchymal opacity | Bilateral, adaptive gamma, CLAHE | Consolidation, Pneumonia, Infiltration, Edema |
| E3 | Air bronchogram | Bilateral, unsharp masking | Consolidation, Pneumonia |
| E4 | Pleural space | Guided filter, CLAHE | Effusion, Pleural_Thickening |
| E5 | Cavitary / lucent focal lesions | Anisotropic diffusion, top-hat (I + WTH − BTH) | Mass, Nodule |
| E6 | Hyperinflation | Adaptive gamma, CLAHE, unsharp masking | Emphysema |
| E7 | Tracheal / mediastinal position | Anisotropic diffusion, adaptive gamma, \|G_x\| Sobel (fused) | Atelectasis, Pneumothorax |

### Scale-matched (M1 to M7 = E1v3 to E7v3, `enhancements_v3.py`)
Each pipeline is built from four rules: the operator scale matches the physical size of the target finding; text and border regions are masked; the operator works on a Laplacian pyramid, homomorphic, non-local means or structure-tensor representation; and one strength per pipeline is fixed by an image-similarity rule (SSIM ≥ 0.90 to the raw image), not by labels. Strengths: E1 1.0, E2 0.25, E3 2.0, E4 0.25, E5 1.0, E6 2.0, E7 2.0. `P` is the shared preprocessing without the specific operator, used as a second control. `N` and `B` (`enhancements_controls.py`) keep the non-local means of E5v3/E7v3 or the bilateral filter of E2v3/E3v3 and drop the matched operator; they are the ablation controls of phase 8.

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
| 8 | Denoisers (BM3D, NLM, DnCNN) under quantum and Gaussian noise, specificity among pipelines, noise-aware training, CLAHE, ResNet-50 and ConvNeXt-Tiny for all earlier rules, subgroups, untouched CRADI test, DnCNN followed by a pipeline | `docs/phase8_plan.md` (SHA-256 history in `logs/phase8_plan_sha256.txt`) | `noise.py`, `enhancements_controls.py`, `train_p8.py`, `phase8.py`, `phase8_combo.py`, `phase8_external.py`, `phase8_analyze.py`, `run_phase8.sh` | `results/phase8` |

Paper tables and figures are written by `make_v3_tables.py` (`results/analysis/v3_*.csv`) and `make_v3_figures.py` (`results/figures/v3_*.png`).

## Main findings
AUROC changes are in points (AUROC x 100). Network order: EfficientNet-B0 / DenseNet-121 / ResNet-50 / ConvNeXt-Tiny.
* **Clean NIH images:** neither family improved its target labels consistently. The cue-matched pipelines lowered macro AUROC (RAW 0.808; E1 to E7 0.791 to 0.808). No scale-matched target gained in all four networks.
* **Untouched hospital (CRADI, 10,440 images):** M1 (E1v3) raised cardiomegaly AUROC in all four networks against RAW (+2.4 / +0.4 / +1.0 / +1.1) and against P; it passed the rule written in advance. The other six pipelines failed.
* **DnCNN followed by a pipeline on noisy CRADI:** M4 (E4v3) for effusion passed and was target-specific (vs DnCNN alone +2.6 / +0.5 / +2.5 / +1.4). M7 (E7v3) for pneumothorax passed (+3.5 / +4.5 / +8.5 / +3.3) but was not target-specific.
* **Robustness:** M7 pneumothorax was the only target to pass the robustness rule in four networks.
* **Noise:** RAW models trained on clean images collapse under noise (macro AUROC 0.59 to 0.66 averaged over quantum levels), so large gains over RAW are expected. Most of the pipeline gain under noise is denoising: the ablation controls gain similarly, and RAW+DnCNN was better for nearly every target. Noise-aware training was the strongest measure (macro AUROC about 0.61 to 0.72) and left no further gain for any pipeline. CLAHE did not help on clean images and was harmful under noise.
* **Visibility:** local contrast inside radiologist boxes rose by 10.8% (M2) and 7.8% (M4).

Conclusion: abnormality-specific enhancement is a targeted tool for particular findings and conditions (cardiomegaly at a new hospital, effusion after learned denoising, pneumothorax on degraded images), not a general preprocessing step for multi-label classification.

## Running
```bash
conda activate llmenv
pip install -r requirements.txt
# set NIH_ROOT, SUBSET_ROOT and the external dataset paths in config.py
bash run_all.sh            # phase 1
bash run_phase2.sh         # then run_phase3.sh ... run_phase7.sh, run_phase8.sh in order
```
Expected layout: `NIH dataset/images_001..012/images/*.png` plus `Data_Entry_2017.csv`, and `NIH_front_1000/{train,test}/images/*.png`. `download_datasets.py` fetches the freely downloadable NLM sets.

Hardware: one RTX 3050 Laptop GPU (4 GB). Phase 1 stage 1 takes about 3 h for five models; phase 5 trains one base model per condition and architecture.

## Repository contents
* `*.py`, `*.sh`: all code
* `docs/`: analysis plans written before the corresponding results
* `results/`: per-run metrics, histories, test probabilities, statistical tests (`*_tests.csv`, `*_verdict.csv`), tables (`analysis/`) and figures (`figures/`)
* `logs/`: run logs

Not included: model checkpoints and image caches (size), the per-image predictions of phase 8 (about 200 MB, regenerated by `phase8.py` and `phase8_external.py`), and any dataset image.

## Data
No image is redistributed. Obtain the data from the original providers:
* NIH ChestX-ray14 (NIH Clinical Center), Kaggle copy used here: https://www.kaggle.com/datasets/nih-chest-xrays/data
* Shenzhen and Montgomery TB sets: U.S. National Library of Medicine
* Indiana University (Open-i), PNG version: https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university (CC BY-NC-ND 4.0)
* JSRT (Japanese Society of Radiological Technology), Kaggle copy used here: https://www.kaggle.com/datasets/raddar/nodules-in-chest-xrays-jsrt
* CRADI (Chest Radiograph at Diverse Institutes), test part: https://doi.org/10.5281/zenodo.5493595 (CC BY 4.0); see Zhang et al., Communications Medicine 1, 43 (2021)

## Citation
The citation will be added when the paper is published.
