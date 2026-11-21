"""Draws the experimental workflow figure (Fig. 1): shared data on top, then two columns (Part 1: original
pipelines E1 to E7, phases 1 to 4; Part 2: redesigned pipelines E1v3 to E7v3, phases 5 to 7), then evaluation."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import config as C

BLUE, ORANGE, GREEN, PURPLE, GREY = "#dbe9f6", "#fde2c8", "#d5efd5", "#e8def5", "#eeeeee"
W, H = 12.0, 12.75
L, R, CW = 0.1, 6.1, 5.8          # left column x, right column x, column width


def box(ax, x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec="#333", lw=1))
    ax.text(x + w / 2, y + h - 0.16, title, ha="center", va="top", fontsize=9.5, weight="bold")
    ax.text(x + w / 2, y + (h - 0.35) / 2, body, ha="center", va="center", fontsize=8.3, linespacing=1.35)


def down(ax, x, y1, y2):
    ax.annotate("", xy=(x, y2), xytext=(x, y1), arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#333"))


fig, ax = plt.subplots(figsize=(W, H - 2.2)); ax.set_xlim(0, W); ax.set_ylim(2.2, H); ax.axis("off")

# shared data
box(ax, 0.1, 11.2, 3.75, 1.5, "NIH ChestX-ray14",
    "112,120 images, 30,805 patients\nall patients of NIH_front_1000 removed\nbase set: 66,630 images", BLUE)
box(ax, 4.12, 11.2, 3.75, 1.5, "NIH_front_1000",
    "patient-disjoint split\ntrain 4,507 / val 760 / test 1,300\n14 labels; 709 radiologist boxes", BLUE)
box(ax, 8.15, 11.2, 3.75, 1.5, "External data",
    "Indiana University (Kaggle): 3,818 frontal\nShenzhen and Montgomery TB: 800\nJSRT nodules: 247", BLUE)

ax.text(L + CW / 2, 10.72, "Part 1: original pipelines (phases 1 to 4)", ha="center", fontsize=10.5, weight="bold")
ax.text(R + CW / 2, 10.72, "Part 2: redesigned pipelines (phases 5 to 7)", ha="center", fontsize=10.5, weight="bold")

# pipelines
box(ax, L, 8.85, CW, 1.65, "Seven pipelines E1 to E7",
    "E1 cardiac silhouette   E2 opacity   E3 air bronchogram\n"
    "E4 pleural effusion   E5 cavity and nodule\n"
    "E6 hyperinflation   E7 tracheal position\n"
    "applied at 512 px, network input 224 px; operator validity check", ORANGE)
box(ax, R, 8.85, CW, 1.65, "Redesigned pipelines E1v3 to E7v3",
    "operator scale set by the physical size of each finding\n"
    "Laplacian pyramid, homomorphic, non-local means, structure tensor\n"
    "text and border masked; no learned component\n"
    "strength fixed by SSIM ≥ 0.90 to the raw image; control P", ORANGE)

# base models
box(ax, L, 7.05, CW, 1.3, "Five CNNs trained on the raw base set",
    "ResNet50, DenseNet121, EfficientNet B0, MobileNetV2,\nConvNeXt Tiny; ImageNet initialisation, 14 label BCE", GREEN)
box(ax, R, 7.05, CW, 1.3, "One base model per condition",
    "EfficientNet B0 and DenseNet121 trained on the base set\nprocessed with RAW, P or E1v3 to E7v3 (18 models)", GREEN)

# experiments
box(ax, L, 4.4, CW, 2.15, "Experiments",
    "Replacement: E_k replaces the raw input, 5 models x 3 seeds\n"
    "(early layers frozen; full fine-tuning control for E2, E3)\n"
    "Fusion F1 to F7: input channels [RAW, E_k, RAW]\n"
    "Single abnormality tasks: Indiana findings vs normal,\n"
    "TB vs normal, JSRT nodules; 448 px input for E5 and E7;\n"
    "improved E1, E4, E5 variants chosen on NIH validation", PURPLE)
box(ax, R, 4.4, CW, 2.15, "Pre-registered analyses",
    "NIH test: target labels against RAW and P\n"
    "Single abnormality tasks (Indiana, JSRT), repeated runs\n"
    "Cross-dataset transfer without retraining\n"
    "Robustness to five simulated degradations\n"
    "Grad-CAM energy inside radiologist boxes\n"
    "RAW + pipeline ensemble; local contrast inside boxes", PURPLE)

# evaluation
box(ax, 0.1, 2.25, 11.8, 1.3, "Evaluation",
    "per-label and macro AUROC, AUPRC, F1;  paired DeLong tests against RAW with Benjamini and Hochberg correction;\n"
    "patient-clustered bootstrap CIs;  Wilcoxon tests over models, seeds or folds;  pass rules fixed before the results", GREY)

for x in (1.975, 6.0, 10.025):
    down(ax, x, 11.2, 10.95)
for x in (L + CW / 2, R + CW / 2):
    down(ax, x, 8.85, 8.37)
    down(ax, x, 7.05, 6.57)
    down(ax, x, 4.4, 3.57)

os.makedirs(os.path.join(C.RESULTS_DIR, "figures"), exist_ok=True)
plt.savefig(os.path.join(C.RESULTS_DIR, "figures", "pipeline.png"), dpi=200, bbox_inches="tight")
print("ok")
