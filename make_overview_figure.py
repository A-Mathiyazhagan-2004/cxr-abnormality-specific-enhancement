"""Overview figure for the methodology: a schematic chest (lungs, trachea, heart) in the centre, with one arrow per
pipeline from the anatomical region of its abnormality group to a pair of images (raw | enhanced).

Example selection rule (fixed, no manual picking): for each pipeline, among NIH_front_1000 TEST images whose only
finding is the shown proxy label, take the image with the highest mean predicted probability for that label from
the three raw-trained DenseNet-121 fine-tuning seeds (i.e. a clear, typical case as judged by a model that never saw
any enhanced image). Images are processed at 512 x 512 with the original pipelines E1 to E7 (enhancements.py).
NIH ChestX-ray14 images are public (NIH Clinical Center)."""
import os, numpy as np, pandas as pd, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Ellipse, FancyArrowPatch, FancyBboxPatch, Circle
from matplotlib.path import Path
import config as C
from enhancements import enhance

SHOW = {  # pipeline: (group name, proxy label shown)
    "E1": ("Cardiac silhouette", "Cardiomegaly"),
    "E2": ("Airspace opacity", "Consolidation"),
    "E3": ("Air bronchogram", "Pneumonia"),
    "E4": ("Pleural space", "Effusion"),
    "E5": ("Focal lesion", "Mass"),
    "E6": ("Hyperinflation", "Emphysema"),
    "E7": ("Tracheal / mediastinal position", "Pneumothorax"),
}
OPS = {"E1": "AD, morphological gradient", "E2": "Bilateral, AGC, CLAHE", "E3": "Bilateral, unsharp masking",
       "E4": "Guided filter, CLAHE", "E5": "AD, top-hat contrast", "E6": "AGC, CLAHE, unsharp masking",
       "E7": "AD, AGC, Sobel Gₓ"}
COL = {"E1": "#D55E00", "E2": "#E69F00", "E3": "#009E73", "E4": "#0072B2", "E5": "#CC79A7", "E6": "#3A9AD9",
       "E7": "#6A3D9A"}


def pick_examples():
    idx = pd.read_csv(os.path.join(C.CACHE_DIR, "subset_index.csv"))
    te = idx[idx.split == "test"].reset_index(drop=True)
    prob = np.mean([np.load(os.path.join(C.RESULTS_DIR, "finetune", "densenet121", f"RAW_s{s}_test_prob.npy"))
                    for s in range(3)], 0)
    assert len(prob) == len(te)
    out, used = {}, []
    for e, (_, lab) in SHOW.items():
        has = te["Finding Labels"].str.split("|").apply(lambda s: lab in s) & ~te["Patient ID"].isin(used)
        nlab = te["Finding Labels"].str.count(r"\|") + 1
        cand = te.index[has & (nlab == nlab[has].min())]  # single-finding images, else the fewest co-findings
        j = cand[np.argmax(prob[cand, C.LABELS.index(lab)])]
        out[e] = te.loc[j, "path"]; used.append(te.loc[j, "Patient ID"])
        print(e, lab, te.loc[j, "Image Index"], te.loc[j, "Finding Labels"], len(cand), "candidates")
    return out


def lung_path(side):
    """Schematic lung outline in data coordinates (centre figure axes, x in [-1, 1], y in [0, 2])."""
    s = -1 if side == "R" else 1  # image left = patient right
    v = [(0.10, 1.62), (0.10, 1.75), (0.22, 1.86), (0.34, 1.80),          # apex
         (0.62, 1.62), (0.84, 1.10), (0.86, 0.42),                            # lateral wall
         (0.62, 0.28), (0.36, 0.40), (0.14, 0.50),                            # diaphragm dome
         (0.16, 1.00), (0.10, 1.40), (0.10, 1.62)]
    if side == "L":  # cardiac notch on the patient's left lung
        v[8:11] = [(0.40, 0.42), (0.30, 0.70), (0.26, 1.05)]
    codes = [Path.MOVETO] + [Path.CURVE4] * 12
    return Path([(s * x, y) for x, y in v], codes)


def draw_chest(ax):
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(0.05, 2.25); ax.set_aspect("equal"); ax.axis("off")
    for side in "RL":
        ax.add_patch(PathPatch(lung_path(side), fc="#F6C9C4", ec="#B5544B", lw=1.4, zorder=2))
    # trachea and main bronchi
    ax.add_patch(FancyBboxPatch((-0.055, 1.55), 0.11, 0.62, boxstyle="round,pad=0.01,rounding_size=0.04",
                                fc="#DCE6F0", ec="#5B7A99", lw=1.2, zorder=3))
    for sgn in (-1, 1):
        ax.plot([0, sgn * 0.20, sgn * 0.30], [1.56, 1.40, 1.22], color="#5B7A99", lw=3.0, solid_capstyle="round", zorder=3)
        ax.plot([sgn * 0.20, sgn * 0.36], [1.40, 1.38], color="#5B7A99", lw=1.8, solid_capstyle="round", zorder=3)
    for k in range(9):  # tracheal rings
        ax.plot([-0.05, 0.05], [1.62 + 0.06 * k] * 2, color="#5B7A99", lw=0.6, zorder=4)
    # heart
    ax.add_patch(Ellipse((0.14, 0.78), 0.66, 0.56, angle=-32, fc="#E07B6F", ec="#9E3B31", lw=1.3, zorder=4, alpha=0.95))
    # E2 opacity patch, E3 branching airways, E5 mass, E4 fluid meniscus
    ax.add_patch(Ellipse((-0.58, 1.18), 0.30, 0.24, fc="#C9A27A", ec="none", alpha=0.75, zorder=3))
    for (x0, y0, x1, y1) in [(-0.30, 1.22, -0.48, 0.92), (-0.48, 0.92, -0.60, 0.72), (-0.48, 0.92, -0.38, 0.70),
                             (-0.60, 0.72, -0.68, 0.58), (-0.60, 0.72, -0.52, 0.56)]:
        ax.plot([x0, x1], [y0, y1], color="#5B7A99", lw=1.2, zorder=3)
    ax.add_patch(Circle((0.55, 1.42), 0.07, fc="#8E6BA8", ec="#4B2F63", lw=1.0, zorder=4))
    fluid = Path([(0.58, 0.36), (0.80, 0.36), (0.83, 0.64), (0.74, 0.46), (0.58, 0.36), (0.58, 0.36)],
                 [Path.MOVETO, Path.CURVE3, Path.CURVE3, Path.CURVE3, Path.CURVE3, Path.CLOSEPOLY])
    ax.add_patch(PathPatch(fluid, fc="#7FB3E0", ec="#0072B2", lw=0.8, alpha=0.9, zorder=3))
    # sides
    ax.text(-0.98, 0.10, "R", fontsize=8, color="#555", ha="left", va="bottom")
    ax.text(0.98, 0.10, "L", fontsize=8, color="#555", ha="right", va="bottom")


ANCHOR = {"E7": (0.0, 2.12), "E6": (-0.30, 1.78), "E5": (0.55, 1.42), "E2": (-0.58, 1.18), "E1": (0.30, 0.80),
          "E3": (-0.60, 0.70), "E4": (0.76, 0.45)}


def main():
    ex = pick_examples()
    W, H = 7.2, 5.6
    fig = plt.figure(figsize=(W, H))
    img_w = 1.02 / W; img_h = 1.02 / H; gap = 0.04 / W
    pair_w = 2 * img_w + gap
    col_x = {"L": 0.015, "C": 0.5 - pair_w / 2, "R": 0.985 - pair_w}
    row_y = {0: 0.705, 1: 0.395, 2: 0.085}
    slots = {"E6": ("L", 0), "E7": ("C", 0), "E5": ("R", 0), "E2": ("L", 1), "E1": ("R", 1), "E3": ("L", 2), "E4": ("R", 2)}
    chest = fig.add_axes([0.335, 0.0, 0.33, 0.69]); draw_chest(chest); chest.apply_aspect()
    for e, (cx, r) in slots.items():
        x0, y0 = col_x[cx], row_y[r]
        im = cv2.resize(cv2.imread(ex[e], cv2.IMREAD_GRAYSCALE), (C.ENHANCE_SIZE, C.ENHANCE_SIZE), interpolation=cv2.INTER_AREA)
        for k, (arr, tag) in enumerate([(im, "Raw"), (enhance(im, e), e)]):
            a = fig.add_axes([x0 + k * (img_w + gap), y0, img_w, img_h])
            a.imshow(arr, cmap="gray", vmin=0, vmax=255); a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_color(COL[e] if k else "#888"); sp.set_linewidth(1.6 if k else 0.6)
            a.text(0.03, 0.97, tag, transform=a.transAxes, fontsize=6.5, color="white", va="top", ha="left",
                   fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", fc=COL[e] if k else "#444", ec="none"))
        grp, lab = SHOW[e]
        fig.text(x0 + pair_w / 2, y0 + img_h + 0.040, f"{e}: {grp}", ha="center", va="bottom", fontsize=7.6,
                 fontweight="bold", color=COL[e])
        fig.text(x0 + pair_w / 2, y0 + img_h + 0.010, OPS[e], ha="center", va="bottom", fontsize=6.2, color="#333")
        fig.text(x0 + pair_w / 2, y0 - 0.008, f"Example label: {lab.replace('_', ' ')}", ha="center", va="top",
                 fontsize=6.0, color="#555", style="italic")
        # arrow from the anatomical anchor to the nearest edge of the image pair
        ax_pt = chest.transData.transform(ANCHOR[e]); fx, fy = fig.transFigure.inverted().transform(ax_pt)
        if cx == "L":
            tx, ty = x0 + pair_w + 0.005, y0 + img_h / 2
        elif cx == "R":
            tx, ty = x0 - 0.005, y0 + img_h / 2
        else:
            tx, ty = x0 + pair_w / 2, y0 - 0.035
        fig.patches.append(FancyArrowPatch((fx, fy), (tx, ty), transform=fig.transFigure, arrowstyle="-|>",
                                           mutation_scale=9, lw=1.3, color=COL[e], shrinkA=2, shrinkB=1,
                                           connectionstyle="arc3,rad=0.0", zorder=10))
        fig.patches.append(Circle((fx, fy), 0.006, transform=fig.transFigure, fc=COL[e], ec="white", lw=0.6, zorder=11))
    out = os.path.join(C.RESULTS_DIR, "figures", "overview_pipelines.png")
    fig.savefig(out, dpi=300, facecolor="white")
    print(out, {e: os.path.basename(p) for e, p in ex.items()})


if __name__ == "__main__":
    main()
