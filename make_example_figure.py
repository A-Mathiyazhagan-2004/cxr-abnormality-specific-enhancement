"""Qualitative figure: one example image per target abnormality under all 8 conditions."""
import os, time, numpy as np, pandas as pd, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C
from enhancements import enhance

EXAMPLES = ["Cardiomegaly", "Consolidation", "Effusion", "Nodule", "Emphysema", "Pneumothorax"]


def main():
    meta = pd.read_csv(C.NIH_META)
    test = set(os.listdir(os.path.join(C.SUBSET_ROOT, "test", "images")))
    m = meta[meta["Image Index"].isin(test)]
    picks = []
    for lab in EXAMPLES:
        cand = m[m["Finding Labels"] == lab]  # prefer a single-label example
        if len(cand) == 0:
            cand = m[m["Finding Labels"].str.contains(lab)]
        cand = cand[~cand["Image Index"].isin([p[1] for p in picks])]
        r = cand.iloc[0]
        picks.append((lab, r["Image Index"]))
    fig, ax = plt.subplots(len(picks), len(C.CONDITIONS), figsize=(2.1 * len(C.CONDITIONS), 2.2 * len(picks)))
    times = {c: [] for c in C.CONDITIONS}
    for i, (lab, f) in enumerate(picks):
        im = cv2.imread(os.path.join(C.SUBSET_ROOT, "test", "images", f), cv2.IMREAD_GRAYSCALE)
        im = cv2.resize(im, (C.ENHANCE_SIZE, C.ENHANCE_SIZE), interpolation=cv2.INTER_AREA)
        for j, c in enumerate(C.CONDITIONS):
            t = time.time(); e = enhance(im, c); times[c].append(time.time() - t)
            ax[i, j].imshow(e, cmap="gray", vmin=0, vmax=255)
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title(c, fontsize=11)
            if j == 0:
                ax[i, j].set_ylabel(lab, fontsize=10)
    plt.tight_layout()
    os.makedirs(os.path.join(C.RESULTS_DIR, "figures"), exist_ok=True)
    out = os.path.join(C.RESULTS_DIR, "figures", "enhancement_examples.png")
    plt.savefig(out, dpi=150)
    print(out)
    print({c: round(1000 * float(np.mean(v)), 1) for c, v in times.items()}, "ms per 512px image")


if __name__ == "__main__":
    main()
