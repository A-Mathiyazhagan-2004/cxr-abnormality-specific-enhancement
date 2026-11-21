"""Figures for the redesigned pipelines: example images (fixed rule) and the degraded-acquisition heatmap."""
import os, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C
from enhancements_v3 import enhance_v3

FIG = os.path.join(C.RESULTS_DIR, "figures"); os.makedirs(FIG, exist_ok=True)
S = json.load(open(os.path.join(C.RESULTS_DIR, "analysis", "phase5_strength.json")))
plt.rcParams.update({"font.family": "serif", "font.size": 9})

# ---- examples: the first NIH test image (index order) that carries exactly one finding, Cardiomegaly excluded so
# that the lung fields are visible; fixed rule, no visual selection.
idx = pd.read_csv(os.path.join(C.CACHE_DIR, "subset_index.csv"))
te = idx[(idx.split == "test") & ~idx["Finding Labels"].str.contains(r"\||No Finding|Cardiomegaly")]
i = te.index[0]
raw = np.memmap(os.path.join(C.CACHE_DIR, "subset_RAW_256.u8"), np.uint8, "r", shape=(len(idx), 256, 256))[i]
conds = ["RAW", "P"] + [f"E{k}v3" for k in range(1, 8)]
fig, ax = plt.subplots(3, 3, figsize=(6.6, 7.0))
for a, c in zip(ax.ravel(), conds):
    a.imshow(raw if c == "RAW" else enhance_v3(np.array(raw), c, S), cmap="gray", vmin=0, vmax=255)
    a.set_title(c if c in ("RAW", "P") else f"{c} (a = {S[c]:g})"); a.axis("off")
fig.suptitle(f"NIH test image ({idx.loc[i, 'Finding Labels']})", y=0.995)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "v3_examples.png"), dpi=200); plt.close(fig)
print("example image", idx.loc[i, "Image Index"], idx.loc[i, "Finding Labels"])

# ---- degraded acquisition heatmap: Δ AUROC vs RAW (×100), * q < 0.05
r = pd.read_csv(os.path.join(C.RESULTS_DIR, "phase7", "R_tests.csv"))
DN = {"D1_low_contrast": "Contrast", "D2_under": "Under", "D3_over": "Over", "D4_noise": "Noise", "D5_blur": "Blur"}
MS = {"efficientnet_b0": "Eff", "densenet121": "Dense"}
rows = list(dict.fromkeys(zip(r.pipeline, r.label)))
cols = [(d, m) for d in DN for m in MS]
M = np.full((len(rows), len(cols)), np.nan); Q = np.ones_like(M)
for _, x in r.iterrows():
    M[rows.index((x.pipeline, x.label)), cols.index((x.degradation, x.model))] = 100 * x.delta_raw
    Q[rows.index((x.pipeline, x.label)), cols.index((x.degradation, x.model))] = x.q_raw
fig, a = plt.subplots(figsize=(7.0, 5.4))
v = 15
im = a.imshow(np.clip(M, -v, v), cmap="RdBu", vmin=-v, vmax=v, aspect="auto")
for y in range(M.shape[0]):
    for x in range(M.shape[1]):
        a.text(x, y, f"{M[y, x]:+.1f}{'*' if Q[y, x] < 0.05 else ''}", ha="center", va="center", fontsize=6.5,
               color="white" if abs(M[y, x]) > 9 else "black")
a.set_xticks(range(len(cols))); a.set_xticklabels([f"{DN[d]}\n{MS[m]}" for d, m in cols], fontsize=7)
a.set_yticks(range(len(rows))); a.set_yticklabels([f"{p}  {l.replace('_', ' ')}" for p, l in rows], fontsize=7.5)
for x in range(1, len(DN)):
    a.axvline(2 * x - 0.5, color="black", lw=0.8)
cb = fig.colorbar(im, ax=a, fraction=0.035, pad=0.02); cb.set_label("ΔAUROC vs RAW (×100), clipped at ±15")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "v3_robust.png"), dpi=200); plt.close(fig)
print("saved figures")
