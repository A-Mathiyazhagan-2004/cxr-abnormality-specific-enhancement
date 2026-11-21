"""Phase 6 add-on analyses A to D (docs/phase6_plan.md). No training, no tuning.

python phase6_quick.py A   # local contrast inside NIH radiologist boxes
python phase6_quick.py B   # image information per pipeline
python phase6_quick.py CD  # low-contrast subgroup and raw + enhanced ensemble on saved phase-2 predictions
"""
import os, sys, json, glob
import numpy as np, pandas as pd, cv2
from multiprocessing import Pool
from scipy.stats import wilcoxon, mannwhitneyu
from sklearn.metrics import roc_auc_score
import config as C
from enhancements import enhance
from enhancements_v3 import enhance_v3, pyramid
from prepare_base_cache import index_nih_images

OUT = os.path.join(C.RESULTS_DIR, "phase6"); os.makedirs(OUT, exist_ok=True)
STRENGTHS = json.load(open(os.path.join(C.RESULTS_DIR, "analysis", "phase5_strength.json")))
V1 = ["E1", "E2", "E3", "E4", "E5", "E6", "E7"]
V3 = [c + "v3" for c in V1]
BOX_TARGETS = {"E1": ["Cardiomegaly"], "E2": ["Infiltrate", "Pneumonia"], "E3": ["Pneumonia"], "E4": ["Effusion"],
               "E5": ["Nodule", "Mass"], "E7": ["Atelectasis", "Pneumothorax"]}
NIH_TARGETS = {r.condition: r.targets.split("|") for r in
               pd.read_csv(os.path.join(C.RESULTS_DIR, "analysis", "targeting.csv")).itertuples()}


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


# ------------------------------------------------------------------ A
def cnr(x, box):
    x0, y0, w, h = box; H, W = x.shape
    bx0, by0, bx1, by1 = int(round(x0)), int(round(y0)), int(round(x0 + w)), int(round(y0 + h))
    rx0, ry0 = max(0, int(round(x0 - w / 2))), max(0, int(round(y0 - h / 2)))
    rx1, ry1 = min(W, int(round(x0 + 1.5 * w))), min(H, int(round(y0 + 1.5 * h)))
    bx0, by0, bx1, by1 = max(0, bx0), max(0, by0), min(W, max(bx1, bx0 + 1)), min(H, max(by1, by0 + 1))
    m = np.zeros_like(x, bool); m[ry0:ry1, rx0:rx1] = True
    b = np.zeros_like(x, bool); b[by0:by1, bx0:bx1] = True
    ring = m & ~b
    if ring.sum() < 10 or b.sum() < 4:
        return np.nan
    return abs(x[b].mean() - x[ring].mean()) / (x[ring].std() + 1e-3)


def work_a(item):
    path, boxes = item
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    s = 256 / im.shape[0]
    raw256 = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)
    im512 = cv2.resize(im, (512, 512), interpolation=cv2.INTER_AREA)
    imgs = {"RAW1": cv2.resize(im512, (256, 256), interpolation=cv2.INTER_AREA), "RAW3": raw256}
    for c in V1:
        imgs[c] = cv2.resize(enhance(im512, c), (256, 256), interpolation=cv2.INTER_AREA)
    for c in ["P"] + V3:
        imgs[c] = enhance_v3(raw256, c, STRENGTHS)
    rows = []
    for lab, bx in boxes:
        bx = [v * s for v in bx]
        rows.append({"label": lab, **{c: cnr(v.astype(np.float32) / 255, bx) for c, v in imgs.items()}})
    return rows


def run_a():
    bb = pd.read_csv(os.path.join(C.NIH_ROOT, "BBox_List_2017.csv")).iloc[:, :6]
    bb.columns = ["img", "label", "x", "y", "w", "h"]
    paths = index_nih_images()
    items = [(paths[g], list(zip(d.label, d[["x", "y", "w", "h"]].values.tolist()))) for g, d in bb.groupby("img")]
    with Pool(4) as pool:
        res = [r for rr in pool.imap(work_a, items, chunksize=4) for r in rr]
    df = pd.DataFrame(res); df.to_csv(os.path.join(OUT, "A_box_cnr.csv"), index=False)
    out = []
    for ver, conds, raw in (("v1", V1, "RAW1"), ("v3", V3, "RAW3")):
        rP = np.log(df.P / df.RAW3)
        for c in conds:
            k = c[:2]
            if k not in BOX_TARGETS:
                continue
            r = np.log(df[c] / df[raw]); tgt = df.label.isin(BOX_TARGETS[k])
            ok = np.isfinite(r) & np.isfinite(rP)
            rt, rn, pt = r[tgt & ok], r[~tgt & ok], rP[tgt & ok]
            out.append(dict(version=ver, pipeline=c, targets="|".join(BOX_TARGETS[k]), n_target=len(rt),
                            mean_r_target=rt.mean(), median_r_target=rt.median(),
                            cnr_gain_pct=100 * (np.exp(rt.mean()) - 1), frac_boxes_improved=(rt > 0).mean(),
                            mean_r_P=pt.mean(), mean_r_nontarget=rn.mean(),
                            p_A1=wilcoxon(rt).pvalue, p_A2=wilcoxon(rt - pt).pvalue,
                            p_A3=mannwhitneyu(rt, rn).pvalue))
    t = pd.DataFrame(out)
    q = bh(np.r_[t.p_A1, t.p_A2, t.p_A3]); n = len(t)
    t["q_A1"], t["q_A2"], t["q_A3"] = q[:n], q[n:2 * n], q[2 * n:]
    t["pass"] = (t.mean_r_target > 0) & (t.q_A1 < 0.05) & (t.q_A2 < 0.05) & (t.mean_r_target > t.mean_r_P)
    t.to_csv(os.path.join(OUT, "A_summary.csv"), index=False)
    # per-label table: mean r of every pipeline on every box label (targeting matrix)
    m = {}
    for ver, conds, raw in (("v1", V1, "RAW1"), ("v3", ["P"] + V3, "RAW3")):
        for c in conds:
            m[c] = np.log(df[c] / df[raw]).groupby(df.label).mean()
    pd.DataFrame(m).to_csv(os.path.join(OUT, "A_matrix.csv"))
    pd.set_option("display.width", 250)
    print(t.round(4).to_string()); print(pd.DataFrame(m).round(3).to_string())


# ------------------------------------------------------------------ B
def ssim(a, b):
    from skimage.metrics import structural_similarity
    return structural_similarity(a, b, data_range=1.0)


def run_b():
    idx = pd.read_csv(os.path.join(C.CACHE_DIR, "subset_index.csv"))
    te = np.where(idx.split == "test")[0]
    sel = np.sort(np.random.default_rng(0).choice(te, 300, replace=False))
    N = len(idx)
    def mm(c):
        return np.memmap(os.path.join(C.CACHE_DIR, f"subset_{c}_256.u8"), np.uint8, "r", shape=(N, 256, 256))
    raw = mm("RAW")
    rows = []
    for c in ["RAW", "P"] + V1 + V3:
        X = mm(c)
        for i in sel:
            x = X[i].astype(np.float32) / 255; r = raw[i].astype(np.float32) / 255
            h = np.bincount(X[i].ravel(), minlength=256) / X[i].size; h = h[h > 0]
            lx, _ = pyramid(x); lr, _ = pyramid(r)
            rows.append(dict(cond=c, img=i, entropy=float(-(h * np.log2(h)).sum()), ssim=ssim(x, r), mean=x.mean(),
                             std=x.std(), **{f"L{L}": float(lx[L].std() / (lr[L].std() + 1e-6)) for L in range(6)}))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, "B_info_per_image.csv"), index=False)
    t = df.drop(columns="img").groupby("cond").mean().loc[["RAW", "P"] + V1 + V3]
    t.to_csv(os.path.join(OUT, "B_info_summary.csv"))
    print(t.round(3).to_string())


# ------------------------------------------------------------------ C and D
def run_cd():
    idx = pd.read_csv(os.path.join(C.CACHE_DIR, "subset_index.csv"))
    Y = np.load(os.path.join(C.CACHE_DIR, "subset_labels.npy")).astype(int)
    te = np.where(idx.split == "test")[0]; Yt = Y[te]
    raw = np.memmap(os.path.join(C.CACHE_DIR, "subset_RAW_256.u8"), np.uint8, "r", shape=(len(idx), 256, 256))
    a, b = int(0.1 * 256), int(0.9 * 256)
    score = np.array([raw[i, a:b, a:b].astype(np.float32).std() / 255 for i in te])
    t1, t2 = np.quantile(score, [1 / 3, 2 / 3])
    low, high = score <= t1, score > t2
    np.save(os.path.join(OUT, "C_contrast_score.npy"), score)
    L = {l: i for i, l in enumerate(C.LABELS)}

    def P(m, c, s):
        return np.load(os.path.join(C.RESULTS_DIR, "finetune", m, f"{c}_s{s}_test_prob.npy"))

    def auc(p, labs, mask=None):
        mask = np.ones(len(p), bool) if mask is None else mask
        v = [roc_auc_score(Yt[mask, L[l]], p[mask, L[l]]) for l in labs if Yt[mask, L[l]].min() < Yt[mask, L[l]].max()]
        return float(np.mean(v))

    models = sorted(os.listdir(os.path.join(C.RESULTS_DIR, "finetune")))
    rc, rd = [], []
    for m in models:
        for s in range(3):
            r0, r1 = P(m, "RAW", s), P(m, "RAW", (s + 1) % 3)
            for k in V1:
                e = P(m, k, s); tg = NIH_TARGETS[k]; nt = [l for l in C.LABELS if l not in tg]
                dl = auc(e, tg, low) - auc(r0, tg, low); dh = auc(e, tg, high) - auc(r0, tg, high)
                rc.append(dict(model=m, seed=s, pipeline=k, delta_low=dl, delta_high=dh, d=dl - dh))
                eE, eR = (r0 + e) / 2, (r0 + r1) / 2
                rd.append(dict(model=m, seed=s, pipeline=k, delta_target=auc(eE, tg) - auc(eR, tg),
                               delta_nontarget=auc(eE, nt) - auc(eR, nt),
                               single_E_minus_RAW=auc(e, tg) - auc(r0, tg)))
    pd.set_option("display.width", 250)
    for name, rows, col in (("C", rc, "d"), ("D", rd, "delta_target")):
        df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, f"{name}_runs.csv"), index=False)
        g = df.groupby("pipeline")
        t = g.mean(numeric_only=True).drop(columns="seed")
        t["p"] = g[col].apply(lambda v: wilcoxon(v).pvalue); t["q"] = bh(t.p)
        t["n_runs_pos"] = g[col].apply(lambda v: int((v > 0).sum()))
        t["n_models_pos"] = df.groupby(["pipeline", "model"])[col].mean().gt(0).groupby("pipeline").sum()
        if name == "D":
            t["pass"] = (t.delta_target > 0) & (t.q < 0.05) & (t.n_models_pos >= 4)
        t.to_csv(os.path.join(OUT, f"{name}_summary.csv"))
        print(name); print((t * [100 if c.startswith(("delta", "d", "single")) else 1 for c in t.columns]).round(3).to_string())


if __name__ == "__main__":
    cmd = sys.argv[1]
    if "A" in cmd: run_a()
    if "B" in cmd: run_b()
    if "C" in cmd or "D" in cmd: run_cd()
