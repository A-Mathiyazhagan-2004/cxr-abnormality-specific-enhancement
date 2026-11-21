"""Phase 7 (docs/phase6_plan.md, section "Phase 7"): inference-only analyses with the phase-5 base models.
python phase7.py R      # robustness to degraded acquisition (NIH test)
python phase7.py G      # Grad-CAM energy inside radiologist boxes
python phase7.py E      # raw plus enhanced ensemble (NIH test and cross-dataset)
python phase7.py smoke  # tiny CPU run of R and G on a few images, writes nothing
"""
import os, sys, json, numpy as np, pandas as pd, torch, cv2
import torch.nn.functional as F
from multiprocessing import Pool
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
import config as C, common
from common import build_model, gpu_prep
from enhancements_v3 import enhance_v3
from phase6_cross import delong_paired, bh, TASKS, index as ext_index, score as ext_score
from prepare_base_cache import index_nih_images

OUT = os.path.join(C.RESULTS_DIR, "phase7"); os.makedirs(OUT, exist_ok=True)
MODELS = ["efficientnet_b0", "densenet121"]
V3 = [f"E{i}v3" for i in range(1, 8)]
CONDS = ["RAW", "P"] + V3
STRENGTHS = json.load(open(os.path.join(C.RESULTS_DIR, "analysis", "phase5_strength.json")))
NIH_TARGETS = {r.condition + "v3": r.targets.split("|") for r in
               pd.read_csv(os.path.join(C.RESULTS_DIR, "analysis", "targeting.csv")).itertuples()}
BOX_TARGETS = {"E1v3": ["Cardiomegaly"], "E2v3": ["Infiltrate", "Pneumonia"], "E3v3": ["Pneumonia"],
               "E4v3": ["Effusion"], "E5v3": ["Nodule", "Mass"], "E7v3": ["Atelectasis", "Pneumothorax"]}
DEGS = ["D1_low_contrast", "D2_under", "D3_over", "D4_noise", "D5_blur"]
SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
DEV = "cpu" if SMOKE else "cuda"
OFF = (C.CACHE_SIZE - C.INPUT_SIZE) // 2


def degrade(u8, d, row):
    x = u8.astype(np.float32) / 255
    if d == "D1_low_contrast":
        m = x.mean(); x = m + 0.5 * (x - m)
    elif d == "D2_under":
        x = x ** 1.8
    elif d == "D3_over":
        x = x ** 0.55
    elif d == "D4_noise":
        x = x + np.random.default_rng(row).normal(0, 0.04, x.shape)
    elif d == "D5_blur":
        x = cv2.GaussianBlur(x, (0, 0), 1.5)
    return np.clip(np.round(x * 255), 0, 255).astype(np.uint8)


def load_net(m, c):
    net = build_model(m, pretrained=False)
    net.load_state_dict(torch.load(os.path.join(C.CKPT_DIR, "base", f"{m}__{c}.pt"), map_location="cpu"))
    return net.to(DEV).eval()


def to_input(batch_u8, c):
    """uint8 (B,256,256) -> normalised (B,3,224,224) exactly as at test time (centre crop, own normalisation)."""
    common.load_norm(c)
    x = torch.from_numpy(np.ascontiguousarray(batch_u8[:, OFF:OFF + C.INPUT_SIZE, OFF:OFF + C.INPUT_SIZE]))[:, None]
    return gpu_prep(x.to(DEV), False)


@torch.no_grad()
def predict_arr(net, arr, c, bs=64):
    ps = []
    for i in range(0, len(arr), bs):
        x = to_input(arr[i:i + bs], c)
        if DEV == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                ps.append(torch.sigmoid(net(x).float()).cpu())
        else:
            ps.append(torch.sigmoid(net(x)).cpu())
    return torch.cat(ps).numpy()


def _proc(args):
    u8, d, row, c = args
    x = degrade(u8, d, row) if d != "clean" else u8
    return x if c == "RAW" else enhance_v3(x, c, STRENGTHS)


def make_images(raw, rows, d, c, pool):
    return np.stack(pool.map(_proc, [(raw[i], d, int(i), c) for i in rows], chunksize=16))


# ------------------------------------------------------------------ R
def run_r():
    idx = pd.read_csv(os.path.join(C.CACHE_DIR, "subset_index.csv"))
    Y = np.load(os.path.join(C.CACHE_DIR, "subset_labels.npy")).astype(int)
    te = np.where(idx.split == "test")[0]
    raw = np.memmap(os.path.join(C.CACHE_DIR, "subset_RAW_256.u8"), np.uint8, "r", shape=(len(idx), 256, 256))
    if SMOKE:
        te = te[:24]
    Yt = Y[te]
    pdir = os.path.join(OUT, "R_prob"); os.makedirs(pdir, exist_ok=True)
    with Pool(4) as pool:
        for d in ["clean"] + DEGS:
            for c in CONDS if not SMOKE else ["RAW", "E5v3"]:
                todo = [m for m in MODELS if not os.path.exists(os.path.join(pdir, f"{d}__{m}__{c}.npy"))]
                if not todo:
                    continue
                imgs = make_images(raw, te, d, c, pool)
                for m in todo if not SMOKE else MODELS[:1]:
                    p = predict_arr(load_net(m, c), imgs, c)
                    if SMOKE:
                        print("smoke R", d, c, m, p.shape, float(p.mean())); continue
                    np.save(os.path.join(pdir, f"{d}__{m}__{c}.npy"), p.astype(np.float32))
                    torch.cuda.empty_cache()
                print("R done", d, c, flush=True)
    if SMOKE:
        return
    P = lambda d, m, c: np.load(os.path.join(pdir, f"{d}__{m}__{c}.npy"))
    for m in MODELS:  # consistency: clean images processed here must reproduce the saved phase-5 test predictions
        for c in CONDS:
            ref = np.load(os.path.join(C.RESULTS_DIR, "phase5_nih", f"{m}__{c}_test_prob.npy"))
            print("check clean vs phase5", m, c, "max abs diff", round(float(np.abs(ref - P("clean", m, c)).max()), 4),
                  "corr", round(float(np.corrcoef(ref.ravel(), P("clean", m, c).ravel())[0, 1]), 5), flush=True)
    rows = []
    for m in MODELS:
        for d in DEGS:
            for k in V3:
                for lab in NIH_TARGETS[k]:
                    j = C.LABELS.index(lab); y = Yt[:, j]
                    if y.min() == y.max():
                        continue
                    a = {c: roc_auc_score(y, P(d, m, c)[:, j]) for c in ("RAW", "P", k)}
                    a0 = {c: roc_auc_score(y, P("clean", m, c)[:, j]) for c in ("RAW", k)}
                    _, _, p_raw = delong_paired(y, P(d, m, k)[:, j], P(d, m, "RAW")[:, j])
                    _, _, p_p = delong_paired(y, P(d, m, k)[:, j], P(d, m, "P")[:, j])
                    rows.append(dict(model=m, degradation=d, pipeline=k, label=lab, n_pos=int(y.sum()),
                                     auc_raw=a["RAW"], auc_P=a["P"], auc_k=a[k], delta_raw=a[k] - a["RAW"],
                                     delta_P=a[k] - a["P"], p_raw=p_raw, p_P=p_p,
                                     gap=(a[k] - a0[k]) - (a["RAW"] - a0["RAW"])))
    t = pd.DataFrame(rows); t["q_raw"] = bh(t.p_raw); t["q_P"] = bh(t.p_P)
    t.to_csv(os.path.join(OUT, "R_tests.csv"), index=False)
    v = []
    for (k, lab), g in t.groupby(["pipeline", "label"], sort=False):
        both = g.pivot(index="degradation", columns="model", values="delta_raw").gt(0).all(axis=1)
        sig = g[g.degradation.isin(both[both].index) & (g.q_raw < 0.05) & (g.delta_raw > 0)]
        n = int(both.sum())
        v.append(dict(pipeline=k, label=lab, n_deg_both_pos=n,
                      mean_delta_raw=g.delta_raw.mean(), mean_delta_P=g.delta_P.mean(), mean_gap=g.gap.mean(),
                      verdict="PASS" if n >= 4 and len(sig) else ("consistent, not significant" if n >= 4 else "fail")))
    v = pd.DataFrame(v); v.to_csv(os.path.join(OUT, "R_verdict.csv"), index=False)
    pd.set_option("display.width", 250)
    print(t.assign(**{c: t[c] * 100 for c in ("delta_raw", "delta_P", "gap")}).round(3).to_string())
    print(v.round(4).to_string())


# ------------------------------------------------------------------ G
class CAM:
    def __init__(self, net):
        self.net, self.a = net, None
        # torchvision DenseNet applies ReLU after model.features; the hook returns relu(o) so the map is taken where
        # the classifier reads it (forward output unchanged, relu is idempotent). EfficientNet features end in SiLU.
        relu = isinstance(net, __import__("torchvision").models.DenseNet)

        def hook(mod, i, o):
            o = F.relu(o) if relu else o
            self.a = o
            return o
        net.features.register_forward_hook(hook)

    def __call__(self, x, j):
        self.a = None
        out = self.net(x)
        a = self.a
        g, = torch.autograd.grad(out[:, j].sum(), a)
        cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
        return F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0].detach().cpu().numpy()


def run_g():
    bb = pd.read_csv(os.path.join(C.NIH_ROOT, "BBox_List_2017.csv")).iloc[:, :6]
    bb.columns = ["img", "label", "x", "y", "w", "h"]
    bidx = pd.read_csv(os.path.join(C.CACHE_DIR, "base_index.csv"))
    trained = set(bidx.loc[bidx.split == "train", "Image Index"])
    bb = bb[~bb.img.isin(trained)].reset_index(drop=True)
    if SMOKE:
        bb = bb.head(6)
    paths = index_nih_images()
    imgs = sorted(bb.img.unique()); pos = {f: i for i, f in enumerate(imgs)}
    raw = np.stack([cv2.resize(cv2.imread(paths[f], cv2.IMREAD_GRAYSCALE), (256, 256), interpolation=cv2.INTER_AREA)
                    for f in imgs])
    print("G boxes", len(bb), "images", len(imgs), flush=True)
    rows = []
    with Pool(4) as pool:
        for c in CONDS if not SMOKE else ["RAW", "E1v3"]:
            arr = raw if c == "RAW" else np.stack(pool.map(_proc, [(r, "clean", 0, c) for r in raw], chunksize=8))
            for m in MODELS if not SMOKE else MODELS:
                cam = CAM(load_net(m, c))
                for i, r in bb.iterrows():
                    lab = "Infiltration" if r.label == "Infiltrate" else r.label
                    x = to_input(arr[pos[r.img]][None], c).requires_grad_(False)
                    h = cam(x, C.LABELS.index(lab))[0]
                    s = 256 / 1024
                    x0, y0 = int(np.floor(r.x * s)) - OFF, int(np.floor(r.y * s)) - OFF
                    x1, y1 = int(np.ceil((r.x + r.w) * s)) - OFF, int(np.ceil((r.y + r.h) * s)) - OFF
                    x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(C.INPUT_SIZE, x1), min(C.INPUT_SIZE, y1)
                    if x1 <= x0 or y1 <= y0 or h.sum() <= 0:
                        e, hit = np.nan, np.nan
                    else:
                        e = float(h[y0:y1, x0:x1].sum() / h.sum())
                        yy, xx = np.unravel_index(h.argmax(), h.shape); hit = float(y0 <= yy < y1 and x0 <= xx < x1)
                    rows.append(dict(model=m, cond=c, box=i, img=r.img, label=r.label, energy=e, hit=hit))
                del cam; torch.cuda.empty_cache() if DEV == "cuda" else None
                print("G done", c, m, flush=True)
    df = pd.DataFrame(rows)
    if SMOKE:
        print(df.groupby(["model", "cond"])[["energy", "hit"]].mean()); return
    df.to_csv(os.path.join(OUT, "G_per_box.csv"), index=False)
    w = df.pivot_table(index=["model", "box", "label"], columns="cond", values="energy").reset_index()
    hw = df.pivot_table(index=["model", "box", "label"], columns="cond", values="hit").reset_index()
    out = []
    for m in MODELS:
        for k, labs in BOX_TARGETS.items():
            s = w[(w.model == m) & w.label.isin(labs)].dropna(subset=["RAW", "P", k])
            hs = hw[(hw.model == m) & hw.label.isin(labs)]
            for ref in ("RAW", "P"):
                dlt = s[k] - s[ref]
                out.append(dict(model=m, pipeline=k, vs=ref, n_boxes=len(s), energy_k=s[k].mean(), energy_ref=s[ref].mean(),
                                mean_diff=dlt.mean(), hit_k=hs[k].mean(), hit_ref=hs[ref].mean(),
                                p=wilcoxon(dlt).pvalue if (dlt != 0).any() else 1.0))
    t = pd.DataFrame(out); t["q"] = bh(t.p); t.to_csv(os.path.join(OUT, "G_tests.csv"), index=False)
    v = []
    for k, g in t[t.vs == "RAW"].groupby("pipeline", sort=False):
        ok = (g.mean_diff > 0).all() and len(g) == 2
        v.append(dict(pipeline=k, verdict="PASS" if ok and (g.q < 0.05).any() else
                      ("consistent, not significant" if ok else "fail")))
    pd.DataFrame(v).to_csv(os.path.join(OUT, "G_verdict.csv"), index=False)
    pd.set_option("display.width", 250); print(t.round(4).to_string()); print(pd.DataFrame(v).to_string())


# ------------------------------------------------------------------ E
def run_e():
    rows = []
    nih = os.path.join(C.RESULTS_DIR, "phase5_nih"); Y = np.load(os.path.join(nih, "labels.npy")).astype(int)
    P = lambda m, c: np.load(os.path.join(nih, f"{m}__{c}_test_prob.npy"))
    for m in MODELS:
        for k in V3:
            for lab in NIH_TARGETS[k]:
                j = C.LABELS.index(lab); y = Y[:, j]
                ek, ep, r = (P(m, "RAW")[:, j] + P(m, k)[:, j]) / 2, (P(m, "RAW")[:, j] + P(m, "P")[:, j]) / 2, P(m, "RAW")[:, j]
                rows.append(dict(set="NIH", model=m, pipeline=k, target=lab, auc_ens_k=roc_auc_score(y, ek),
                                 auc_ens_P=roc_auc_score(y, ep), auc_raw=roc_auc_score(y, r),
                                 p_vs_ensP=delong_paired(y, ek, ep)[2], p_vs_raw=delong_paired(y, ek, r)[2]))
    cdir = os.path.join(C.RESULTS_DIR, "phase6", "cross")
    for k, ds, col, labs in TASKS:
        idx, rr = ext_index(ds); y = idx[col].values[rr].astype(int)
        for m in MODELS:
            Q = lambda c: ext_score(np.load(os.path.join(cdir, f"{ds}__{m}__{c}_prob.npy")), labs)
            ek, ep, r = (Q("RAW") + Q(k)) / 2, (Q("RAW") + Q("P")) / 2, Q("RAW")
            rows.append(dict(set="cross", model=m, pipeline=k, target=f"{ds}:{col}", auc_ens_k=roc_auc_score(y, ek),
                             auc_ens_P=roc_auc_score(y, ep), auc_raw=roc_auc_score(y, r),
                             p_vs_ensP=delong_paired(y, ek, ep)[2], p_vs_raw=delong_paired(y, ek, r)[2]))
    t = pd.DataFrame(rows)
    t["d_vs_ensP"], t["d_vs_raw"] = t.auc_ens_k - t.auc_ens_P, t.auc_ens_k - t.auc_raw
    for s in ("NIH", "cross"):
        mk = t.set == s
        t.loc[mk, "q_vs_ensP"] = bh(t.loc[mk, "p_vs_ensP"]); t.loc[mk, "q_vs_raw"] = bh(t.loc[mk, "p_vs_raw"])
    t.to_csv(os.path.join(OUT, "E_tests.csv"), index=False)
    v = []
    for (s, k, tg), g in t.groupby(["set", "pipeline", "target"], sort=False):
        ok = (g.d_vs_ensP > 0).all() and len(g) == 2
        v.append(dict(set=s, pipeline=k, target=tg, mean_d_vs_ensP=g.d_vs_ensP.mean(), mean_d_vs_raw=g.d_vs_raw.mean(),
                      verdict="PASS" if ok and (g.q_vs_ensP < 0.05).any() else ("consistent, not significant" if ok else "fail")))
    v = pd.DataFrame(v); v.to_csv(os.path.join(OUT, "E_verdict.csv"), index=False)
    pd.set_option("display.width", 250)
    print(t.assign(d_vs_ensP=t.d_vs_ensP * 100, d_vs_raw=t.d_vs_raw * 100).round(4).to_string()); print(v.round(4).to_string())


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "smoke":
        torch.set_num_threads(2); run_r(); run_g()
    else:
        if "R" in a: run_r()
        if "G" in a: run_g()
        if "E" in a: run_e()
