"""Phase 6, Option 1 (docs/phase6_plan.md): cross-dataset transfer without retraining.
Each phase-5 NIH base model (own condition, own normalisation) predicts all frontal Indiana images and all JSRT
images processed with the same condition. Paired DeLong vs RAW and vs P, BH over the 16 target tests.
python phase6_cross.py            # full run
python phase6_cross.py test       # smoke test: RAW efficientnet on JSRT only
"""
import os, sys, json, numpy as np, pandas as pd, torch
from scipy import stats
from sklearn.metrics import roc_auc_score
import config as C, common
from common import MemmapDS, loader, build_model, predict

OUT = os.path.join(C.RESULTS_DIR, "phase6", "cross"); os.makedirs(OUT, exist_ok=True)
MODELS = ["efficientnet_b0", "densenet121"]
CONDS = ["RAW", "P", "E1v3", "E2v3", "E3v3", "E4v3", "E5v3", "E6v3", "E7v3"]
TASKS = [  # pipeline, dataset, task column, NIH outputs (max)
    ("E1v3", "indiana", "task_cardiomegaly", ["Cardiomegaly"]),
    ("E2v3", "indiana", "task_airspace_opacity", ["Consolidation", "Pneumonia"]),
    ("E3v3", "indiana", "task_airspace_opacity", ["Consolidation", "Pneumonia"]),
    ("E4v3", "indiana", "task_effusion", ["Effusion"]),
    ("E5v3", "indiana", "task_nodule_mass", ["Nodule", "Mass"]),
    ("E5v3", "jsrt", "nodule", ["Nodule", "Mass"]),
    ("E6v3", "indiana", "task_emphysema", ["Emphysema"]),
    ("E7v3", "indiana", "task_atelectasis", ["Atelectasis"]),
]


def _midrank(x):
    j = np.argsort(x); z = x[j]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1; i = k
    out = np.empty(n); out[j] = t
    return out


def delong_paired(y, p1, p2):
    pos, neg = y == 1, y == 0; m, n = pos.sum(), neg.sum()
    preds = np.vstack([p1, p2]); v01 = np.zeros((2, m)); v10 = np.zeros((2, n)); aucs = np.zeros(2)
    for r in range(2):
        x, yy = preds[r, pos], preds[r, neg]
        tx, ty, tz = _midrank(x), _midrank(yy), _midrank(np.concatenate([x, yy]))
        aucs[r] = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
        v01[r] = (tz[:m] - tx) / n; v10[r] = 1 - (tz[m:] - ty) / m
    s = np.cov(v01) / m + np.cov(v10) / n
    z = (aucs[0] - aucs[1]) / np.sqrt(s[0, 0] + s[1, 1] - 2 * s[0, 1] + 1e-12)
    return aucs[0], aucs[1], 2 * stats.norm.sf(abs(z))


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p)
    q = np.empty(n); q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def index(ds):
    idx = pd.read_csv(os.path.join(C.CACHE_DIR, f"ext_{ds}_index.csv"))
    rows = np.where(idx.projection == "Frontal")[0] if ds == "indiana" else np.arange(len(idx))
    return idx, rows


def probs(m, c, ds):
    f = os.path.join(OUT, f"{ds}__{m}__{c}_prob.npy")
    if os.path.exists(f):
        return np.load(f)
    idx, rows = index(ds)
    common.load_norm(c)
    net = build_model(m, pretrained=False)
    net.load_state_dict(torch.load(os.path.join(C.CKPT_DIR, "base", f"{m}__{c}.pt"), map_location="cpu"))
    net = net.cuda().to(memory_format=torch.channels_last).eval()
    mm = os.path.join(C.CACHE_DIR, f"ext_{ds}_{c}_{C.CACHE_SIZE}.u8")
    dummy = np.zeros((len(idx), len(C.LABELS)), np.float32)
    p, _ = predict(net, loader(MemmapDS(mm, len(idx), rows, dummy, False), 64, False), "cuda")
    np.save(f, p.astype(np.float32)); del net; torch.cuda.empty_cache()
    print("predicted", ds, m, c, p.shape, flush=True)
    return p


def score(p, labs):
    return p[:, [C.LABELS.index(l) for l in labs]].max(1)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        p = probs("efficientnet_b0", "RAW", "jsrt"); idx, rows = index("jsrt")
        print("JSRT RAW nodule AUROC", roc_auc_score(idx.nodule.values[rows], score(p, ["Nodule", "Mass"])))
        os.remove(os.path.join(OUT, "jsrt__efficientnet_b0__RAW_prob.npy")); return
    out = []
    for m in MODELS:
        for pipe, ds, col, labs in TASKS:
            idx, rows = index(ds)
            if ds == "indiana":
                pos, neg = idx[col].values[rows] == 1, idx.normal.values[rows] == 1
                keep = pos | neg; y = pos[keep].astype(int)
            else:
                keep = np.ones(len(rows), bool); y = idx[col].values[rows]
            s = {c: score(probs(m, c, ds), labs)[keep] for c in ("RAW", "P", pipe)}
            aE, aR, pR = delong_paired(y, s[pipe], s["RAW"]); _, aP, pP = delong_paired(y, s[pipe], s["P"])
            out.append(dict(pipeline=pipe, dataset=ds, task=col, model=m, n_pos=int(y.sum()), n_neg=int((1 - y).sum()),
                            auc_raw=aR, auc_p=aP, auc_e=aE, delta_raw=100 * (aE - aR), delta_p=100 * (aE - aP),
                            p_raw=pR, p_p=pP))
    t = pd.DataFrame(out); t["q_raw"] = bh(t.p_raw); t["q_p"] = bh(t.p_p)
    t.to_csv(os.path.join(OUT, "cross_targets.csv"), index=False)
    g = t.groupby("pipeline")
    v = pd.DataFrame({"all_pos_raw": g.delta_raw.apply(lambda d: bool((d > 0).all())),
                      "all_pos_p": g.delta_p.apply(lambda d: bool((d > 0).all())),
                      "any_sig": g.q_raw.apply(lambda q: bool((q < 0.05).any()))})
    v["verdict"] = np.where(v.all_pos_raw & v.all_pos_p & v.any_sig, "PASS",
                            np.where(v.all_pos_raw & v.all_pos_p, "consistent, not significant", "fail"))
    v.to_csv(os.path.join(OUT, "cross_verdict.csv"))
    # targeting check: every NIH label vs the matching Indiana label column, all conditions
    idx, rows = index("indiana"); tc = []
    for m in MODELS:
        for c in CONDS:
            p = probs(m, c, "indiana")
            for j, l in enumerate(C.LABELS):
                y = idx[l].values[rows]
                if 20 <= y.sum() < len(y):
                    tc.append(dict(model=m, cond=c, label=l, n_pos=int(y.sum()), auc=roc_auc_score(y, p[:, j])))
    tc = pd.DataFrame(tc); tc.to_csv(os.path.join(OUT, "cross_all_labels.csv"), index=False)
    pd.set_option("display.width", 250)
    print(t.round(4).to_string()); print(v.to_string())


if __name__ == "__main__":
    main()
