"""Phase 8 tests (docs/phase8_plan.md). python phase8_analyze.py <round1|final>"""
import os, sys, json, numpy as np, pandas as pd
from scipy import stats
import config as C
from phase6_cross import _midrank, bh, TASKS, index as xindex, OUT as XD

MODE = sys.argv[1]; R = os.path.join(C.RESULTS_DIR, "phase8"); PD = os.path.join(R, "prob"); A = os.path.join(R, MODE); os.makedirs(A, exist_ok=True)
MODELS = ["efficientnet_b0", "densenet121"] + (["resnet50", "convnext_tiny"] if MODE == "final" else []); TWO = MODELS[:2]
V3 = [f"E{i}v3" for i in range(1, 8)]; TGT = {k: C.TARGET_LABELS[k[:2]] for k in V3}; PAIRS = [(k, l) for k in V3 for l in TGT[k]]
CTRL = dict(E1v3="P", E2v3="B", E3v3="B", E4v3="P", E5v3="N", E6v3="P", E7v3="N")
NOISE = {k: [f"{k}_{i}" for i in range(1, 6)] for k in ("quantum", "gauss")}
idx = pd.read_csv(os.path.join(C.CACHE_DIR, "subset_index.csv")); te = np.where(idx.split == "test")[0]
Y = np.load(os.path.join(C.CACHE_DIR, "subset_labels.npy"))[te].astype(int); J = {l: i for i, l in enumerate(C.LABELS)}
_c = {}


def P(d, m, c):
    if (d, m, c) not in _c:
        _c[d, m, c] = np.load(os.path.join(PD, f"{d}__{m}__{c}.npy"))
    return _c[d, m, c]


def comp(y, s):
    """AUROC and its DeLong structural components."""
    x, z = s[y == 1], s[y == 0]; m, n = len(x), len(z); t = _midrank(np.concatenate([x, z]))
    return (t[:m].sum() - m * (m + 1) / 2) / (m * n), (t[:m] - _midrank(x)) / n, 1 - (t[m:] - _midrank(z)) / m


_m = {}


def mean_comp(ds, m, c, l):
    """Components of the AUROC averaged over the degradations ds (exact for a mean of correlated AUROCs)."""
    k = (tuple(ds), m, c, l)
    if k not in _m:
        q = [comp(Y[:, J[l]], P(d, m, c)[:, J[l]]) for d in ds]; _m[k] = tuple(np.mean([x[i] for x in q], 0) for i in range(3))
    return _m[k]


def test(a, b):
    u, v = a[1] - b[1], a[2] - b[2]; se = np.sqrt(u.var(ddof=1) / len(u) + v.var(ddof=1) / len(v)); d = a[0] - b[0]
    return d, 2 * stats.norm.sf(abs(d) / max(se, 1e-12))


def avg(cs):
    return tuple(np.mean([c[i] for c in cs], 0) for i in range(3))


def row(a, b, **k):
    d, p = test(a, b); return dict(k, auc=a[0], ref=b[0], delta=100 * d, p=p)


def save(t, n):
    t.to_csv(os.path.join(A, n + ".csv"), index=False); return t


def verdict(t, by, models, per=None):
    o = []
    for k, g in t.groupby(by, sort=False):
        allpos = bool((g.delta > 0).all()); s = (g.q < .05) & (g.delta > 0)
        sig = bool(s.groupby(g[per]).any().all()) if per else bool(s.any())
        o.append(dict(zip(by, k if isinstance(k, tuple) else (k,)), positive=f"{int((g.delta > 0).sum())}/{len(g)}", significant=int(s.sum()),
                      sig_losses=int(((g.q < .05) & (g.delta < 0)).sum()), mean_delta=g.delta.mean(), verdict="PASS" if allpos and sig else "fail"))
    return pd.DataFrame(o)


# 8A
o = []
for n, ds in NOISE.items():
    for k, l in PAIRS:
        for m in MODELS:
            for nm, c in [("RAW", "RAW"), ("RAW+BM3D", "RAW+BM3D"), ("RAW+NLM", "RAW+NLM"), ("RAW+DnCNN", "RAW+DnCNN"), ("control", CTRL[k])]:
                o.append(row(mean_comp(ds, m, k, l), mean_comp(ds, m, c, l), noise=n, pipeline=k, label=l, model=m, comparator=nm, comparator_cond=c))
t = pd.DataFrame(o); t["q"] = t.groupby("noise").p.transform(bh); save(t, "A_tests"); va = save(verdict(t, ["noise", "pipeline", "label"], MODELS, "comparator"), "A_verdict")
print("8A: mean change against each comparator\n", t.pivot_table(index=["noise", "pipeline", "label"], columns=["comparator", "model"], values="delta", sort=False).round(1).to_string()); print(va.round(2).to_string())
# 8B
o = []
for n, ds in NOISE.items():
    for k, l in PAIRS:
        for m in MODELS:
            o.append(row(mean_comp(ds, m, k, l), avg([mean_comp(ds, m, c, l) for c in V3 if l not in TGT[c]]), noise=n, pipeline=k, label=l, model=m))
t = pd.DataFrame(o); t["q"] = t.groupby("noise").p.transform(bh); save(t, "B_tests"); print("8B\n", save(verdict(t, ["noise", "pipeline", "label"], MODELS), "B_verdict").round(2).to_string())
# 8D and overall table, all 14 labels
D = {"clean": ["clean"], **NOISE, "low contrast": ["D1_low_contrast"], "under": ["D2_under"], "over": ["D3_over"], "blur": ["D5_blur"]}
o = []
for dn, ds in D.items():
    for m in MODELS:
        for c in ["RAW", "P", "N", "B"] + (["CLAHE"] if m in TWO else []) + V3 + ["RAW+BM3D", "RAW+NLM", "RAW+DnCNN"] + (["RAW__aug", "P__aug", "N__aug"] + [k + "__aug" for k in V3] if m in TWO and os.path.exists(os.path.join(PD, f"clean__{m}__E7v3__aug.npy")) else []):
            for l in C.LABELS:
                o.append(row(mean_comp(ds, m, c, l), mean_comp(ds, m, "RAW", l), degradation=dn, model=m, cond=c, label=l))
t = pd.DataFrame(o); save(t, "all_labels"); print("macro AUROC\n", t.pivot_table(index="cond", columns=["degradation", "model"], values="auc", sort=False).round(3).to_string())
c = t[t.cond == "CLAHE"].copy(); c["q"] = c.groupby("degradation").p.transform(bh); save(c, "D_clahe")
print("8D CLAHE vs RAW: significant up / down\n", c.groupby("degradation", sort=False).apply(lambda g: pd.Series(dict(mean=g.delta.mean(), up=((g.q < .05) & (g.delta > 0)).sum(), down=((g.q < .05) & (g.delta < 0)).sum())), include_groups=False).round(2).to_string())
# 8C
if os.path.exists(os.path.join(PD, "clean__densenet121__E7v3__aug.npy")):
    o = []
    for n, ds in {**NOISE, "clean": ["clean"]}.items():
        for m in TWO:
            for l in C.LABELS:
                o.append(row(mean_comp(ds, m, "RAW__aug", l), mean_comp(ds, m, "RAW", l), noise=n, model=m, label=l))
    t = pd.DataFrame(o); t["q"] = t.groupby("noise").p.transform(bh); save(t, "C1_raw_aug")
    print("8C1\n", t.groupby(["noise", "model"], sort=False).apply(lambda g: pd.Series(dict(auc=g.auc.mean(), ref=g.ref.mean(), up=((g.q < .05) & (g.delta > 0)).sum(), down=((g.q < .05) & (g.delta < 0)).sum())), include_groups=False).round(3).to_string())
    o = []
    for n, ds in {**NOISE, "clean": ["clean"]}.items():
        for k, l in PAIRS:
            for m in TWO:
                for nm, c in (("RAW__aug", "RAW__aug"), ("N__aug", "N__aug")):
                    o.append(row(mean_comp(ds, m, k + "__aug", l), mean_comp(ds, m, c, l), noise=n, pipeline=k, label=l, model=m, comparator=nm))
    t = pd.DataFrame(o); t["q"] = t.groupby(["noise", "comparator"]).p.transform(bh); save(t, "C2_tests"); print("8C2\n", save(verdict(t, ["noise", "comparator", "pipeline", "label"], TWO), "C2_verdict").round(2).to_string())
if MODE == "final":  # 8E
    o = [row(mean_comp(["clean"], m, k, l), mean_comp(["clean"], m, "RAW", l), pipeline=k, label=l, model=m) for k, l in PAIRS for m in MODELS]
    t = pd.DataFrame(o); t["vs_P"] = [100 * (r.auc - mean_comp(["clean"], r.model, "P", r.label)[0]) for r in t.itertuples()]; t["q"] = bh(t.p); save(t, "E_clean"); print("8E clean\n", save(verdict(t, ["pipeline", "label"], MODELS), "E_clean_verdict").round(2).to_string())
    R5 = ["D1_low_contrast", "D2_under", "D3_over", "gauss_3", "D5_blur"]
    o = [row(mean_comp([d], m, k, l), mean_comp([d], m, "RAW", l), pipeline=k, label=l, model=m, degradation=d) for k, l in PAIRS for m in MODELS for d in R5]
    t = pd.DataFrame(o); t["q"] = bh(t.p); save(t, "E_robust"); v = []
    for (k, l), g in t.groupby(["pipeline", "label"], sort=False):
        b = g.groupby("degradation").delta.min() > 0; s = ((g.q < .05) & (g.delta > 0) & g.degradation.isin(b[b].index)).any()
        v.append(dict(pipeline=k, label=l, n_all=int(b.sum()), mean=g.delta.mean(), verdict="PASS" if b.sum() >= 4 and s else "fail"))
    print("8E robustness\n", save(pd.DataFrame(v), "E_robust_verdict").round(2).to_string())
    o = []
    for k, ds, task, outs in TASKS:
        ix, rows = xindex(ds); y = ix[task].values[rows].astype(int)
        keep = (y == 1) | (ix.normal.values[rows] == 1) if ds == "indiana" else np.ones(len(y), bool); y = y[keep]  # as in phase6_cross.py
        s = lambda m, c: comp(y, np.load(os.path.join(XD, f"{ds}__{m}__{c}_prob.npy"))[keep][:, [J[q] for q in outs]].max(1))
        for m in MODELS:
            for c in ("RAW", "P"):
                o.append(row(s(m, k), s(m, c), pipeline=k, dataset=ds, task=task, model=m, comparator=c))
    t = pd.DataFrame(o); t["q"] = t.groupby("comparator").p.transform(bh); save(t, "E_transfer"); print("8E transfer\n", t.round(3).to_string())
    # 8F
    meta = pd.read_csv(C.NIH_META).set_index("Image Index").loc[idx["Image Index"].values[te]]; age = meta["Patient Age"].values
    G = {"all": np.ones(len(te), bool), "female": (meta["Patient Gender"] == "F").values, "male": (meta["Patient Gender"] == "M").values, "age under 45": age < 45, "age 45 to 59": (age >= 45) & (age < 60),
         "age 60 and over": age >= 60, "PA": (meta["View Position"] == "PA").values, "AP": (meta["View Position"] == "AP").values}
    pid = idx["Patient ID"].values[te]; up, inv = np.unique(pid, return_inverse=True); rng = np.random.default_rng(0); W = [np.ones(len(te))] + [np.bincount(rng.integers(0, len(up), len(up)), minlength=len(up))[inv].astype(float) for _ in range(1000)]

    def wauc(y, s, w):
        od = np.argsort(s, kind="stable"); s, y, w = s[od], y[od], w[od]; wn = w * (1 - y); cn = np.cumsum(wn); first = np.r_[True, s[1:] != s[:-1]]; g = np.cumsum(first) - 1
        tot = np.bincount(g, wn); before = np.r_[0, np.cumsum(tot)[:-1]]; wp = w * y; return (wp * (before[g] + tot[g] / 2)).sum() / (wp.sum() * wn.sum())
    o = []
    for dn, ds in (("clean", ["clean"]), ("quantum", ["quantum_3"])):
        for k, l in PAIRS:
            for gn, g in G.items():
                y = Y[g, J[l]]; B = [100 * np.mean([wauc(y, P(d, m, k)[g, J[l]], w[g]) - wauc(y, P(d, m, "RAW")[g, J[l]], w[g]) for m in MODELS for d in ds]) for w in W]
                o.append(dict(degradation=dn, pipeline=k, label=l, group=gn, positives=int(y.sum()), n=int(g.sum()), delta=B[0], lo=np.nanpercentile(B[1:], 2.5), hi=np.nanpercentile(B[1:], 97.5)))
    print("8F\n", save(pd.DataFrame(o), "F_subgroups").round(1).to_string())
print("ANALYSIS_DONE")
