"""Phase 8G (docs/phase8_plan.md): one test on CRADI, a data set not used before.
python phase8_external.py index|cache|bm3d|predict|analyze|combo_predict|combo_analyze
"""
import os, sys, re, numpy as np, pandas as pd, cv2, torch
from multiprocessing import Pool
import config as C
import phase8 as H
from noise import TYPES, LEVELS, add_noise
from phase6_cross import bh

D = "/mnt/f/CRADI"; S = C.CACHE_SIZE; OUT = os.path.join(H.OUT, "cradi"); os.makedirs(OUT, exist_ok=True)
IX = os.path.join(C.CACHE_DIR, "ext_cradi_index.csv"); RAW = os.path.join(C.CACHE_DIR, f"ext_cradi_RAW_{S}.u8")
CONDS = ["RAW", "P", "N", "B"] + H.V3; DEG = ["clean", "quantum_3"]
CTRL = dict(E1v3="P", E2v3="B", E3v3="B", E4v3="P", E5v3="N", E6v3="P", E7v3="N")
TASKS = [("E1v3", "cardiomegaly", ["Cardiomegaly"]), ("E2v3", "any_consolidation", ["Consolidation", "Pneumonia"]), ("E2v3", "edema", ["Edema"]),
         ("E3v3", "any_consolidation", ["Consolidation", "Pneumonia"]), ("E4v3", "effusion", ["Effusion"]), ("E4v3", "pleural_thickening", ["Pleural_Thickening"]),
         ("E5v3", "nodule_or_mass", ["Nodule", "Mass"]), ("E6v3", "emphysema", ["Emphysema"]), ("E7v3", "pneumothorax", ["Pneumothorax"])]
COLS = {"cardiomegaly": ["cardiomegaly"], "any_consolidation": ["small consolidation", "patchy consolidation", "consolidation"], "edema": ["pulmonary edema"],
        "effusion": ["pleural effusion"], "pleural_thickening": ["pleural thickening"], "nodule_or_mass": ["pulmonary nodule", "mass"],
        "emphysema": ["emphysema"], "pneumothorax": ["pneumothorax"]}


def index():
    t = pd.read_excel(os.path.join(D, "CHARDI_label.xlsx")); t.columns = [re.sub(r"[\s_]+", " ", str(c)).strip().lower() for c in t.columns]
    print(t.shape, list(t.columns)); print(t.head(3).to_string())
    idc = [c for c in t.columns if "id" in c.split() or c.endswith("id")][0]; stem = t[idc].astype(str).str.replace(r"\.png$", "", regex=True).str.strip()
    t = t[~stem.duplicated()].assign(stem=stem); files = {os.path.splitext(f)[0]: f for f in os.listdir(os.path.join(D, "CHARDI_test")) if f.endswith(".png")}
    print("label rows", len(stem), "unique", len(t), "files", len(files), "matched", t.stem.isin(list(files)).sum())
    t = t[t.stem.isin(list(files))].reset_index(drop=True); o = pd.DataFrame({"filename": t.stem.map(files), "source": t["folder"]})
    for k, cs in COLS.items():
        assert all(c in t.columns for c in cs), (k, cs); o[k] = (t[cs].fillna(0).astype(float) > 0).any(axis=1).astype(int)
    o.to_csv(IX, index=False); print(o.groupby("source").sum(numeric_only=True).to_string()); print(len(o), o.sum(numeric_only=True).to_dict())


def _read(f):
    cv2.setNumThreads(1); im = cv2.imread(os.path.join(D, "CHARDI_test", f), cv2.IMREAD_GRAYSCALE)
    return cv2.resize(cv2.resize(im, (C.ENHANCE_SIZE,) * 2, interpolation=cv2.INTER_AREA), (S, S), interpolation=cv2.INTER_AREA)


def cache():
    if os.path.exists(RAW):
        return
    f = pd.read_csv(IX).filename.values; mm = np.memmap(RAW + ".part", np.uint8, "w+", shape=(len(f), S, S))
    with Pool(8) as p:
        for i, a in enumerate(p.imap(_read, f, chunksize=8)):
            mm[i] = a
    mm.flush(); os.replace(RAW + ".part", RAW); print("built", RAW, len(f), flush=True)


def _deg(a):
    u, i, d = a
    return u if d == "clean" else add_noise(u, "quantum", LEVELS[2], np.random.default_rng([89, TYPES.index("quantum"), 3, i]))


def images(d, pool):
    n = len(pd.read_csv(IX)); mm = np.memmap(RAW, np.uint8, "r", shape=(n, S, S)); return np.stack(pool.map(_deg, [(np.asarray(mm[i]), i, d) for i in range(n)], chunksize=32))


BM = os.path.join(C.CACHE_DIR, "p8_cradi_bm3d_quantum_3.npy")


def bm3d():
    if not os.path.exists(BM):
        with Pool(10) as pool:
            np.save(BM + ".tmp.npy", np.stack(pool.map(H._bm3d, list(images("quantum_3", pool)), chunksize=8)))
        os.replace(BM + ".tmp.npy", BM); print("built", BM, flush=True)


def predict():
    from phase7 import predict_arr
    with Pool(12) as pool:
        for d in DEG:
            base = images(d, pool)
            for c in CONDS + (H.DEN if d != "clean" else []):
                tag = "RAW+" + c if c in H.DEN else c; todo = [m for m in H.MODELS if not os.path.exists(os.path.join(OUT, f"{d}__{m}__{tag}.npy"))]
                if not todo:
                    continue
                im = np.load(BM) if c == "BM3D" else H.run_dncnn(base) if c == "DnCNN" else np.stack(pool.map(H._nlm, list(base), chunksize=16)) if c == "NLM" else np.stack(pool.map(H._enh, [(u, c) for u in base], chunksize=32))
                cn = "RAW" if c in H.DEN else c
                for m in todo:
                    n = H.build_model(m, pretrained=False); n.load_state_dict(torch.load(H.ck(m, cn), map_location="cpu")); n = n.eval().cuda()
                    np.save(os.path.join(OUT, f"{d}__{m}__{tag}.npy"), predict_arr(n, im, cn).astype(np.float32)); del n; torch.cuda.empty_cache()
                print("predicted", d, tag, flush=True)


def analyze():
    from phase6_cross import delong_paired
    ix = pd.read_csv(IX); s = lambda d, m, c, o: np.load(os.path.join(OUT, f"{d}__{m}__{c}.npy"))[:, [C.LABELS.index(l) for l in o]].max(1); o = []
    for d in DEG:
        for k, f, outs in TASKS:
            y = ix[f].values
            if y.sum() < 2:
                print("no positives:", k, f); continue
            for m in H.MODELS:
                for nm, c in ([("RAW", "RAW"), ("P", "P")] if d == "clean" else [("RAW", "RAW"), ("RAW+BM3D",) * 2, ("RAW+NLM",) * 2, ("RAW+DnCNN",) * 2, ("control", CTRL[k])]):
                    a, b, p = delong_paired(y, s(d, m, k, outs), s(d, m, c, outs))
                    o.append(dict(degradation=d, pipeline=k, finding=f, positives=int(y.sum()), n=len(y), model=m, comparator=nm, auc=a, ref=b, delta=100 * (a - b), p=p))
    t = pd.DataFrame(o); t["q"] = np.nan; e = t.positives >= 20
    for g in (e & (t.degradation == "clean") & (t.comparator == "RAW"), e & (t.degradation == "clean") & (t.comparator == "P"), e & (t.degradation != "clean")):
        t.loc[g, "q"] = bh(t.p[g])
    t.to_csv(os.path.join(OUT, "G_tests.csv"), index=False); v = []
    for k, g in t[e & (t.degradation == "clean")].groupby("pipeline", sort=False):
        ok = (g.delta > 0).all() and (g.q[g.comparator == "RAW"] < .05).any(); v.append(dict(test="G1", pipeline=k, finding="all", positive=f"{(g.delta > 0).sum()}/{len(g)}", verdict="PASS" if ok else "fail"))
    for (k, f), g in t[e & (t.degradation != "clean")].groupby(["pipeline", "finding"], sort=False):
        ok = (g.delta > 0).all() and ((g.q < .05) & (g.delta > 0)).groupby(g.comparator).any().all(); v.append(dict(test="G2", pipeline=k, finding=f, positive=f"{(g.delta > 0).sum()}/{len(g)}", verdict="PASS" if ok else "fail"))
    v = pd.DataFrame(v); v.to_csv(os.path.join(OUT, "G_verdict.csv"), index=False); pd.set_option("display.width", 250)
    print(t.pivot_table(index=["degradation", "pipeline", "finding", "positives"], columns=["comparator", "model"], values="delta", sort=False).round(1).to_string()); print(t.round(4).to_string()); print(v.to_string()); print("CRADI_DONE")



def combo_predict():
    """8H: DnCNN, then the pipeline, then the model of that pipeline (D+RAW is the file RAW+DnCNN)."""
    from phase7 import predict_arr
    with Pool(12) as pool:
        f = lambda m, c: os.path.join(OUT, f"quantum_3__{m}__D+{c}.npy"); cs = [c for c in CONDS if c != "RAW" and not all(os.path.exists(f(m, c)) for m in H.MODELS)]
        if not cs:
            return
        d = H.run_dncnn(images("quantum_3", pool)); torch.cuda.empty_cache()
        for c in cs:
            im = np.stack(pool.map(H._enh, [(u, c) for u in d], chunksize=32))
            for m in H.MODELS:
                n = H.build_model(m, pretrained=False); n.load_state_dict(torch.load(H.ck(m, c), map_location="cpu")); n = n.eval().cuda()
                np.save(f(m, c), predict_arr(n, im, c).astype(np.float32)); del n; torch.cuda.empty_cache()
            print("predicted D+" + c, flush=True)


def combo_analyze():
    from phase6_cross import delong_paired
    dev = pd.read_csv(os.path.join(H.OUT, "combo", "dev.csv")); car = {(a, b) for a, b in dev[dev.carried][["pipeline", "label"]].values}; ix = pd.read_csv(IX); o = []
    s = lambda m, c, q: np.load(os.path.join(OUT, f"quantum_3__{m}__{c}.npy"))[:, [C.LABELS.index(l) for l in q]].max(1)
    for k, f, outs in TASKS:
        for m in H.MODELS:
            for nm, c in [("D_RAW", "RAW+DnCNN"), ("D_P", "D+P"), ("D_C", "D+" + CTRL[k])]:
                a, b, p = delong_paired(ix[f].values, s(m, "D+" + k, outs), s(m, c, outs))
                o.append(dict(pipeline=k, finding=f, carried=any((k, l) in car for l in outs), positives=int(ix[f].sum()), model=m, reference=nm, auc=a, ref=b, delta=100 * (a - b), p=p))
    t = pd.DataFrame(o); t["q"] = np.nan
    for g in (t.carried & t.reference.isin(["D_RAW", "D_P"]), t.carried & (t.reference == "D_C")):
        t.loc[g, "q"] = bh(t.p[g])
    t.to_csv(os.path.join(OUT, "H_tests.csv"), index=False); v = []
    for (k, f), g in t[t.carried].groupby(["pipeline", "finding"], sort=False):
        a, b, c = (g[g.reference == x] for x in ("D_RAW", "D_P", "D_C")); up = lambda x: (x.delta > 0).all(); sg = lambda x: ((x.q < .05) & (x.delta > 0)).any(); ps = up(a) and up(b) and sg(a)
        v.append(dict(pipeline=k, finding=f, vs_D_RAW=a.delta.round(1).tolist(), vs_D_P=b.delta.round(1).tolist(), vs_D_C=c.delta.round(1).tolist(), verdict="PASS" if ps else "fail", target_specific=bool(ps and up(c) and sg(c))))
    v = pd.DataFrame(v); v.to_csv(os.path.join(OUT, "H_verdict.csv"), index=False); pd.set_option("display.width", 250); print(t.round(4).to_string()); print(v.to_string()); print("CRADI_H_DONE")


if __name__ == "__main__":
    globals()[sys.argv[1]]()
