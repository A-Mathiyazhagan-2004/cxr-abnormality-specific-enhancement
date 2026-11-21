"""Phase 4: improved variants of E1, E4 and E5, selected without touching the evaluation sets.

  cache  : python tune_variants.py cache            NIH base-validation tuning set (RAW + 12 variants)
  select : python tune_variants.py select           writes results/analysis/phase4_selection.json
  ext    : python tune_variants.py ext              Indiana + JSRT caches for the selected variants

Tuning set: NIH base-validation patients only (never used for testing). Tasks mirror the Indiana tasks:
cardiomegaly, effusion and nodule or mass vs 'No Finding' (normals subsampled to 2,000, seed 0).
Rule fixed in advance: for each pipeline the variant with the highest pooled out-of-fold AUROC of its FUSED input
(Fk*) on the tuning set is selected (EfficientNet-B0, 5 folds); ties broken by the replacement input. The selected
variant is then evaluated once on Indiana (and JSRT for E5) with three architectures.
"""
import os, sys, json, time, numpy as np, pandas as pd, cv2
from multiprocessing import Pool
import config as C
from enhancements import enhance, VARIANTS

TASKS = {"E1": "cardiomegaly", "E4": "effusion", "E5": "nodule_mass"}
ALL = ["RAW"] + [v for vs in VARIANTS.values() for v in vs]


def nih_index():
    b = pd.read_csv(os.path.join(C.CACHE_DIR, "base_index.csv"))
    b = b[b.split == "val"].reset_index(drop=True)
    f = b["Finding Labels"].str.split("|")
    b["task_cardiomegaly"] = f.map(lambda s: int("Cardiomegaly" in s))
    b["task_effusion"] = f.map(lambda s: int("Effusion" in s))
    b["task_nodule_mass"] = f.map(lambda s: int("Nodule" in s or "Mass" in s))
    b["normal"] = f.map(lambda s: int(s == ["No Finding"]))
    pos = b[[f"task_{t}" for t in TASKS.values()]].sum(1) > 0
    norm = b[b.normal == 1].sample(n=min(2000, int(b.normal.sum())), random_state=0)
    d = pd.concat([b[pos], norm]).drop_duplicates("Image Index").reset_index(drop=True)
    d["group"] = d["Patient ID"]
    return d


def work(args):
    path, conds = args
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    im = cv2.resize(im, (C.ENHANCE_SIZE, C.ENHANCE_SIZE), interpolation=cv2.INTER_AREA)
    return np.stack([cv2.resize(enhance(im, c), (C.CACHE_SIZE, C.CACHE_SIZE), interpolation=cv2.INTER_AREA)
                     for c in conds])


def build(name, df, conds):
    n, S = len(df), C.CACHE_SIZE
    mms = {c: np.memmap(os.path.join(C.CACHE_DIR, f"ext_{name}_{c}_{S}.u8"), np.uint8, "w+", shape=(n, S, S))
           for c in conds}
    t = time.time()
    with Pool(6) as pool:
        for i, arr in enumerate(pool.imap(work, [(p, conds) for p in df.path.values], chunksize=8)):
            for j, c in enumerate(conds):
                mms[c][i] = arr[j]
    for m in mms.values():
        m.flush()
    print(f"{name} {conds}: {n} images in {time.time() - t:.0f}s", flush=True)


def select():
    out = {}
    for k, task in TASKS.items():
        d = os.path.join(C.RESULTS_DIR, "binary", f"nihval_{task}", "efficientnet_b0")
        r = {c: json.load(open(os.path.join(d, f"{c}_folds.json")))["pooled_auc"]
             for c in ["RAW"] + VARIANTS[k] + ["F" + v[1:] for v in VARIANTS[k]]}
        best = max(VARIANTS[k], key=lambda v: (r["F" + v[1:]], r[v]))
        out[k] = {"task": task, "selected": best, "tuning_auc": r}
        print(k, task, "selected", best, {c: round(a, 4) for c, a in r.items()})
    json.dump(out, open(os.path.join(C.RESULTS_DIR, "analysis", "phase4_selection.json"), "w"), indent=2)


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "cache":
        d = nih_index(); d.to_csv(os.path.join(C.CACHE_DIR, "ext_nihval_index.csv"), index=False)
        print("nihval", len(d), {t: int(d["task_" + t].sum()) for t in TASKS.values()}, "normal", int(d.normal.sum()))
        build("nihval", d, ALL)
    elif step == "select":
        select()
    elif step == "ext":
        sel = json.load(open(os.path.join(C.RESULTS_DIR, "analysis", "phase4_selection.json")))
        conds = [v["selected"] for v in sel.values()]
        build("indiana", pd.read_csv(os.path.join(C.CACHE_DIR, "ext_indiana_index.csv")), conds)
        build("jsrt", pd.read_csv(os.path.join(C.CACHE_DIR, "ext_jsrt_index.csv")), [sel["E5"]["selected"]])
