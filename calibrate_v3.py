"""Label-free strength calibration and cache building for phase 5.

  python calibrate_v3.py calibrate   -> results/analysis/phase5_strength.json (+ SSIM table)
  python calibrate_v3.py cache_ext   -> cache/{subset,ext_indiana,ext_jsrt,ext_tb}_<cond>_256.u8 (small, WSL disk)
  python calibrate_v3.py cache_base <cond>
                                     -> F:/cxr_phase5_cache/base_<cond>_256.u8 (4.4 GB each, kept on F: because the
                                        WSL disk lives on the nearly full C: drive) + its entry in phase5_norm.json
  python calibrate_v3.py stage <cond> / unstage <cond>
                                     -> copy one base cache into cache/ for training, then remove the copy

Rule (fixed in advance): for each pipeline, the largest strength on STRENGTH_GRID whose mean SSIM to the
preprocessed raw image is >= 0.90 on 200 randomly drawn NIH base-training images (seed 0; no labels used).
Images come from the existing raw 256 px caches, so every pipeline runs at network resolution.
"""
import os, sys, json, time, shutil, numpy as np, pandas as pd
from multiprocessing import Pool
from skimage.metrics import structural_similarity as ssim
import config as C
from enhancements_v3 import V3, STRENGTH_GRID, enhance_v3, preprocess, to_float

S = C.CACHE_SIZE
AN = os.path.join(C.RESULTS_DIR, "analysis")
SOURCES = {"base": "base_256.u8", "subset": "subset_RAW_256.u8", "ext_indiana": "ext_indiana_RAW_256.u8",
           "ext_jsrt": "ext_jsrt_RAW_256.u8", "ext_tb": "ext_tb_RAW_256.u8"}
INDEX = {"base": "base_index.csv", "subset": "subset_index.csv", "ext_indiana": "ext_indiana_index.csv",
         "ext_jsrt": "ext_jsrt_index.csv", "ext_tb": "ext_tb_index.csv"}


def raw_mm(name):
    n = len(pd.read_csv(os.path.join(C.CACHE_DIR, INDEX[name])))
    return np.memmap(os.path.join(C.CACHE_DIR, SOURCES[name]), np.uint8, "r", shape=(n, S, S)), n


def calibrate():
    mm, n = raw_mm("base")
    idx = pd.read_csv(os.path.join(C.CACHE_DIR, "base_index.csv"))
    pick = np.random.RandomState(0).choice(np.where(idx.split == "train")[0], 200, replace=False)
    ims = [np.asarray(mm[i]) for i in pick]
    refs = [preprocess(u) for u in ims]
    out, rows = {}, []
    for c in V3:
        if c == "P":
            continue
        best = STRENGTH_GRID[0]
        for a in STRENGTH_GRID:
            s = float(np.mean([ssim(r, to_float(enhance_v3(u, c, {c: a})), data_range=1.0) for u, r in zip(ims, refs)]))
            rows.append({"condition": c, "strength": a, "mean_ssim": s})
            print(c, a, round(s, 4), flush=True)
            if s >= 0.90:
                best = a
        out[c] = best
    json.dump(out, open(os.path.join(AN, "phase5_strength.json"), "w"), indent=2)
    pd.DataFrame(rows).to_csv(os.path.join(AN, "phase5_strength_ssim.csv"), index=False)
    print("selected", out)


ST = None


def init():
    global ST
    ST = json.load(open(os.path.join(AN, "phase5_strength.json")))


CONDS = V3


def init_c(conds):
    global CONDS
    init(); CONDS = conds


def work(u8):
    return np.stack([enhance_v3(u8, c, ST) for c in CONDS])


F_DIR = "/mnt/f/cxr_phase5_cache"


def build(name, conds=V3):
    mm, n = raw_mm(name)
    outs = {c: np.memmap(os.path.join(C.CACHE_DIR, f"{name}_{c}_{S}.u8"), np.uint8, "w+", shape=(n, S, S)) for c in conds}
    t = time.time(); B = 512
    with Pool(6, initializer=init_c, initargs=(conds,)) as pool:
        for s in range(0, n, B):
            arr = pool.map(work, [np.asarray(mm[i]) for i in range(s, min(n, s + B))], chunksize=16)
            for j, a in enumerate(arr):
                for k, c in enumerate(conds):
                    outs[c][s + j] = a[k]
    for o in outs.values():
        o.flush()
    print(f"{name}: {n} images x {len(conds)} conditions in {time.time() - t:.0f}s", flush=True)


def norm_stat(c):
    """Mean / std of one condition over 5,000 fixed NIH base-training images; merged into phase5_norm.json."""
    idx = pd.read_csv(os.path.join(C.CACHE_DIR, "base_index.csv"))
    tr = np.where(idx.split == "train")[0]
    pick = np.sort(np.random.RandomState(1).choice(tr, 5000, replace=False))
    f = "base_256.u8" if c == "RAW" else f"base_{c}_{S}.u8"
    x = np.memmap(os.path.join(C.CACHE_DIR, f), np.uint8, "r", shape=(len(idx), S, S))[pick].astype(np.float32) / 255
    p = os.path.join(AN, "phase5_norm.json")
    res = json.load(open(p)) if os.path.exists(p) else {}
    res[c] = {"mean": float(x.mean()), "std": float(x.std())}
    json.dump(res, open(p, "w"), indent=2)
    print("norm", c, res[c], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "calibrate":
        calibrate()
    elif sys.argv[1] == "cache_ext":
        for name in ["subset", "ext_indiana", "ext_jsrt", "ext_tb"]:
            build(name)
        norm_stat("RAW")
    elif sys.argv[1] == "cache_base":
        c = sys.argv[2]; dst = os.path.join(F_DIR, f"base_{c}_{S}.u8"); os.makedirs(F_DIR, exist_ok=True)
        if not os.path.exists(dst):
            build("base", [c]); norm_stat(c)
            src = os.path.join(C.CACHE_DIR, f"base_{c}_{S}.u8")
            shutil.copyfile(src, dst + ".part"); os.replace(dst + ".part", dst); os.remove(src)
    elif sys.argv[1] == "stage":
        c = sys.argv[2]; dst = os.path.join(C.CACHE_DIR, f"base_{c}_{S}.u8")
        if not os.path.exists(dst):
            shutil.copyfile(os.path.join(F_DIR, f"base_{c}_{S}.u8"), dst)
    elif sys.argv[1] == "unstage":
        f = os.path.join(C.CACHE_DIR, f"base_{sys.argv[2]}_{S}.u8")
        if os.path.exists(f):
            os.remove(f)
