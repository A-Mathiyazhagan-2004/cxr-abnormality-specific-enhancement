"""Phase 8H (docs/phase8_plan.md): DnCNN followed by a target pipeline. Development on NIH validation images only.
python phase8_combo.py dev
"""
import os, sys, time, numpy as np, pandas as pd, torch
from multiprocessing import Pool
import config as C, phase8 as H
from noise import add_noise, LEVELS
from phase7 import predict_arr
from sklearn.metrics import roc_auc_score

S = C.CACHE_SIZE; OUT = os.path.join(H.OUT, "combo"); os.makedirs(OUT, exist_ok=True)
CONDS = ["RAW", "P", "N", "B"] + H.V3; CTRL = dict(E1v3="P", E2v3="B", E3v3="B", E4v3="P", E5v3="N", E6v3="P", E7v3="N"); NETS = ["efficientnet_b0", "densenet121"]


def _n(a):
    u, l, i = a; return add_noise(u, "quantum", LEVELS[l - 1], np.random.default_rng([90, l, i]))


def dev():
    idx = pd.read_csv(os.path.join(C.CACHE_DIR, "base_index.csv")); va = np.where(idx.split == "val")[0]; Y = np.load(os.path.join(C.CACHE_DIR, "base_labels.npy"))[va]
    mm = np.memmap(os.path.join(C.CACHE_DIR, f"base_{S}.u8"), np.uint8, "r", shape=(len(idx), S, S)); f = lambda l, m, c: os.path.join(OUT, f"val_quantum_{l}__{m}__D+{c}.npy")
    with Pool(8) as pool:
        for l in range(1, 6):
            if all(os.path.exists(f(l, m, c)) for m in NETS for c in CONDS):
                continue
            t = time.time(); d = H.run_dncnn(np.stack(pool.map(_n, [(np.asarray(mm[i]), l, int(i)) for i in va], chunksize=32))); torch.cuda.empty_cache()
            for c in CONDS:
                if all(os.path.exists(f(l, m, c)) for m in NETS):
                    continue
                im = d if c == "RAW" else np.stack(pool.map(H._enh, [(u, c) for u in d], chunksize=32))
                for m in NETS:
                    n = H.build_model(m, pretrained=False); n.load_state_dict(torch.load(H.ck(m, c), map_location="cpu")); n = n.eval().cuda()
                    np.save(f(l, m, c), predict_arr(n, im, c, 32).astype(np.float32)); del n; torch.cuda.empty_cache()
            print("level", l, f"{time.time() - t:.0f}s", flush=True)
    a = lambda m, c, j: 100 * np.mean([roc_auc_score(Y[:, j], np.load(f(l, m, c))[:, j]) for l in range(1, 6)]); o = []
    for k in H.V3:
        for lab in C.TARGET_LABELS[k[:2]]:
            j = C.LABELS.index(lab); r = dict(pipeline=k, label=lab, positives=int(Y[:, j].sum()))
            for m in NETS:
                e = a(m, k, j); r.update({f"{m[:5]}_auc": e, f"{m[:5]}_vs_D_RAW": e - a(m, "RAW", j), f"{m[:5]}_vs_D_P": e - a(m, "P", j), f"{m[:5]}_control": e - a(m, CTRL[k], j)})
            r["carried"] = r["positives"] >= 40 and all(v > 0 for q, v in r.items() if "_vs_" in q); o.append(r)
    t = pd.DataFrame(o); t.to_csv(os.path.join(OUT, "dev.csv"), index=False); pd.set_option("display.width", 250); print(t.round(2).to_string()); print("DEV_DONE")


if __name__ == "__main__":
    {"dev": dev}[sys.argv[1]]()
