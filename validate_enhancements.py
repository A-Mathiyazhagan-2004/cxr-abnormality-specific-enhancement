"""Validity checks of the seven enhancement pipelines (does each operator do what the paper says it does?).

Criteria were fixed before running. They are measured on the cached 256 x 256 images that the networks
actually receive, for 300 random images of each dataset (NIH subset test split, Indiana, Shenzhen/Montgomery).

Generic (every pipeline)
  G1 valid output       uint8, same size, no constant image
  G2 deterministic      enhancing the same 512 x 512 input twice gives identical output (20 NIH originals)
  G3 not identity       mean |E - RAW| > 2 grey levels
  G4 anatomy preserved  SSIM(E, RAW) >= 0.50 and Spearman rho(E, RAW) >= 0.80 (density ordering kept, i.e. not an edge map)
Pipeline-specific (median ratio E / RAW over images; pass if it moves in the designed direction)
  E1 cardiac boundary    edge-to-noise ratio (90th pct gradient / median |Laplacian|) increases
  E2 opacity contrast    local contrast (mean 15x15 local SD) increases and fine noise (median |Laplacian|) does not increase
  E3 fine detail         band-pass detail energy (DoG sigma 0.75-1.5) increases
  E4 pleural interface   local contrast increases and fine noise does not increase
  E5 focal lesions       top-hat response energy (WTH + BTH, 31 px at 512 -> 15 px at 256) increases
  E6 global lucency      dynamic range (5th-95th percentile spread) increases and local contrast increases
  E7 vertical edges      ratio mean|G_x| / mean|G_y| increases
outputs: results/analysis/enhancement_validity.csv
"""
import os, numpy as np, pandas as pd, cv2
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity as ssim
import config as C
from enhancements import enhance

N = 300
rng = np.random.RandomState(0)


def mm(prefix, cond, n):
    return np.memmap(os.path.join(C.CACHE_DIR, f"{prefix}_{cond}_{C.CACHE_SIZE}.u8"), np.uint8, "r",
                     shape=(n, C.CACHE_SIZE, C.CACHE_SIZE))


def lap(x): return float(np.median(np.abs(cv2.Laplacian(x, cv2.CV_32F))))
def grad(x):
    gx, gy = cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1)
    return np.hypot(gx, gy), np.abs(gx).mean(), np.abs(gy).mean()
def local_sd(x):
    m = cv2.blur(x, (15, 15)); return float(np.sqrt(np.clip(cv2.blur(x * x, (15, 15)) - m * m, 0, None)).mean())
def dog(x): return float(np.abs(cv2.GaussianBlur(x, (0, 0), 0.75) - cv2.GaussianBlur(x, (0, 0), 1.5)).mean())
def tophat(x):
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    return float((cv2.morphologyEx(x, cv2.MORPH_TOPHAT, se) + cv2.morphologyEx(x, cv2.MORPH_BLACKHAT, se)).mean())


def feats(u8):
    x = u8.astype(np.float32) / 255
    g, gx, gy = grad(x)
    return {"enr": np.percentile(g, 90) / (lap(x) + 1e-6), "noise": lap(x), "lsd": local_sd(x), "dog": dog(x),
            "tophat": tophat(x), "range": np.percentile(x, 95) - np.percentile(x, 5), "gxgy": gx / (gy + 1e-6)}


SPECIFIC = {
    "E1": [("enr", ">")],
    "E2": [("lsd", ">"), ("noise", "<=")],
    "E3": [("dog", ">")],
    "E4": [("lsd", ">"), ("noise", "<=")],
    "E5": [("tophat", ">")],
    "E6": [("range", ">"), ("lsd", ">")],
    "E7": [("gxgy", ">")],
}


def main():
    sets = [("NIH test", "subset", pd.read_csv(os.path.join(C.CACHE_DIR, "subset_index.csv")))]
    sets[0] = (sets[0][0], "subset", sets[0][2], np.where(sets[0][2].split == "test")[0])
    for name, pre in (("Indiana", "ext_indiana"), ("Shenzhen+Montgomery", "ext_tb")):
        d = pd.read_csv(os.path.join(C.CACHE_DIR, f"{pre}_index.csv")); sets.append((name, pre, d, np.arange(len(d))))
    # G2 determinism on 20 NIH originals at 512
    idx = sets[0][2]; det = {}
    for p in idx.path.values[:20]:
        im = cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (C.ENHANCE_SIZE,) * 2, interpolation=cv2.INTER_AREA)
        for c in C.CONDITIONS[1:]:
            det[c] = det.get(c, True) and np.array_equal(enhance(im, c), enhance(im, c))
    rows = []
    for name, pre, d, pool in sets:
        sel = rng.choice(pool, min(N, len(pool)), replace=False)
        raw = mm(pre, "RAW", len(d)); fr = [feats(raw[i]) for i in sel]
        for c in C.CONDITIONS[1:]:
            e = mm(pre, c, len(d))
            diff, ss, rho, ok_g1, ratios = [], [], [], True, {k: [] for k in fr[0]}
            for j, i in enumerate(sel):
                a, b = raw[i], e[i]
                ok_g1 &= b.dtype == np.uint8 and b.shape == a.shape and b.std() > 1
                diff.append(np.abs(a.astype(int) - b).mean()); ss.append(ssim(a, b, data_range=255))
                rho.append(spearmanr(a[::4, ::4].ravel(), b[::4, ::4].ravel())[0])
                fe = feats(b)
                for k in ratios:
                    ratios[k].append(fe[k] / (fr[j][k] + 1e-9))
            r = {"dataset": name, "pipeline": c, "G1_valid": ok_g1, "G2_deterministic": det[c],
                 "mean_abs_diff": np.mean(diff), "G3_not_identity": np.mean(diff) > 2,
                 "SSIM_median": np.median(ss), "rho_median": np.median(rho),
                 "G4_anatomy_kept": np.median(ss) >= 0.5 and np.median(rho) >= 0.8}
            spec_ok, desc = True, []
            for k, op in SPECIFIC[c]:
                med = float(np.median(ratios[k])); frac = float(np.mean(np.array(ratios[k]) > 1)) if op == ">" else \
                    float(np.mean(np.array(ratios[k]) <= 1.0001))
                ok = med > 1 if op == ">" else med <= 1.0001
                spec_ok &= ok; desc.append(f"{k} ratio {med:.3f} ({frac * 100:.0f}% of images)")
            r.update({"specific_check": "; ".join(desc), "specific_pass": spec_ok})
            r["ALL_PASS"] = all([r["G1_valid"], r["G2_deterministic"], r["G3_not_identity"], r["G4_anatomy_kept"], spec_ok])
            rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(C.RESULTS_DIR, "analysis", "enhancement_validity.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
    print(T[["dataset", "pipeline", "SSIM_median", "rho_median", "mean_abs_diff", "specific_check", "ALL_PASS"]].round(3).to_string())


if __name__ == "__main__":
    main()
