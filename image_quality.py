"""No-reference / full-reference image-quality measures of each enhancement on the test split.

Entropy (bits), EME (Agaian measure of enhancement, 8x8 blocks), CII (contrast improvement
index = local-contrast(enh)/local-contrast(raw)), SSIM and PSNR w.r.t. the raw image.
"""
import os, numpy as np, pandas as pd
from skimage.metrics import structural_similarity, peak_signal_noise_ratio
import config as C


def entropy(im):
    h = np.bincount(im.ravel(), minlength=256).astype(float); h /= h.sum(); h = h[h > 0]
    return float(-(h * np.log2(h)).sum())


def eme(im, b=8):
    x = im.astype(float) + 1
    H, W = x.shape; v = []
    for i in range(0, H - b + 1, b):
        for j in range(0, W - b + 1, b):
            blk = x[i:i + b, j:j + b]; v.append(20 * np.log(blk.max() / blk.min()))
    return float(np.mean(v))


def local_contrast(im, b=3):
    from scipy.ndimage import maximum_filter, minimum_filter
    x = im.astype(float)
    mx, mn = maximum_filter(x, b), minimum_filter(x, b)
    return float(np.mean((mx - mn) / (mx + mn + 1e-6)))


def main():
    idx = pd.read_csv(os.path.join(C.CACHE_DIR, "subset_index.csv"))
    te = np.where(idx.split == "test")[0]
    rng = np.random.RandomState(0); te = rng.choice(te, 300, replace=False)
    mm = {c: np.memmap(os.path.join(C.CACHE_DIR, f"subset_{c}_{C.CACHE_SIZE}.u8"), np.uint8, "r",
                       shape=(len(idx), C.CACHE_SIZE, C.CACHE_SIZE)) for c in C.CONDITIONS}
    rows = []
    for c in C.CONDITIONS:
        for i in te:
            r, e = np.asarray(mm["RAW"][i]), np.asarray(mm[c][i])
            rows.append({"condition": c, "entropy": entropy(e), "EME": eme(e),
                         "CII": local_contrast(e) / local_contrast(r),
                         "SSIM_vs_raw": structural_similarity(r, e, data_range=255),
                         "PSNR_vs_raw": peak_signal_noise_ratio(r, e, data_range=255) if c != "RAW" else np.inf})
    df = pd.DataFrame(rows)
    t = df.groupby("condition").agg(["mean", "std"]).reindex(C.CONDITIONS)
    os.makedirs(os.path.join(C.RESULTS_DIR, "analysis"), exist_ok=True)
    t.to_csv(os.path.join(C.RESULTS_DIR, "analysis", "image_quality.csv"))
    print(df.groupby("condition").mean().reindex(C.CONDITIONS).round(3).to_string())


if __name__ == "__main__":
    main()
