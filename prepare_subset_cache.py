"""Enhance NIH_front_1000 with all 8 conditions and cache them.

For each image: original PNG (1024) -> area-resize to 512 -> pipeline -> area-resize to 256.
Also writes a patient-wise train/val split of the subset's train folder (85/15),
label matrices, and a qualitative example figure.
"""
import os, numpy as np, pandas as pd, cv2, time
from multiprocessing import Pool
from tqdm import tqdm
import config as C
from enhancements import enhance
from prepare_base_cache import label_matrix


def build_index():
    meta = pd.read_csv(C.NIH_META).set_index("Image Index")
    rows = []
    for split in ("train", "test"):
        d = os.path.join(C.SUBSET_ROOT, split, "images")
        for f in sorted(os.listdir(d)):
            rows.append((f, split, os.path.join(d, f)))
    df = pd.DataFrame(rows, columns=["Image Index", "split", "path"])
    df = df.join(meta[["Finding Labels", "Patient ID", "View Position"]], on="Image Index")
    rng = np.random.RandomState(42)
    tr_p = df.loc[df.split == "train", "Patient ID"].unique()
    rng.shuffle(tr_p)
    val_p = set(tr_p[: int(0.15 * len(tr_p))])
    df.loc[(df.split == "train") & df["Patient ID"].isin(val_p), "split"] = "val"
    return df.reset_index(drop=True)


def work(path):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    im = cv2.resize(im, (C.ENHANCE_SIZE, C.ENHANCE_SIZE), interpolation=cv2.INTER_AREA)
    out = []
    for c in C.CONDITIONS:
        e = enhance(im, c)
        out.append(cv2.resize(e, (C.CACHE_SIZE, C.CACHE_SIZE), interpolation=cv2.INTER_AREA))
    return np.stack(out)


def main():
    df = build_index()
    df.to_csv(os.path.join(C.CACHE_DIR, "subset_index.csv"), index=False)
    np.save(os.path.join(C.CACHE_DIR, "subset_labels.npy"), label_matrix(df))
    print(df.split.value_counts().to_dict())
    n = len(df)
    mms = {c: np.memmap(os.path.join(C.CACHE_DIR, f"subset_{c}_{C.CACHE_SIZE}.u8"), np.uint8, "w+",
                        shape=(n, C.CACHE_SIZE, C.CACHE_SIZE)) for c in C.CONDITIONS}
    t = time.time()
    with Pool(6) as pool:
        for i, arr in enumerate(tqdm(pool.imap(work, df.path.values, chunksize=8), total=n)):
            for j, c in enumerate(C.CONDITIONS):
                mms[c][i] = arr[j]
    for m in mms.values():
        m.flush()
    print(f"done in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
