"""Build the leakage-free base-training set from the full NIH ChestX-ray14 dataset.

* Every patient that appears in NIH_front_1000 (train OR test) is removed, so the
  base model never sees any patient used for fine-tuning / testing.
* Remaining images are split patient-wise into base-train (90%) / base-val (10%).
* Images are resized to CACHE_SIZE x CACHE_SIZE (area interpolation) and stored as
  a uint8 memmap for fast training.
"""
import os, glob, numpy as np, pandas as pd, cv2
from multiprocessing import Pool
from tqdm import tqdm
import config as C


def index_nih_images():
    paths = {}
    for d in sorted(glob.glob(os.path.join(C.NIH_ROOT, "images_*", "images"))):
        for f in os.listdir(d):
            paths[f] = os.path.join(d, f)
    return paths


def label_matrix(df):
    y = np.zeros((len(df), len(C.LABELS)), np.uint8)
    for i, s in enumerate(df["Finding Labels"].values):
        for lab in s.split("|"):
            if lab in C.LABELS:
                y[i, C.LABELS.index(lab)] = 1
    return y


def load(path):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return cv2.resize(im, (C.CACHE_SIZE, C.CACHE_SIZE), interpolation=cv2.INTER_AREA)


def main():
    meta = pd.read_csv(C.NIH_META)
    sub = set(os.listdir(os.path.join(C.SUBSET_ROOT, "train", "images"))) | \
          set(os.listdir(os.path.join(C.SUBSET_ROOT, "test", "images")))
    sub_patients = set(meta.loc[meta["Image Index"].isin(sub), "Patient ID"])
    base = meta[~meta["Patient ID"].isin(sub_patients)].reset_index(drop=True)
    print(f"NIH images: {len(meta)} | subset patients excluded: {len(sub_patients)} "
          f"| base images: {len(base)}")

    rng = np.random.RandomState(42)
    pats = base["Patient ID"].unique()
    rng.shuffle(pats)
    val_p = set(pats[: int(0.1 * len(pats))])
    base["split"] = np.where(base["Patient ID"].isin(val_p), "val", "train")

    paths = index_nih_images()
    base["path"] = base["Image Index"].map(paths)
    assert base["path"].notna().all()
    out_csv = os.path.join(C.CACHE_DIR, "base_index.csv")
    base[["Image Index", "Patient ID", "Finding Labels", "View Position", "split", "path"]].to_csv(out_csv, index=False)
    np.save(os.path.join(C.CACHE_DIR, "base_labels.npy"), label_matrix(base))

    n = len(base)
    mm_path = os.path.join(C.CACHE_DIR, f"base_{C.CACHE_SIZE}.u8")
    done_path = os.path.join(C.CACHE_DIR, "base_done.npy")
    mm = np.memmap(mm_path, np.uint8, "r+" if os.path.exists(mm_path) else "w+",
                   shape=(n, C.CACHE_SIZE, C.CACHE_SIZE))
    done = np.load(done_path) if os.path.exists(done_path) else np.zeros(n, bool)
    todo = np.where(~done)[0]
    print("to process:", len(todo))
    chunk = 2000
    with Pool(8) as pool:
        for s in tqdm(range(0, len(todo), chunk)):
            idx = todo[s:s + chunk]
            ims = pool.map(load, base["path"].values[idx], chunksize=32)
            mm[idx] = np.stack(ims)
            mm.flush()
            done[idx] = True
            np.save(done_path, done)
    print("base cache complete:", mm.shape)


if __name__ == "__main__":
    main()
