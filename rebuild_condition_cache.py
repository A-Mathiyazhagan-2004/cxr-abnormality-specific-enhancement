"""Recompute the cached images of one condition (e.g. after a pipeline correction) for every dataset cache.

usage: python rebuild_condition_cache.py E3
"""
import os, sys, numpy as np, pandas as pd, cv2
from multiprocessing import Pool
import config as C
from enhancements import enhance

COND = sys.argv[1]


def work(path):
    im = cv2.resize(cv2.imread(path, cv2.IMREAD_GRAYSCALE), (C.ENHANCE_SIZE,) * 2, interpolation=cv2.INTER_AREA)
    return cv2.resize(enhance(im, COND), (C.CACHE_SIZE,) * 2, interpolation=cv2.INTER_AREA)


if __name__ == "__main__":
    for prefix in ("subset", "ext_indiana", "ext_tb"):
        df = pd.read_csv(os.path.join(C.CACHE_DIR, f"{prefix}_index.csv"))
        out = np.memmap(os.path.join(C.CACHE_DIR, f"{prefix}_{COND}_{C.CACHE_SIZE}.u8"), np.uint8, "r+",
                        shape=(len(df), C.CACHE_SIZE, C.CACHE_SIZE))
        with Pool(6) as pool:
            for i, a in enumerate(pool.imap(work, df.path.values, chunksize=8)):
                out[i] = a
        out.flush(); print(prefix, len(df), "done", flush=True)
