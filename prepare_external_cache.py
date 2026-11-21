"""Enhance the external datasets with all 8 conditions and cache them (same recipe as the NIH subset).

  indiana : Indiana University CXR (Open-i), frontal views only. Labels mapped from MeSH terms to the
            ChestX-ray14 labels (external validation) plus the single-abnormality task labels.
  tb      : Shenzhen + Montgomery tuberculosis sets (TB vs normal; label = filename suffix _0/_1).

Each image: grayscale -> area-resize to 512 x 512 -> pipeline -> area-resize to 256 x 256.
Outputs: cache/ext_<name>_index.csv, cache/ext_<name>_<cond>_256.u8
"""
import os, re, sys, glob, time, numpy as np, pandas as pd, cv2
from multiprocessing import Pool
from tqdm import tqdm
import config as C
from enhancements import enhance

IU = "/mnt/f/Indiana University CXR"
SZ = "/mnt/f/Shenzhen Hospital CXR Set/CXR_png"
MC = "/mnt/f/Montgomery County CXR Set/MontgomerySet/CXR_png"
JS = "/mnt/f/JSRT"  # JSRT (Shiraishi et al. 2000), Kaggle copy raddar/nodules-in-chest-xrays-jsrt

# MeSH (first term of each ';'-separated finding) -> ChestX-ray14 label. Fixed before any experiment.
MESH_TO_NIH = {
    "Atelectasis": ["Pulmonary Atelectasis"],
    "Cardiomegaly": ["Cardiomegaly"],
    "Consolidation": ["Consolidation"],
    "Edema": ["Pulmonary Edema"],
    "Effusion": ["Pleural Effusion"],
    "Emphysema": ["Emphysema", "Pulmonary Emphysema", "Bullous Emphysema"],
    "Fibrosis": ["Pulmonary Fibrosis", "Fibrosis"],
    "Hernia": ["Hernia, Hiatal", "Hernia, Diaphragmatic"],
    "Infiltration": ["Infiltrate"],
    "Mass": ["Mass"],
    "Nodule": ["Nodule"],
    "Pleural_Thickening": ["Thickening/pleura"],   # matched on term + location
    "Pneumonia": ["Pneumonia"],
    "Pneumothorax": ["Pneumothorax", "Hydropneumothorax", "Hemopneumothorax"],
}
# single-abnormality tasks: finding vs radiologically normal studies, each tied a priori to its pipeline(s)
TASKS = {
    "cardiomegaly": (["Cardiomegaly"], ["E1"]),
    "airspace_opacity": (["Airspace Disease", "Consolidation", "Pneumonia", "Infiltrate"], ["E2", "E3"]),
    "effusion": (["Pleural Effusion"], ["E4"]),
    "nodule_mass": (["Nodule", "Mass"], ["E5"]),
    "emphysema": (["Emphysema", "Pulmonary Emphysema", "Bullous Emphysema"], ["E6"]),
    "atelectasis": (["Pulmonary Atelectasis"], ["E7"]),
}


def mesh_terms(s):
    terms = []
    for item in str(s).split(";"):
        parts = [p.strip() for p in item.split("/")]
        if parts and parts[0]:
            terms.append((parts[0], parts[1:]))
    return terms


def has(terms, names):
    for n in names:
        if "/" in n:
            a, b = n.split("/")
            if any(t == a and b in loc for t, loc in terms):
                return True
        elif any(t == n for t, _ in terms):
            return True
    return False


def indiana_index():
    p = pd.read_csv(os.path.join(IU, "indiana_projections.csv"))
    r = pd.read_csv(os.path.join(IU, "indiana_reports.csv")).set_index("uid")
    p = p[p.projection == "Frontal"].join(r[["MeSH", "Problems"]], on="uid")
    p["path"] = [os.path.join(IU, "images", "images_normalized", f) for f in p.filename]
    p = p[[os.path.exists(x) for x in p.path]].reset_index(drop=True)
    terms = [mesh_terms(s) for s in p.MeSH]
    for lab, names in MESH_TO_NIH.items():
        p[lab] = [int(has(t, names)) for t in terms]
    p["normal"] = (p.Problems.fillna("").str.strip().str.lower() == "normal").astype(int)
    for task, (names, _) in TASKS.items():
        p["task_" + task] = [int(has(t, names)) for t in terms]
    p["group"] = p.uid
    return p


def jsrt_index():
    """JSRT: 154 radiographs with one lung nodule (JPCLN*) and 93 without (JPCNN*); 2048 x 2048, one per patient."""
    files = sorted(f for f in os.listdir(os.path.join(JS, "images", "images")) if f.endswith(".png"))
    return pd.DataFrame({"filename": files, "path": [os.path.join(JS, "images", "images", f) for f in files],
                         "nodule": [int(f.startswith("JPCLN")) for f in files], "group": files})


def tb_index():
    rows = []
    for src, d in (("shenzhen", SZ), ("montgomery", MC)):
        for f in sorted(os.listdir(d)):
            if f.endswith(".png"):
                rows.append({"source": src, "filename": f, "path": os.path.join(d, f),
                             "tb": int(f[-5] == "1"), "group": f[:-6]})
    return pd.DataFrame(rows)


def work(path):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    im = cv2.resize(im, (C.ENHANCE_SIZE, C.ENHANCE_SIZE), interpolation=cv2.INTER_AREA)
    return np.stack([cv2.resize(enhance(im, c), (C.CACHE_SIZE, C.CACHE_SIZE), interpolation=cv2.INTER_AREA)
                     for c in C.CONDITIONS])


def build(name, df):
    df.to_csv(os.path.join(C.CACHE_DIR, f"ext_{name}_index.csv"), index=False)
    n = len(df)
    mms = {c: np.memmap(os.path.join(C.CACHE_DIR, f"ext_{name}_{c}_{C.CACHE_SIZE}.u8"), np.uint8, "w+",
                        shape=(n, C.CACHE_SIZE, C.CACHE_SIZE)) for c in C.CONDITIONS}
    t = time.time()
    with Pool(6) as pool:
        for i, arr in enumerate(tqdm(pool.imap(work, df.path.values, chunksize=4), total=n, mininterval=30)):
            for j, c in enumerate(C.CONDITIONS):
                mms[c][i] = arr[j]
    for m in mms.values():
        m.flush()
    print(f"{name}: {n} images in {time.time() - t:.0f}s", flush=True)


def work_hr(args):
    path, conds = args
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    im = cv2.resize(im, (C.ENHANCE_SIZE, C.ENHANCE_SIZE), interpolation=cv2.INTER_AREA)
    return np.stack([enhance(im, c) for c in conds])


def build_hr(name, conds):
    """High-resolution cache: the pipeline output is kept at ENHANCE_SIZE (512 px), the scale at which every
    pipeline parameter is defined, instead of being reduced to 256 px. Used by binary_tasks.py --size 512."""
    df = pd.read_csv(os.path.join(C.CACHE_DIR, f"ext_{name}_index.csv")); n, S = len(df), C.ENHANCE_SIZE
    mms = {c: np.memmap(os.path.join(C.CACHE_DIR, f"ext_{name}_{c}_{S}.u8"), np.uint8, "w+", shape=(n, S, S))
           for c in conds}
    t = time.time()
    with Pool(3) as pool:
        for i, arr in enumerate(pool.imap(work_hr, [(p, conds) for p in df.path.values], chunksize=4)):
            for j, c in enumerate(conds):
                mms[c][i] = arr[j]
    for m in mms.values():
        m.flush()
    print(f"{name} hr{S} {conds}: {n} images in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["hr"]:  # python prepare_external_cache.py hr indiana RAW E5 E7
        build_hr(sys.argv[2], sys.argv[3:]); sys.exit()
    which = sys.argv[1:] or ["tb", "indiana"]
    if "tb" in which:
        d = tb_index(); print("tb", d.groupby("source").tb.agg(["count", "sum"]).to_dict()); build("tb", d)
    if "jsrt" in which:
        d = jsrt_index(); print("jsrt", len(d), "nodules", int(d.nodule.sum())); build("jsrt", d)
    if "indiana" in which:
        d = indiana_index()
        print("indiana frontal", len(d), "normal", d.normal.sum())
        print(d[list(MESH_TO_NIH)].sum().to_dict())
        print({k: int(d["task_" + k].sum()) for k in TASKS})
        build("indiana", d)
