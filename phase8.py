"""Phase 8 (docs/phase8_plan.md).
python phase8.py cache <cond>            base cache + normalisation + external caches of a new condition (N, B, CLAHE)
python phase8.py noisy <cond>            noisy base cache of a condition (noise added before the pipeline), on F:
python phase8.py stage|unstage <file>    copy a base cache from F: to the WSL disk for training, or remove the copy
python phase8.py dncnn [smoke]           train the blind DnCNN
python phase8.py predict [smoke]         predictions of every trained model on every degradation (skips finished ones)
python phase8.py transfer                Indiana and JSRT predictions of every trained model without noise-aware training
"""
import os, sys, json, time, shutil, numpy as np, pandas as pd, torch, torch.nn as nn
from multiprocessing import Pool
import config as C, common
from common import build_model
from enhancements_controls import enhance, CONTROLS
from enhancements_v3 import nlm, to_float, to_u8
from noise import add_noise, add_noise_torch, degrade, DEGS, TYPES
import calibrate_v3 as cal

S = C.CACHE_SIZE; F = cal.F_DIR; OUT = os.path.join(C.RESULTS_DIR, "phase8"); PD = os.path.join(OUT, "prob"); os.makedirs(PD, exist_ok=True)
ST = json.load(open(os.path.join(C.RESULTS_DIR, "analysis", "phase5_strength.json")))
V3 = [f"E{i}v3" for i in range(1, 8)]
MODELS = ["efficientnet_b0", "densenet121", "resnet50", "convnext_tiny"]
CONDS = ["RAW", "P", "N", "B", "CLAHE"] + V3
DEN = ["BM3D", "NLM", "DnCNN"]


def _enh(a):
    import cv2; cv2.setNumThreads(1)
    return enhance(a[0], a[1], ST)


def _noisy(a):
    import cv2; cv2.setNumThreads(1)
    u, c, i = a; r = np.random.default_rng([88, i]); k = TYPES[int(r.integers(2))]
    return enhance(add_noise(u, k, float(r.uniform(0.005, 0.08)), r), c, ST)


def build(src, n, dst, fn, args):
    mm = np.memmap(src, np.uint8, "r", shape=(n, S, S)); o = np.memmap(dst + ".part", np.uint8, "w+", shape=(n, S, S)); t = time.time()
    with Pool(12) as pool:
        for s in range(0, n, 1024):
            e = min(n, s + 1024); o[s:e] = np.stack(pool.map(fn, [args(np.asarray(mm[i]), i) for i in range(s, e)], chunksize=16))
    o.flush(); del o; os.replace(dst + ".part", dst); print("built", dst, f"{time.time() - t:.0f}s", flush=True)


def cache(c):
    for name, f in cal.SOURCES.items():
        n = len(pd.read_csv(os.path.join(C.CACHE_DIR, cal.INDEX[name]))); dst = os.path.join(C.CACHE_DIR, f"{name}_{c}_{S}.u8")
        if name == "base" and os.path.exists(os.path.join(F, f"base_{c}_{S}.u8")):
            continue
        if not os.path.exists(dst):
            build(os.path.join(C.CACHE_DIR, f), n, dst, _enh, lambda u, i: (u, c))
        if name == "base":
            cal.norm_stat(c); p = os.path.join(F, f"base_{c}_{S}.u8"); shutil.copyfile(dst, p + ".part"); os.replace(p + ".part", p)


def noisy(c):
    d = os.path.join(F, f"base_{c}_noisy_{S}.u8")
    if not os.path.exists(d):
        build(os.path.join(C.CACHE_DIR, f"base_{S}.u8"), len(pd.read_csv(os.path.join(C.CACHE_DIR, "base_index.csv"))), d, _noisy, lambda u, i: (u, c, i))


def stage(f, up):
    d = os.path.join(C.CACHE_DIR, f)
    if up and not os.path.exists(d):
        shutil.copyfile(os.path.join(F, f), d + ".part"); os.replace(d + ".part", d)
    if not up and os.path.exists(d) and os.path.exists(os.path.join(F, f)):
        os.remove(d)


# ---------------------------------------------------------------- DnCNN
def dncnn_net():
    L = [nn.Conv2d(1, 64, 3, padding=1), nn.ReLU(True)]
    for _ in range(15):
        L += [nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True)]
    return nn.Sequential(*L, nn.Conv2d(64, 1, 3, padding=1))


DN = os.path.join(C.CKPT_DIR, "dncnn.pt")


def dncnn(smoke=False):
    if os.path.exists(DN):
        return
    common.seed_all(0); idx = pd.read_csv(os.path.join(C.CACHE_DIR, "base_index.csv"))
    mm = np.memmap(os.path.join(C.CACHE_DIR, f"base_{S}.u8"), np.uint8, "r", shape=(len(idx), S, S))
    tr, va = (np.where(idx.split == s)[0] for s in ("train", "val")); r = np.random.default_rng(0)
    net = dncnn_net().cuda(); it = 60 if smoke else 30000; opt = torch.optim.Adam(net.parameters(), 1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, it, 1e-5); sc = torch.amp.GradScaler(); t = time.time()
    pool = np.stack([mm[i] for i in np.sort(r.choice(tr, 500 if smoke else 12000, replace=False))])
    V = torch.from_numpy(np.stack([mm[i] for i in np.sort(r.choice(va, 64, replace=False))])).cuda()[:, None].float() / 255

    def nz(x):
        b = x.shape[0]; return add_noise_torch(x, torch.rand(b, 1, 1, 1, device="cuda") * 0.08, torch.rand(b, 1, 1, 1, device="cuda") < 0.5)
    for k in range(it):
        j, a, b = r.integers(0, len(pool), 64), r.integers(0, S - 64, 64), r.integers(0, S - 64, 64)
        x = torch.from_numpy(np.stack([pool[q, y:y + 64, z:z + 64] for q, y, z in zip(j, a, b)])).cuda()[:, None].float() / 255; y = nz(x)
        with torch.autocast("cuda", dtype=torch.float16):
            e = net(y)
        loss = ((y - e.float() - x) ** 2).mean(); opt.zero_grad(); sc.scale(loss).backward(); sc.step(opt); sc.update(); sch.step()
        if (k + 1) % 3000 == 0 or smoke and k == it - 1:
            net.eval()
            with torch.no_grad():
                psnr = []
                for kind in (False, True):
                    y = add_noise_torch(V, torch.full((64, 1, 1, 1), 0.04, device="cuda"), torch.full((64, 1, 1, 1), kind, device="cuda"))
                    f = lambda z: float(-10 * torch.log10(((z - V) ** 2).mean()))
                    psnr += [f(y), f(torch.cat([q - net(q) for q in y.split(8)]).clamp(0, 1))]
            net.train(); print("dncnn", k + 1, f"{time.time() - t:.0f}s PSNR gauss noisy/denoised, quantum noisy/denoised", np.round(psnr, 2), flush=True)
    if not smoke:
        torch.save(net.state_dict(), DN)


# ---------------------------------------------------------------- predictions
def _bm3d(u):
    import bm3d; from skimage.restoration import estimate_sigma
    x = to_float(u); s = float(estimate_sigma(x)); pr = bm3d.BM3DProfile(); pr.num_threads = 1
    return u if s < 1e-4 else to_u8(np.clip(bm3d.bm3d(x, s, pr), 0, 1))


def _nlm(u):
    return to_u8(nlm(to_float(u)))


def _deg(a):
    return degrade(*a)


@torch.no_grad()
def run_dncnn(a):
    net = dncnn_net().cuda(); net.load_state_dict(torch.load(DN)); net.eval(); o = []
    for i in range(0, len(a), 16):
        x = torch.from_numpy(a[i:i + 16]).cuda()[:, None].float() / 255; o.append(((x - net(x)).clamp(0, 1) * 255).round().byte()[:, 0].cpu().numpy())
    return np.concatenate(o)


def bm3d_cache():
    """BM3D versions of the degraded test images, computed once (CPU only, slow)."""
    idx = pd.read_csv(os.path.join(C.CACHE_DIR, "subset_index.csv")); te = np.where(idx.split == "test")[0]
    raw = np.memmap(os.path.join(C.CACHE_DIR, f"subset_RAW_{S}.u8"), np.uint8, "r", shape=(len(idx), S, S))
    with Pool(6) as pool:
        for d in DEGS:
            f = os.path.join(C.CACHE_DIR, f"p8_bm3d_{d}.npy")
            if not os.path.exists(f):
                t = time.time(); a = np.stack(pool.map(_bm3d, [degrade(np.asarray(raw[i]), d, int(i)) for i in te], chunksize=8))
                np.save(f + ".tmp.npy", a); os.replace(f + ".tmp.npy", f); print("built bm3d", d, f"{time.time() - t:.0f}s", flush=True)


def ck(m, t):
    return os.path.join(C.CKPT_DIR, "base", f"{m}__{t}.pt")


def finished(m, t):
    return os.path.exists(os.path.join(C.RESULTS_DIR, "base", f"{m}__{t}_summary.json")) and os.path.exists(ck(m, t))


def predict(smoke=False):
    from phase7 import predict_arr
    idx = pd.read_csv(os.path.join(C.CACHE_DIR, "subset_index.csv")); te = np.where(idx.split == "test")[0][:24 if smoke else None]
    raw = np.memmap(os.path.join(C.CACHE_DIR, f"subset_RAW_{S}.u8"), np.uint8, "r", shape=(len(idx), S, S))
    f = lambda d, m, t: os.path.join(PD, f"{d}__{m}__{t}.npy")
    nets = {}

    def net(m, t):
        if (m, t) not in nets:
            n = build_model(m, pretrained=False); n.load_state_dict(torch.load(ck(m, t), map_location="cpu")); nets[m, t] = n.eval()
        return nets[m, t]
    with Pool(12) as pool:
        for d in DEGS if not smoke else ["clean", "quantum_3"]:
            jobs = [(c, c + a, m) for c in CONDS for a in ("", "__aug") for m in MODELS if finished(m, c + a)]
            jobs += [(q, "RAW+" + q, m) for q in DEN for m in MODELS if finished(m, "RAW")]
            jobs = [j for j in jobs if smoke or not os.path.exists(f(d, j[2], j[1]))]
            if not jobs:
                continue
            base = np.stack(pool.map(_deg, [(np.asarray(raw[i]), d, int(i)) for i in te], chunksize=16))
            for c in dict.fromkeys(j[0] for j in jobs):
                t = time.time()
                if c in DEN:
                    im = run_dncnn(base) if c == "DnCNN" else np.load(os.path.join(C.CACHE_DIR, f"p8_bm3d_{d}.npy"))[:len(base)] if c == "BM3D" else np.stack(pool.map(_nlm, list(base), chunksize=4)); cn = "RAW"
                else:
                    im = np.stack(pool.map(_enh, [(u, c) for u in base], chunksize=16)); cn = c
                for _, tag, m in [j for j in jobs if j[0] == c]:
                    n = net(m, "RAW" if c in DEN else tag).cuda(); p = predict_arr(n, im, cn); n.cpu()
                    if smoke:
                        print("smoke", d, tag, m, p.shape, round(float(p.mean()), 4), f"{time.time() - t:.1f}s"); continue
                    np.save(f(d, m, tag), p.astype(np.float32))
            print("predicted", d, len(jobs), flush=True)


def transfer():
    import phase6_cross as X
    for m in MODELS:
        for c in CONDS:
            if finished(m, c):
                for ds in ("indiana", "jsrt"):
                    X.probs(m, c, ds)


if __name__ == "__main__":
    a = sys.argv[1]; b = sys.argv[2] if len(sys.argv) > 2 else None
    {"cache": lambda: cache(b), "noisy": lambda: noisy(b), "stage": lambda: stage(b, True), "unstage": lambda: stage(b, False),
     "dncnn": lambda: dncnn(b == "smoke"), "bm3d": bm3d_cache, "predict": lambda: predict(b == "smoke"), "transfer": transfer}[a]()
