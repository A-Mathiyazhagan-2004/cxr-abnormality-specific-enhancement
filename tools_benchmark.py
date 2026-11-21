"""Throughput benchmark: synthetic GPU-only vs real data loader (helps choose epochs)."""
import time, sys, numpy as np, pandas as pd, torch, torch.nn as nn, os
import config as C
from common import build_model, gpu_prep, MemmapDS, loader

torch.backends.cudnn.benchmark = True
names = sys.argv[1:] or C.MODELS
for name in names:
    m = build_model(name).cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(m.parameters(), 1e-4); sc = torch.amp.GradScaler(); crit = nn.BCEWithLogitsLoss()
    x = torch.randint(0, 255, (32, 1, 224, 224), dtype=torch.uint8).cuda(); y = torch.rand(32, 14).cuda()
    for i in range(70):
        if i == 20: torch.cuda.synchronize(); t = time.time()
        with torch.autocast("cuda", dtype=torch.float16):
            l = crit(m(gpu_prep(x, True)).float(), y)
        opt.zero_grad(); sc.scale(l).backward(); sc.step(opt); sc.update()
    torch.cuda.synchronize(); g = 50 * 32 / (time.time() - t)
    print(f"{name}: GPU-only {g:.0f} img/s, mem {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
    del m, opt; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

idx = pd.read_csv(os.path.join(C.CACHE_DIR, "base_index.csv")); Y = np.load(os.path.join(C.CACHE_DIR, "base_labels.npy"))
dl = loader(MemmapDS(os.path.join(C.CACHE_DIR, "base_256.u8"), len(idx), np.arange(len(idx)), Y, True), 32, True)
t = time.time()
for i, (x, y) in enumerate(dl):
    if i == 10: t = time.time()
    if i == 110: break
print(f"loader only: {100 * 32 / (time.time() - t):.0f} img/s")
